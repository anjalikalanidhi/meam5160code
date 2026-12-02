// ============================================================
// HB100 motion/presence detector (CHANNEL 0 ONLY) -> ST7735 160x128 TFT
//
// Channel 1 code is commented out (marked "CH1 DISABLED").
//
// What a person looks like on the spectrogram: short vertical streaks where
// the whole 0.25-1 Hz band lights up and turns mottled. An empty room is a
// flat, quiet band. So each analysis frame (0.4 s) measures, inside that band:
//   - LEVEL:     mean magnitude in dB
//   - ROUGHNESS: standard deviation of the dB values across bins (mottling)
//   - DIP:       the deepest bin in the band (the dark flecks in a streak)
// and compares all three against a slowly adapting "quiet room" baseline.
// A burst of activity sets a presence score that then decays slowly
// (HOLD_SECONDS), so the answer stays YES between movements.
//
// Shows: YES / NO (big) and Confidence NN%.
//
// Libraries: Adafruit GFX Library, Adafruit ST7735 and ST7789
// ============================================================

#include <Wire.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7735.h>
#include <Adafruit_ADS1X15.h>
#include "ESP32_fft.h"
#include <math.h>

// ---------------- Hardware ----------------
// Channel 0 I2C bus
#define SDA_PIN_0 8
#define SCL_PIN_0 9

// CH1 DISABLED
// Channel 1 I2C bus
// #define SDA_PIN_1 5
// #define SCL_PIN_1 6

#define NUM_CHANNELS 1   // CH1 DISABLED (was 2)

// ST7735 TFT (hardware SPI), ESP32-S3 default SPI pins
#define TFT_SCK   12   // display "SCK"
#define TFT_MOSI  11   // display "MOSI"
#define TFT_CS    10   // display "TFTCS"
#define TFT_DC    14   // display "D/C"
#define TFT_RST   15   // display "RESET"
// LITE -> 3V3, VCC -> 3V3, GND -> GND, MISO / CARDCS not connected

#define DISPLAY_UPDATE_MS 500

// ---------------- Sampling / FFT (unchanged) ----------------
#define FFT_N 512
#define FFT_BINS (FFT_N / 2)
#define SAMPLE_INTERVAL_US 1250   // ADC poll period
#define DECIM 20                  // output rate = 40 Hz
#define HOP_SIZE 16               // new analysis every 16 samples = 0.4 s

// ---------------- Detection tuning ----------------
// Band where the streaks show up (starts above the DC leakage strip)
#define BAND_MIN_HZ 0.25f
#define BAND_MAX_HZ 1.00f

// Frames used to learn the quiet baseline after the buffer first fills
// (25 frames = 10 s). Keep the area empty/still during this time.
#define SETTLE_FRAMES 25

// Baseline tracking per frame: falls fast, rises very slowly, so a person
// moving around can't "teach" the detector that activity is normal.
#define BASE_SETTLE_ALPHA 0.20f
#define BASE_FALL_ALPHA   0.05f   // ~8 s time constant
#define BASE_RISE_ALPHA   0.003f  // ~2 min time constant

// Deviation above baseline (dB) that maps to activity 0 -> 1
#define LEVEL_LOW_DB   2.0f
#define LEVEL_HIGH_DB  6.0f
#define ROUGH_LOW_DB   1.5f
#define ROUGH_HIGH_DB  4.0f
#define DIP_LOW_DB     3.0f   // how much deeper than usual the deepest bin must be
#define DIP_HIGH_DB    9.0f

// After a burst, how long the answer stays YES (score falls to 50% after
// about 0.7 x this many seconds)
#define HOLD_SECONDS 40.0f

#define DEBUG_SERIAL 1            // 1 = print tuning info once per second

// CH1 DISABLED
// TwoWire I2C_1 = TwoWire(1);

Adafruit_ST7735 tft(&SPI, TFT_CS, TFT_DC, TFT_RST);

struct Baseline {
  float v = 0;
  bool init = false;
};

struct Channel {
  Adafruit_ADS1115 ads;
  TwoWire *wire;
  uint8_t sda, scl;

  float samples[FFT_N];
  uint32_t timestamps[FFT_N];
  float fft_input[FFT_N];
  float fft_output[FFT_N];

  int writeIndex = 0;
  int samplesCollected = 0;
  int samplesSinceFFT = 0;

  float accum = 0;
  int accumCount = 0;

  // detection state
  Baseline levelBase;
  Baseline roughBase;
  Baseline dipBase;
  float score = 0;          // 0..1 "person present", with slow decay
  int framesDone = 0;

  // for debug printing
  float lastLevelDb = 0, lastLevelDev = 0;
  float lastRoughDb = 0, lastRoughDev = 0;
  float lastDipDb = 0, lastDipDev = 0;
  float lastActivity = 0;
};

Channel channels[NUM_CHANNELS];

uint32_t nextSampleUs = 0;
uint32_t lastDisplayMs = 0;
uint32_t lastDebugMs = 0;

// ============================================================
// Display
// ============================================================
#define COLOR_GRAY 0x7BEF

enum ScreenState { SCREEN_NONE, SCREEN_WARMUP, SCREEN_RESULT };
ScreenState screenState = SCREEN_NONE;
int lastPresent = -1;
int lastPct = -1;

void drawWarmupScreen() {
  tft.fillScreen(ST77XX_BLACK);
  tft.setTextSize(2);
  tft.setTextColor(ST77XX_YELLOW);
  tft.setCursor(20, 48);
  tft.print("Warming up");
  tft.setTextSize(1);
  tft.setTextColor(COLOR_GRAY);
  tft.setCursor(29, 78);
  tft.print("learning baseline");
}

void drawResultScreenStatic() {
  tft.fillScreen(ST77XX_BLACK);
  tft.setTextSize(2);
  tft.setTextColor(COLOR_GRAY);
  tft.setCursor(20, 62);
  tft.print("Confidence");
  lastPresent = -1;
  lastPct = -1;
}

// Only redraws what changed, so there is no flicker and little SPI time.
void updateDisplay() {

  bool ready = (channels[0].framesDone >= SETTLE_FRAMES);   // CH1 DISABLED: channel 0 only

  if (!ready) {
    if (screenState != SCREEN_WARMUP) {
      drawWarmupScreen();
      screenState = SCREEN_WARMUP;
    }
    return;
  }

  if (screenState != SCREEN_RESULT) {
    drawResultScreenStatic();
    screenState = SCREEN_RESULT;
  }

  float p = channels[0].score;   // CH1 DISABLED: channel 0 only
  bool present = (p >= 0.5f);
  float conf = present ? p : (1.0f - p);
  int pct = (int)lroundf(conf * 100.0f);

  if ((int)present != lastPresent) {
    // High-contrast banner: black text on solid green, white text on solid red
    uint16_t bg = present ? ST77XX_GREEN : ST77XX_RED;
    uint16_t fg = present ? ST77XX_BLACK : ST77XX_WHITE;
    tft.fillRect(0, 0, 160, 58, bg);
    tft.setTextSize(5);
    tft.setTextColor(fg, bg);
    tft.setCursor(present ? 35 : 50, 9);   // centered: "YES" is 90 px wide, "NO" is 60 px
    tft.print(present ? "YES" : "NO");
    lastPresent = present;
  }

  if (pct != lastPct) {
    char buf[8];
    snprintf(buf, sizeof(buf), "%3d%%", pct);
    tft.setTextSize(4);
    tft.setTextColor(ST77XX_WHITE, ST77XX_BLACK);
    tft.setCursor(32, 88);
    tft.print(buf);
    lastPct = pct;
  }
}

// ============================================================
// Sampling
// ============================================================
void captureSample(Channel &ch, uint32_t now) {
  ch.accum += ch.ads.computeVolts(ch.ads.getLastConversionResults());
  if (++ch.accumCount < DECIM) return;

  float voltage = ch.accum / DECIM;
  ch.accum = 0;
  ch.accumCount = 0;

  ch.samples[ch.writeIndex] = voltage;
  ch.timestamps[ch.writeIndex] = now;
  ch.writeIndex = (ch.writeIndex + 1) % FFT_N;
  if (ch.samplesCollected < FFT_N) ch.samplesCollected++;
  ch.samplesSinceFFT++;
}

// ============================================================
// Detection helpers
// ============================================================

// Returns how far x is above the baseline (before updating it), then moves
// the baseline toward x: quickly when x is lower, very slowly when higher.
float updateBaseline(Baseline &b, float x, bool settling) {
  if (!b.init) {
    b.v = x;
    b.init = true;
    return 0;
  }
  float d = x - b.v;
  float a = settling ? BASE_SETTLE_ALPHA
                     : (d < 0 ? BASE_FALL_ALPHA : BASE_RISE_ALPHA);
  b.v += a * d;
  return d;
}

float rampScore(float x, float low, float high) {
  float r = (x - low) / (high - low);
  if (r < 0) r = 0;
  if (r > 1) r = 1;
  return r;
}

// ============================================================
// FFT + activity detection for one channel
// ============================================================
void analyzeChannel(Channel &ch) {

  // Chronological copy of the circular buffer
  for (int i = 0; i < FFT_N; i++) {
    ch.fft_input[i] = ch.samples[(ch.writeIndex + i) % FFT_N];
  }

  uint32_t oldest = ch.timestamps[ch.writeIndex];
  uint32_t newest = ch.timestamps[(ch.writeIndex + FFT_N - 1) % FFT_N];
  uint32_t elapsed = newest - oldest;
  if (elapsed == 0) return;

  float sampleFreq = (FFT_N - 1) * 1000000.0f / elapsed;

  ESP_fft FFT(FFT_N, sampleFreq, FFT_REAL, FFT_FORWARD,
              ch.fft_input, ch.fft_output);
  FFT.removeDC();
  FFT.hammingWindow();
  FFT.execute();
  FFT.complexToMagnitude();

  float binHz = sampleFreq / FFT_N;

  int bMin = (int)ceilf(BAND_MIN_HZ / binHz);
  int bMax = (int)floorf(BAND_MAX_HZ / binHz);
  if (bMin < 1) bMin = 1;
  if (bMax > FFT_BINS - 1) bMax = FFT_BINS - 1;
  if (bMax <= bMin) return;

  // Mean and spread of the band's magnitudes in dBV (same scale as the spectrogram)
  float sum = 0, sumSq = 0;
  float minDb = 1000.0f;
  int cnt = 0;
  for (int i = bMin; i <= bMax; i++) {
    float m = ch.fft_output[i] / FFT_N * 2.0f;       // one-sided amplitude, volts
    float db = 20.0f * log10f(fmaxf(m, 1e-7f));
    sum += db;
    sumSq += db * db;
    if (db < minDb) minDb = db;
    cnt++;
  }
  float levelDb = sum / cnt;
  float var = sumSq / cnt - levelDb * levelDb;
  if (var < 0) var = 0;
  float roughDb = sqrtf(var);

  bool settling = (ch.framesDone < SETTLE_FRAMES);

  float levelDev = updateBaseline(ch.levelBase, levelDb, settling);
  float roughDev = updateBaseline(ch.roughBase, roughDb, settling);
  // Dip depth: track -minDb so "deeper than usual" is a positive deviation
  float dipDev = updateBaseline(ch.dipBase, -minDb, settling);

  float activity = 0;

  if (!settling) {
    float levelScore = rampScore(levelDev, LEVEL_LOW_DB, LEVEL_HIGH_DB);
    float roughScore = rampScore(roughDev, ROUGH_LOW_DB, ROUGH_HIGH_DB);
    float dipScore = rampScore(dipDev, DIP_LOW_DB, DIP_HIGH_DB);
    activity = fmaxf(fmaxf(levelScore, roughScore), dipScore);

    // Peak-hold with slow decay: a burst sets the score, quiet lets it fade
    float frameSec = HOP_SIZE * DECIM * SAMPLE_INTERVAL_US / 1e6f;   // 0.4 s
    float decay = expf(-frameSec / HOLD_SECONDS);
    ch.score = fmaxf(activity, ch.score * decay);
  }

  ch.framesDone++;
  ch.lastLevelDb = levelDb;
  ch.lastLevelDev = levelDev;
  ch.lastRoughDb = roughDb;
  ch.lastRoughDev = roughDev;
  ch.lastDipDb = minDb;
  ch.lastDipDev = dipDev;
  ch.lastActivity = activity;
}

// ============================================================
// Setup
// ============================================================
void setup() {

  Serial.begin(115200);

  // TFT first so we can show errors on it
  SPI.begin(TFT_SCK, -1, TFT_MOSI, TFT_CS);
  tft.initR(INITR_BLACKTAB);      // try INITR_GREENTAB / INITR_REDTAB if colors/offset are off
  tft.setRotation(1);             // landscape, 160 wide x 128 tall
  tft.fillScreen(ST77XX_BLACK);

  channels[0].wire = &Wire;
  channels[0].sda  = SDA_PIN_0;
  channels[0].scl  = SCL_PIN_0;

  // CH1 DISABLED
  // channels[1].wire = &I2C_1;
  // channels[1].sda  = SDA_PIN_1;
  // channels[1].scl  = SCL_PIN_1;

  for (int c = 0; c < NUM_CHANNELS; c++) {
    channels[c].wire->begin(channels[c].sda, channels[c].scl);
    channels[c].wire->setClock(400000);

    if (!channels[c].ads.begin(ADS1X15_ADDRESS, channels[c].wire)) {
      tft.setTextSize(2);
      tft.setTextColor(ST77XX_RED);
      tft.setCursor(10, 50);
      tft.printf("ADS fail ch%d", c);
      while (1) {
        Serial.printf("ADS1115 init failed on channel %d\n", c);
        delay(1000);
      }
    }

    channels[c].ads.setGain(GAIN_ONE);
    channels[c].ads.setDataRate(RATE_ADS1115_860SPS);
    channels[c].ads.startADCReading(ADS1X15_REG_CONFIG_MUX_SINGLE_0, true);
  }

  updateDisplay();
  nextSampleUs = micros() + SAMPLE_INTERVAL_US;
}

// ============================================================
// Main loop
// ============================================================
void loop() {

  uint32_t now = micros();

  if ((int32_t)(now - nextSampleUs) >= 0) {

    nextSampleUs += SAMPLE_INTERVAL_US;

    // Fell behind (FFT / display write): resync instead of bursting
    if ((int32_t)(now - nextSampleUs) >= 0) {
      nextSampleUs = now + SAMPLE_INTERVAL_US;
    }

    for (int c = 0; c < NUM_CHANNELS; c++) {
      captureSample(channels[c], now);
    }

    for (int c = 0; c < NUM_CHANNELS; c++) {
      Channel &ch = channels[c];
      if (ch.samplesCollected == FFT_N && ch.samplesSinceFFT >= HOP_SIZE) {
        analyzeChannel(ch);
        ch.samplesSinceFFT = 0;
        break;
      }
    }
  }

  uint32_t ms = millis();

  if (ms - lastDisplayMs >= DISPLAY_UPDATE_MS) {
    lastDisplayMs = ms;
    updateDisplay();
  }

#if DEBUG_SERIAL
  if (ms - lastDebugMs >= 1000) {
    lastDebugMs = ms;
    Serial.printf(
      "ch0: level %.1f dB (dev %+.1f) rough %.1f dB (dev %+.1f) "
      "dip %.1f dB (dev %+.1f) activity %.2f score %.2f\n",
      channels[0].lastLevelDb, channels[0].lastLevelDev,
      channels[0].lastRoughDb, channels[0].lastRoughDev,
      channels[0].lastDipDb, channels[0].lastDipDev,
      channels[0].lastActivity, channels[0].score);
    // CH1 DISABLED
    // Serial.printf("ch1: ...\n");
  }
#endif
}
