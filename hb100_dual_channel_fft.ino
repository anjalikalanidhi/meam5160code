#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include "ESP32_fft.h"

// ---- Channel 0 I2C bus (first HB100 chain) ----
#define SDA_PIN_0 8
#define SCL_PIN_0 9

// ---- Channel 1 I2C bus (second HB100 chain, fully separate electrically) ----
#define SDA_PIN_1 5
#define SCL_PIN_1 6

#define NUM_CHANNELS 2

#define FFT_N 512
#define FFT_BINS (FFT_N / 2)

#define SAMPLE_INTERVAL_US 1250   // ADC poll period (800 Hz)
#define DECIM 20                  // output rate = 1e6/(1250*20) = 40 Hz
#define HOP_SIZE 16               // new frame every 16 output samples = 0.4 s

#define SERIAL_BAUD 921600
#define MAG_SCALE 100000.0f       // must match Python

// Packet carries a 1-byte channel id right after the sync marker
#define PACKET_BYTES (2 + 1 + 4 + FFT_N * 4 + FFT_BINS * 2)

// Second hardware I2C bus - fully independent from the default Wire bus
TwoWire I2C_1 = TwoWire(1);

struct Channel {
  Adafruit_ADS1115 ads;
  TwoWire *wire;
  uint8_t sda, scl;

  float raw_packet[FFT_N];
  float samples[FFT_N];
  uint32_t timestamps[FFT_N];
  float fft_input[FFT_N];
  float fft_output[FFT_N];

  int writeIndex = 0;
  int samplesCollected = 0;
  int samplesSinceFFT = 0;

  float accum = 0;
  int accumCount = 0;
};

Channel channels[NUM_CHANNELS];

uint32_t nextSampleUs = 0;

// Single shared, non-blocking transmit buffer - both channels take turns.
uint8_t txBuf[PACKET_BYTES];
size_t txLen = 0;
size_t txPos = 0;

// --------------------------------------------------
// Push pending packet bytes out without blocking
// --------------------------------------------------
void pumpSerial() {
  if (txPos >= txLen) return;

  size_t room = Serial.availableForWrite();
  if (room == 0) return;

  size_t n = min(room, txLen - txPos);
  Serial.write(txBuf + txPos, n);
  txPos += n;
}

// --------------------------------------------------
// Capture one sample for a given channel (ADC runs in continuous mode)
// --------------------------------------------------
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

// --------------------------------------------------
// Compute FFT for one channel and queue a packet for transmission.
// Returns true if a packet was queued, false if the TX buffer was busy
// (caller must NOT reset its hop counter in that case, so it retries).
// --------------------------------------------------
bool computeAndSendFFT(Channel &ch, uint8_t channelId) {

  if (txPos < txLen) return false;   // previous packet still draining

  // Copy circular buffer into chronological order
  for (int i = 0; i < FFT_N; i++) {
    int index = (ch.writeIndex + i) % FFT_N;
    ch.raw_packet[i] = ch.samples[index];
    ch.fft_input[i]  = ch.raw_packet[i];
  }

  // Calculate actual average sample rate using timestamps
  uint32_t oldest = ch.timestamps[ch.writeIndex];
  uint32_t newest = ch.timestamps[(ch.writeIndex + FFT_N - 1) % FFT_N];
  uint32_t elapsed = newest - oldest;

  float sampleFreq = (FFT_N - 1) * 1000000.0f / elapsed;

  // Perform FFT
  ESP_fft FFT(
    FFT_N,
    sampleFreq,
    FFT_REAL,
    FFT_FORWARD,
    ch.fft_input,
    ch.fft_output
  );

  FFT.removeDC();
  FFT.hammingWindow();
  FFT.execute();
  FFT.complexToMagnitude();

  // Convert magnitudes to unsigned 16-bit integers
  uint16_t magnitudes[FFT_BINS];

  for (int i = 0; i < FFT_BINS; i++) {
    float magnitude = ch.fft_output[i] / FFT_N;

    // One-sided amplitude spectrum
    if (i > 0) {
      magnitude *= 2.0f;
    }

    float scaled = magnitude * MAG_SCALE;
    if (scaled > 65535.0f) {
      scaled = 65535.0f;
    }

    magnitudes[i] = (uint16_t)scaled;
  }

  // ----------------------------------------------
  // Packet format:
  // 2 bytes:    synchronization marker (AA 55)
  // 1 byte:     channel id (0 or 1)
  // 4 bytes:    sample frequency (float)
  // 2048 bytes: 512 float voltage samples
  // 512 bytes:  256 unsigned 16-bit magnitudes
  // ----------------------------------------------

  const uint8_t sync[] = {0xAA, 0x55};

  uint8_t *p = txBuf;
  memcpy(p, sync, 2);                               p += 2;
  *p = channelId;                                   p += 1;
  memcpy(p, &sampleFreq, 4);                        p += 4;
  memcpy(p, ch.raw_packet, sizeof(ch.raw_packet));  p += sizeof(ch.raw_packet);
  memcpy(p, magnitudes, sizeof(magnitudes));

  txLen = PACKET_BYTES;
  txPos = 0;
  return true;
}

// --------------------------------------------------
// Setup
// --------------------------------------------------
void setup() {

  Serial.begin(SERIAL_BAUD);

  channels[0].wire = &Wire;
  channels[0].sda  = SDA_PIN_0;
  channels[0].scl  = SCL_PIN_0;

  channels[1].wire = &I2C_1;
  channels[1].sda  = SDA_PIN_1;
  channels[1].scl  = SCL_PIN_1;

  for (int c = 0; c < NUM_CHANNELS; c++) {
    channels[c].wire->begin(channels[c].sda, channels[c].scl);
    channels[c].wire->setClock(400000);

    // Both ADS1115s default to address 0x48 (ADDR tied to GND) - that's fine
    // here since each one lives on its own physically separate I2C bus.
    if (!channels[c].ads.begin(ADS1X15_ADDRESS, channels[c].wire)) {
      while (1) {
        Serial.printf("ADS1115 init failed on channel %d\n", c);
        delay(1000);
      }
    }

    channels[c].ads.setGain(GAIN_ONE);
    channels[c].ads.setDataRate(RATE_ADS1115_860SPS);
    channels[c].ads.startADCReading(ADS1X15_REG_CONFIG_MUX_SINGLE_0, true);
  }

  nextSampleUs = micros() + SAMPLE_INTERVAL_US;
}

// --------------------------------------------------
// Continuous sampling and FFT for both channels
// --------------------------------------------------
void loop() {

  uint32_t now = micros();

  if ((int32_t)(now - nextSampleUs) >= 0) {

    // Fixed schedule, no drift
    nextSampleUs += SAMPLE_INTERVAL_US;

    // Fell behind (e.g. during an FFT): resync instead of bursting
    if ((int32_t)(now - nextSampleUs) >= 0) {
      nextSampleUs = now + SAMPLE_INTERVAL_US;
    }

    for (int c = 0; c < NUM_CHANNELS; c++) {
      captureSample(channels[c], now);
    }

    for (int c = 0; c < NUM_CHANNELS; c++) {
      Channel &ch = channels[c];
      if (ch.samplesCollected == FFT_N && ch.samplesSinceFFT >= HOP_SIZE) {
        // Only reset the hop counter if the packet was actually queued.
        // If the TX buffer is busy, this channel stays "due" and retries
        // on the next tick instead of losing its frame.
        if (computeAndSendFFT(ch, (uint8_t)c)) {
          ch.samplesSinceFFT = 0;
        }
      }
    }
  }

  pumpSerial();
}
