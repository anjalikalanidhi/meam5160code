#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include "ESP32_fft.h"

#define SDA_PIN 8
#define SCL_PIN 9

#define FFT_N 512
#define FFT_BINS (FFT_N / 2)

#define SAMPLE_INTERVAL_US 1250   // ADC poll period (800 Hz)
#define DECIM 20                  // output rate = 1e6/(1250*20) = 40 Hz
#define HOP_SIZE 16               // new frame every 16 output samples = 0.4 s

#define SERIAL_BAUD 921600
#define MAG_SCALE 100000.0f       // must match Python

#define PACKET_BYTES (2 + 4 + FFT_N * 4 + FFT_BINS * 2)

Adafruit_ADS1115 ads;

float raw_packet[FFT_N];

// Circular sample buffer
float samples[FFT_N];
uint32_t timestamps[FFT_N];

float fft_input[FFT_N];
float fft_output[FFT_N];

int writeIndex = 0;
int samplesCollected = 0;
int samplesSinceFFT = 0;

uint32_t nextSampleUs = 0;

// Decimation accumulator
float accum = 0;
int accumCount = 0;

// Non-blocking transmit buffer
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
// Capture one sample (ADC runs in continuous mode)
// --------------------------------------------------
void captureSample(uint32_t now) {
  accum += ads.computeVolts(ads.getLastConversionResults());
  if (++accumCount < DECIM) return;

  float voltage = accum / DECIM;
  accum = 0;
  accumCount = 0;

  samples[writeIndex] = voltage;
  timestamps[writeIndex] = now;
  writeIndex = (writeIndex + 1) % FFT_N;
  if (samplesCollected < FFT_N) samplesCollected++;
  samplesSinceFFT++;
}

// --------------------------------------------------
// Compute FFT and queue packet for transmission
// --------------------------------------------------
void computeAndSendFFT() {

  if (txPos < txLen) return;   // previous packet still draining

  // Copy circular buffer into chronological order
  for (int i = 0; i < FFT_N; i++) {
    int index = (writeIndex + i) % FFT_N;

    raw_packet[i] = samples[index];
    fft_input[i] = raw_packet[i];
  }

  // Calculate actual average sample rate using timestamps
  uint32_t oldest = timestamps[writeIndex];
  uint32_t newest = timestamps[(writeIndex + FFT_N - 1) % FFT_N];

  uint32_t elapsed = newest - oldest;

  float sampleFreq = (FFT_N - 1) * 1000000.0f / elapsed;

  // Perform FFT
  ESP_fft FFT(
    FFT_N,
    sampleFreq,
    FFT_REAL,
    FFT_FORWARD,
    fft_input,
    fft_output
  );

  FFT.removeDC();
  FFT.hammingWindow();
  FFT.execute();
  FFT.complexToMagnitude();

  // Convert magnitudes to unsigned 16-bit integers
  // Scale factor: MAG_SCALE (1e-5 V resolution)
  uint16_t magnitudes[FFT_BINS];

  for (int i = 0; i < FFT_BINS; i++) {

    float magnitude = fft_output[i] / FFT_N;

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
  // Build binary packet for Python
  //
  // Packet format:
  // 2 bytes:   synchronization marker (AA 55)
  // 4 bytes:   sample frequency (float)
  // 2048 bytes: 512 float voltage samples
  // 512 bytes: 256 unsigned 16-bit magnitudes
  // ----------------------------------------------

  const uint8_t sync[] = {0xAA, 0x55};

  uint8_t *p = txBuf;
  memcpy(p, sync, 2);                        p += 2;
  memcpy(p, &sampleFreq, 4);                 p += 4;
  memcpy(p, raw_packet, sizeof(raw_packet)); p += sizeof(raw_packet);
  memcpy(p, magnitudes, sizeof(magnitudes));

  txLen = PACKET_BYTES;
  txPos = 0;
}

// --------------------------------------------------
// Setup
// --------------------------------------------------
void setup() {

  Serial.begin(SERIAL_BAUD);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  if (!ads.begin()) {
    while (1) {
      delay(100);
    }
  }

  ads.setGain(GAIN_ONE);
  ads.setDataRate(RATE_ADS1115_860SPS);

  // Continuous conversion on A0
  ads.startADCReading(ADS1X15_REG_CONFIG_MUX_SINGLE_0, true);

  nextSampleUs = micros() + SAMPLE_INTERVAL_US;
}

// --------------------------------------------------
// Continuous sampling and FFT
// --------------------------------------------------
void loop() {

  uint32_t now = micros();

  if ((int32_t)(now - nextSampleUs) >= 0) {

    // Fixed schedule, no drift
    nextSampleUs += SAMPLE_INTERVAL_US;

    // Fell behind (e.g. during the FFT): resync instead of bursting
    if ((int32_t)(now - nextSampleUs) >= 0) {
      nextSampleUs = now + SAMPLE_INTERVAL_US;
    }

    captureSample(now);

    // Wait until the initial 512-sample buffer is full,
    // then compute an FFT every HOP_SIZE new samples
    if (samplesCollected == FFT_N && samplesSinceFFT >= HOP_SIZE) {
      samplesSinceFFT = 0;
      computeAndSendFFT();
    }
  }

  pumpSerial();
}
