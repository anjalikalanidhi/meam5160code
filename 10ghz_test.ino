
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include "ESP32_fft.h"

#define SDA_PIN 8
#define SCL_PIN 9

#define FFT_N 512
#define HOP_SIZE 16
#define DECIM 20
#define FFT_BINS (FFT_N / 2)

#define SAMPLE_INTERVAL_US 1250  // Target: 800 samples/sec
#define SERIAL_BAUD 921600
#define MAG_SCALE 100000.0f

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

uint32_t lastSampleUs = 0;

// --------------------------------------------------
// Capture one sample
// --------------------------------------------------
float accum = 0;
int accumCount = 0;

void captureSample() {
  int16_t raw = ads.readADC_SingleEnded(0);
  accum += ads.computeVolts(raw);
  if (++accumCount < DECIM) return;

  float voltage = accum / DECIM;
  accum = 0;
  accumCount = 0;

  uint32_t timestamp = micros();
  samples[writeIndex] = voltage;
  timestamps[writeIndex] = timestamp;
  writeIndex = (writeIndex + 1) % FFT_N;
  if (samplesCollected < FFT_N) samplesCollected++;
  samplesSinceFFT++;
}

// --------------------------------------------------
// Compute and transmit FFT
// --------------------------------------------------

void computeAndSendFFT() {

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
  // Scale factor: 10000 (0.0001 V resolution)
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
  // Send binary packet to Python
  //
  // Packet format:
  // 2 bytes: synchronization marker (AA 55)
  // 4 bytes: sample frequency (float)
  // 512 bytes: 256 unsigned 16-bit magnitudes
  // ----------------------------------------------

  // Synchronization marker
  const uint8_t sync[] = {0xAA, 0x55};

  Serial.write(sync, 2);

  // Sampling frequency
  Serial.write(
      (uint8_t*)&sampleFreq,
      sizeof(sampleFreq)
  );

  // Original voltage samples
  Serial.write(
      (uint8_t*)raw_packet,
      sizeof(raw_packet)
  );

  // FFT magnitudes
  Serial.write(
      (uint8_t*)magnitudes,
      sizeof(magnitudes)
  );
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

  lastSampleUs = micros();
}

// --------------------------------------------------
// Continuous sampling and FFT
// --------------------------------------------------

void loop() {

  uint32_t now = micros();

  // Maintain sampling interval
  if ((uint32_t)(now - lastSampleUs) >= SAMPLE_INTERVAL_US) {

    lastSampleUs = now;

    captureSample();

    // Wait until the initial 512-sample buffer is full
    if (samplesCollected == FFT_N) {

      // Calculate FFT every 64 new samples
      if (samplesSinceFFT >= HOP_SIZE) {

        samplesSinceFFT = 0;

        computeAndSendFFT();
      }
    }
  }
}
