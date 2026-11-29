
#define RADAR_RX 16
#define RADAR_TX 17

#define RADAR_BAUD 256000
#define USB_BAUD 921600

HardwareSerial RadarSerial(1);

// ======================================================
// LD2410C CONFIGURATION COMMANDS
// ======================================================

// Enable configuration mode
const uint8_t enableConfig[] = {
  0xFD, 0xFC, 0xFB, 0xFA,
  0x04, 0x00,
  0xFF, 0x00,
  0x01, 0x00,
  0x04, 0x03, 0x02, 0x01
};

// Enable Engineering Mode
const uint8_t enableEngineering[] = {
  0xFD, 0xFC, 0xFB, 0xFA,
  0x02, 0x00,
  0x62, 0x00,
  0x04, 0x03, 0x02, 0x01
};

// Exit configuration mode
const uint8_t endConfig[] = {
  0xFD, 0xFC, 0xFB, 0xFA,
  0x02, 0x00,
  0xFE, 0x00,
  0x04, 0x03, 0x02, 0x01
};

// ======================================================
// SEND COMMAND AND READ ACKNOWLEDGMENT
// ======================================================

void sendCommand(const uint8_t* command, size_t length) {
  RadarSerial.write(command, length);
  RadarSerial.flush();
}

void readResponse(unsigned long duration) {
  unsigned long start = millis();

  while (millis() - start < duration) {
    while (RadarSerial.available()) {
      RadarSerial.read();  // Discard response
    }
  }
}

// ======================================================
// INITIALIZE ENGINEERING MODE
// ======================================================

void configureRadar() {

  // Clear any old UART data
  while (RadarSerial.available()) {
    RadarSerial.read();
  }

  // 1. Enter configuration mode
  sendCommand(enableConfig, sizeof(enableConfig));
  readResponse(300);

  // 2. Enable Engineering Mode
  sendCommand(enableEngineering, sizeof(enableEngineering));
  readResponse(300);

  // 3. Exit configuration mode
  sendCommand(endConfig, sizeof(endConfig));
  readResponse(300);

  // Allow radar to resume data transmission
  delay(500);
}

// ======================================================
// SETUP
// ======================================================

void setup() {

  // USB serial to Python
  Serial.begin(USB_BAUD);
  delay(1000);
  Serial.println("hello");

  // UART1 connected to LD2410C
  RadarSerial.begin(
    RADAR_BAUD,
    SERIAL_8N1,
    RADAR_RX,
    RADAR_TX
  );

  delay(500);

  configureRadar();

  // Give Python time to connect.
  // Radar data will be buffered in the UART meanwhile.
}

// ======================================================
// MAIN LOOP
// ======================================================

void loop() {
  
  // Forward raw binary radar data to Python
  while (RadarSerial.available()) {

    uint8_t data = RadarSerial.read();

    Serial.write(data);
  }
}
