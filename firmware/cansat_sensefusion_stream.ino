/*
 * Cognitive CanSat — SenseFusion Telemetry Streamer (Arduino Nano / ESP32)
 * ========================================================================
 * Hardware-ready 5-10 Hz CSV streamer for:
 *   - BMP280 (I2C 0x76/0x77): ambient pressure (hPa), temp (C), altitude (m)
 *   - MPU6050 (I2C 0x68): 3-axis accel (g) & 3-axis gyro (deg/s)
 *   - NEO-6M GPS (UART D3/D4 @ 9600): latitude, longitude
 *
 * Output format (115200 baud USB-Serial or LoRa SX1278 bridge):
 *   temp,pressure,alt,gx,gy,gz,ax,ay,az,lat,lon,humidity,batteryVoltage
 *
 * Plug into laptop USB and select "Live Hardware (Serial)" in SenseFusion UI.
 */

#include <Wire.h>
#include <SoftwareSerial.h>
#include <Adafruit_BMP280.h>
#include <MPU6050.h>
#include <TinyGPSPlus.h>

Adafruit_BMP280 bmp;
MPU6050 mpu;
TinyGPSPlus gps;
SoftwareSerial gpsSerial(3, 4); // RX=D3, TX=D4

static float p0_hpa = 1013.25f;
static unsigned long lastEmitMs = 0;
static const unsigned long EMIT_INTERVAL_MS = 200; // 5 Hz stream for smooth GCS visualization

void setup() {
  Serial.begin(115200);
  gpsSerial.begin(9600);
  Wire.begin();

  if (!bmp.begin(0x76)) {
    bmp.begin(0x77);
  }
  mpu.initialize();

  // Baseline ground pressure calibration (20 samples)
  double pSum = 0.0;
  for (int i = 0; i < 20; i++) {
    pSum += bmp.readPressure() / 100.0;
    delay(25);
  }
  p0_hpa = (float)(pSum / 20.0);
}

void loop() {
  while (gpsSerial.available() > 0) {
    gps.encode(gpsSerial.read());
  }

  unsigned long now = millis();
  if (now - lastEmitMs < EMIT_INTERVAL_MS) return;
  lastEmitMs = now;

  float tempC = bmp.readTemperature();
  float pressHpa = bmp.readPressure() / 100.0f;
  float altM = bmp.readAltitude(p0_hpa);

  int16_t rawAx, rawAy, rawAz, rawGx, rawGy, rawGz;
  mpu.getMotion6(&rawAx, &rawAy, &rawAz, &rawGx, &rawGy, &rawGz);

  // MPU6050 default scales: +-2g (16384 LSB/g), +-250 deg/s (131 LSB/(deg/s))
  float ax = rawAx / 16384.0f;
  float ay = rawAy / 16384.0f;
  float az = rawAz / 16384.0f;
  float gx = rawGx / 131.0f;
  float gy = rawGy / 131.0f;
  float gz = rawGz / 131.0f;

  double lat = gps.location.isValid() ? gps.location.lat() : 0.0;
  double lon = gps.location.isValid() ? gps.location.lng() : 0.0;

  float humPct = 55.0f;  // Placeholder if DHT11/SHT31 not wired
  float battV = 7.40f;   // Replace with voltage divider ADC read if wired

  Serial.print(tempC, 2); Serial.print(',');
  Serial.print(pressHpa, 2); Serial.print(',');
  Serial.print(altM, 2); Serial.print(',');
  Serial.print(gx, 2); Serial.print(',');
  Serial.print(gy, 2); Serial.print(',');
  Serial.print(gz, 2); Serial.print(',');
  Serial.print(ax, 4); Serial.print(',');
  Serial.print(ay, 4); Serial.print(',');
  Serial.print(az, 4); Serial.print(',');
  Serial.print(lat, 6); Serial.print(',');
  Serial.print(lon, 6); Serial.print(',');
  Serial.print(humPct, 1); Serial.print(',');
  Serial.println(battV, 2);
}
