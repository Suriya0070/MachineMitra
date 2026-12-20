/*
  MachineMitra - SENSOR TEST 2 (adds the 2.8" TFT display + DS18B20, no touch)
  --------------------------------------------------------------------------
  Connected parts and pins:
    MPU-6050 : VCC 3V3, GND, SDA 21, SCL 22
    INA219   : VCC 3V3, GND, SDA 21, SCL 22 (motor supply + -> VIN+, VIN- -> motor +)
    DHT11    : VCC 3V3, GND, DATA 16
    MQ gas   : VCC VIN(5V), GND, AO -> 10k -> GPIO35, 20k GPIO35 -> GND
    DS18B20  : red 3V3, black GND, yellow DATA -> GPIO4, 4.7k between DATA and 3V3

    TFT 2.8" ILI9341 (14-pin header):
      VCC -> 3V3     GND -> GND      CS  -> GPIO5     RESET -> GPIO33
      DC  -> GPIO27  SDI -> GPIO23   SCK -> GPIO18    LED   -> 3V3
      SDO -> GPIO19
      T_CLK, T_CS, T_DIN, T_DO, T_IRQ -> leave NOT connected (touch not used)

  Libraries: Adafruit ILI9341, Adafruit GFX Library, Adafruit MPU6050, Adafruit INA219,
             Adafruit Unified Sensor, Adafruit BusIO, DHT sensor library, OneWire,
             DallasTemperature
  Board: ESP32 Dev Module · Serial Monitor 115200
*/
#include <Wire.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_INA219.h>
#include <Adafruit_Sensor.h>
#include <DHT.h>
#include <OneWire.h>
#include <DallasTemperature.h>

#define PIN_SDA  21
#define PIN_SCL  22
#define PIN_DHT  16
#define PIN_GAS  35
#define PIN_DS18 4
#define TFT_CS   5
#define TFT_DC   27
#define TFT_RST  33          // SCK 18, MOSI 23, MISO 19 = ESP32 hardware SPI (VSPI)

Adafruit_ILI9341 tft(TFT_CS, TFT_DC, TFT_RST);
Adafruit_MPU6050 mpu;
Adafruit_INA219 ina(0x40);
DHT dht(PIN_DHT, DHT11);
OneWire oneWire(PIN_DS18);
DallasTemperature ds(&oneWire);

bool hasMPU = false, hasINA = false, hasDS = false;
unsigned long lastRetry = 0, lastDht = 0, lastDs = 0, bootMs = 0;
float dhtT = NAN, dhtH = NAN, motorT = NAN, gasBase = -1;

// colours
#define C_BG    0x0841
#define C_CARD  0x18E3
#define C_TEXT  ILI9341_WHITE
#define C_SOFT  0x8C71
#define C_OK    0x07E0
#define C_BAD   0xF800
#define C_WARN  0xFD20
#define C_ACC   0x07FF

// ------------------------------------------------------------------ sensors
bool startMPU() {
  if (!(mpu.begin(0x68) || mpu.begin(0x69))) return false;
  mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);
  return true;
}
bool startINA() {
  if (!ina.begin()) return false;
  ina.setCalibration_32V_2A();
  return true;
}
bool startDS() {
  ds.begin();
  if (ds.getDeviceCount() == 0) return false;
  ds.setResolution(11);
  ds.setWaitForConversion(false);     // don't block the loop
  ds.requestTemperatures();
  return true;
}
void i2cScan() {
  Serial.print("I2C scan:");
  int n = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) { Serial.printf(" 0x%02X", a); n++; }
  }
  Serial.println(n ? "   (0x40 = INA219, 0x68 = MPU-6050)" : " nothing -> check 3V3/GND/SDA 21/SCL 22");
}

// ------------------------------------------------------------------ display
const char* LABEL[5] = { "Vibration", "Motor temp", "Room", "Current", "Gas (MQ)" };
const char* SENS[5]  = { "MPU-6050", "DS18B20", "DHT11", "INA219", "MQ sensor" };

void drawFrame() {
  tft.fillScreen(C_BG);
  tft.fillRect(0, 0, 320, 30, C_ACC);
  tft.setTextColor(ILI9341_BLACK); tft.setTextSize(2);
  tft.setCursor(8, 8); tft.print("MachineMitra");
  tft.setTextSize(1); tft.setCursor(170, 12); tft.print("sensor test (no touch)");
  for (int i = 0; i < 5; i++) {
    int y = 36 + i * 38;
    tft.fillRoundRect(4, y, 312, 34, 6, C_CARD);
    tft.setTextColor(C_TEXT, C_CARD); tft.setTextSize(2); tft.setCursor(12, y + 4); tft.print(LABEL[i]);
    tft.setTextColor(C_SOFT, C_CARD); tft.setTextSize(1); tft.setCursor(12, y + 23); tft.print(SENS[i]);
  }
}

// value text + status badge for one row
void row(int i, const char* value, const char* status, uint16_t col) {
  int y = 36 + i * 38;
  tft.fillRect(130, y + 2, 120, 30, C_CARD);
  tft.setTextColor(C_TEXT, C_CARD); tft.setTextSize(2);
  tft.setCursor(132, y + 10); tft.print(value);
  tft.fillRoundRect(254, y + 7, 56, 20, 5, col);
  tft.setTextColor(ILI9341_BLACK, col); tft.setTextSize(1);
  int w = strlen(status) * 6;
  tft.setCursor(254 + (56 - w) / 2, y + 13); tft.print(status);
}

void footer(int okCount, unsigned long up) {
  tft.fillRect(0, 226, 320, 14, C_BG);
  tft.setTextSize(1);
  tft.setTextColor(okCount == 5 ? C_OK : C_WARN, C_BG);
  tft.setCursor(6, 229);
  tft.printf("%d of 5 sensors OK", okCount);
  tft.setTextColor(C_SOFT, C_BG);
  tft.setCursor(220, 229);
  tft.printf("up %lus", up / 1000);
}

void tftSelfTest() {
  // read back a few status registers: 0x00 or 0xFF everywhere = SDO (MISO) not wired / no SPI link
  uint8_t pm = tft.readcommand8(ILI9341_RDMODE), mad = tft.readcommand8(ILI9341_RDMADCTL),
          pf = tft.readcommand8(ILI9341_RDPIXFMT);
  Serial.printf("TFT read-back: power 0x%02X  madctl 0x%02X  pixfmt 0x%02X  ", pm, mad, pf);
  if (pm == 0x00 || pm == 0xFF) Serial.println("-> no answer (SDO not wired is OK for drawing; if the screen is also white check CS/DC/RESET/SDI/SCK)");
  else Serial.println("-> display is talking");
  uint16_t cols[3] = { ILI9341_RED, ILI9341_GREEN, ILI9341_BLUE };
  for (int i = 0; i < 3; i++) { tft.fillScreen(cols[i]); delay(250); }
}

// ------------------------------------------------------------------ setup / loop
void setup() {
  Serial.begin(115200);
  delay(1200);
  Serial.println("\n=== MachineMitra sensor test 2 (TFT + DS18B20) ===");
  bootMs = millis();

  tft.begin();
  tft.setRotation(1);                 // landscape 320 x 240
  tftSelfTest();                      // screen flashes red, green, blue if it works
  drawFrame();

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);
  i2cScan();
  hasMPU = startMPU();
  hasINA = startINA();
  hasDS = startDS();
  dht.begin();
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_GAS, ADC_11db);
  Serial.printf("MPU-6050 %s | INA219 %s | DS18B20 %s\n", hasMPU ? "OK" : "missing", hasINA ? "OK" : "missing", hasDS ? "OK" : "missing");
}

void loop() {
  unsigned long now = millis();
  char v[24];
  int ok = 0;

  if (now - lastRetry > 5000) {       // re-detect anything missing (fix a wire without resetting)
    lastRetry = now;
    if (!hasMPU && (hasMPU = startMPU())) Serial.println(">> MPU-6050 found");
    if (!hasINA && (hasINA = startINA())) Serial.println(">> INA219 found");
    if (!hasDS && (hasDS = startDS())) Serial.println(">> DS18B20 found");
    if (!hasMPU || !hasINA) i2cScan();
  }

  // ---- MPU-6050: 200 samples -> vibration RMS around gravity
  float mag = 0, vib = 0;
  bool mpuOk = false;
  if (hasMPU) {
    static float m[200];
    double sum = 0; int good = 0;
    for (int i = 0; i < 200; i++) {
      sensors_event_t a, g, t;
      if (mpu.getEvent(&a, &g, &t)) {
        m[good] = sqrtf(a.acceleration.x * a.acceleration.x + a.acceleration.y * a.acceleration.y + a.acceleration.z * a.acceleration.z);
        sum += m[good++];
      }
      delayMicroseconds(800);
    }
    if (good > 100) {
      mag = sum / good;
      double s2 = 0;
      for (int i = 0; i < good; i++) s2 += (m[i] - mag) * (m[i] - mag);
      vib = sqrt(s2 / good);
      mpuOk = mag > 5 && mag < 15;
    } else hasMPU = false;
  }
  if (hasMPU) { snprintf(v, sizeof(v), "%.3f m/s2", vib); row(0, v, mpuOk ? (vib > 1.0 ? "SHAKING" : "OK") : "CHECK", mpuOk ? (vib > 1.0 ? C_WARN : C_OK) : C_WARN); }
  else row(0, "--", "MISSING", C_BAD);
  if (mpuOk) ok++;

  // ---- DS18B20 (conversion started last time, read now)
  if (hasDS && now - lastDs > 750) {
    lastDs = now;
    float t = ds.getTempCByIndex(0);
    motorT = (t == DEVICE_DISCONNECTED_C || t < -50 || t > 125) ? NAN : t;
    ds.requestTemperatures();
    if (isnan(motorT) && t == DEVICE_DISCONNECTED_C) hasDS = false;
  }
  bool dsOk = hasDS && !isnan(motorT);
  if (dsOk) { snprintf(v, sizeof(v), "%.1f C", motorT); row(1, v, motorT > 60 ? "HOT" : "OK", motorT > 60 ? C_WARN : C_OK); ok++; }
  else row(1, "--", "MISSING", C_BAD);

  // ---- DHT11 (one read every 2 s)
  if (now - lastDht > 2000) { lastDht = now; dhtT = dht.readTemperature(); dhtH = dht.readHumidity(); }
  bool dhtOk = !isnan(dhtT) && !isnan(dhtH);
  if (dhtOk) { snprintf(v, sizeof(v), "%.0fC %.0f%%", dhtT, dhtH); row(2, v, "OK", C_OK); ok++; }
  else row(2, "--", "NO DATA", C_BAD);

  // ---- INA219
  float mA = 0, busV = 0;
  if (hasINA) {
    mA = ina.getCurrent_mA(); busV = ina.getBusVoltage_V();
    snprintf(v, sizeof(v), "%.0f mA", mA);
    row(3, v, fabs(mA) < 5 ? "NO LOAD" : "OK", fabs(mA) < 5 ? C_WARN : C_OK);
    ok++;
  } else row(3, "--", "MISSING", C_BAD);

  // ---- MQ gas (through the 10k/20k divider)
  long raw = 0;
  for (int i = 0; i < 16; i++) raw += analogRead(PIN_GAS);
  raw /= 16;
  bool warm = now - bootMs > 60000;
  if (warm && gasBase < 0) gasBase = raw;
  bool gasOk = raw > 30 && raw < 4060;
  bool gasHigh = warm && gasBase > 0 && raw > gasBase * 1.4;
  snprintf(v, sizeof(v), "%ld", raw);
  if (!gasOk) row(4, v, "WIRING", C_BAD);
  else if (!warm) row(4, v, "WARMING", C_WARN);
  else row(4, v, gasHigh ? "GAS!" : "OK", gasHigh ? C_BAD : C_OK);
  if (gasOk) ok++;

  footer(ok, now - bootMs);

  Serial.printf("vib %.3f (total %.2f) | motor %.1fC | room %.1fC %.0f%% | %.1f mA %.2f V | gas %ld%s | %d/5 OK\n",
                vib, mag, dsOk ? motorT : 0.0f, dhtOk ? dhtT : 0.0f, dhtOk ? dhtH : 0.0f, mA, busV, raw,
                warm ? "" : " (warming)", ok);
  delay(500);
}
