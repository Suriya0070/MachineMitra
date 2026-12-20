/*
  MachineMitra - SENSOR TEST (ESP32 + MPU-6050 + INA219 + DHT11 + MQ gas)
  ----------------------------------------------------------------------
  Tests only these 4 sensors. Nothing else needs to be connected.

  Wiring (same as the main project):
    MPU-6050 : VCC->3V3  GND->GND  SDA->GPIO21  SCL->GPIO22
    INA219   : VCC->3V3  GND->GND  SDA->GPIO21  SCL->GPIO22
               motor supply + -> VIN+ , VIN- -> motor +   (motor supply - to ESP32 GND)
    DHT11    : VCC->3V3  GND->GND  DATA->GPIO16
    MQ gas   : VCC->VIN(5V)  GND->GND  AO->10k->GPIO35 , 20k from GPIO35 to GND

  Libraries (Library Manager): Adafruit MPU6050, Adafruit INA219, Adafruit Unified Sensor,
                               Adafruit BusIO, DHT sensor library
  Board: ESP32 Dev Module.  Serial Monitor: 115200 baud.

  What "good" looks like:
    I2C scan  : 0x40 (INA219) and 0x68 (MPU-6050)
    MPU       : still ~9.8 m/s2 total, vibration < 0.1 ; shake it -> vibration goes up
    DHT11     : room temp 20-40 C, humidity 20-90 %
    INA219    : motor off ~0 mA ; motor running -> tens/hundreds of mA
    MQ        : changes when you bring a lighter's gas (unlit!) or smoke near it,
                needs ~60 s to warm up
*/
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_INA219.h>
#include <Adafruit_Sensor.h>
#include <DHT.h>

#define PIN_SDA 21
#define PIN_SCL 22
#define PIN_DHT 16
#define PIN_GAS 35

Adafruit_MPU6050 mpu;
Adafruit_INA219 ina(0x40);
DHT dht(PIN_DHT, DHT11);

bool hasMPU = false, hasINA = false;
unsigned long lastRetry = 0, lastDht = 0, bootMs = 0;
float dhtT = NAN, dhtH = NAN;
float gasBase = -1;

void i2cScan() {
  Serial.println("\n--- I2C scan (SDA 21, SCL 22) ---");
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      found++;
      const char* name = "unknown";
      if (a == 0x40) name = "INA219";
      else if (a == 0x68 || a == 0x69) name = "MPU-6050";
      else if (a == 0x3C || a == 0x3D) name = "OLED";
      Serial.printf("  found 0x%02X  (%s)\n", a, name);
    }
  }
  if (!found) Serial.println("  NOTHING found -> check 3V3, GND, SDA=21, SCL=22 on both modules");
  Serial.println("---------------------------------");
}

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

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n\n=== MachineMitra sensor test ===");
  bootMs = millis();
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);            // slow + safe for long jumper wires
  i2cScan();
  hasMPU = startMPU();
  hasINA = startINA();
  dht.begin();
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_GAS, ADC_11db);   // 0 - ~3.1 V range
  Serial.printf("MPU-6050 : %s\n", hasMPU ? "OK" : "NOT FOUND");
  Serial.printf("INA219   : %s\n", hasINA ? "OK" : "NOT FOUND");
  Serial.println("DHT11    : checked every 2 s");
  Serial.println("MQ gas   : warming up for 60 s\n");
}

void loop() {
  unsigned long now = millis();

  // retry missing I2C sensors every 5 s (so you can fix a wire without resetting)
  if (now - lastRetry > 5000) {
    lastRetry = now;
    if (!hasMPU && (hasMPU = startMPU())) Serial.println(">> MPU-6050 found now");
    if (!hasINA && (hasINA = startINA())) Serial.println(">> INA219 found now");
    if (!hasMPU || !hasINA) i2cScan();
  }

  // ---------- MPU-6050: 200 samples, total acceleration + vibration ----------
  float mag = 0, vib = 0, ax = 0, ay = 0, az = 0, mt = 0;
  bool mpuOk = false;
  if (hasMPU) {
    const int N = 200;
    static float m[200];
    double sum = 0;
    int good = 0;
    for (int i = 0; i < N; i++) {
      sensors_event_t a, g, t;
      if (mpu.getEvent(&a, &g, &t)) {
        ax = a.acceleration.x; ay = a.acceleration.y; az = a.acceleration.z; mt = t.temperature;
        m[good] = sqrtf(ax * ax + ay * ay + az * az);
        sum += m[good]; good++;
      }
      delayMicroseconds(800);
    }
    if (good > N / 2) {
      mag = sum / good;
      double v = 0;
      for (int i = 0; i < good; i++) v += (m[i] - mag) * (m[i] - mag);
      vib = sqrt(v / good);                       // RMS vibration around gravity
      mpuOk = mag > 5 && mag < 15;                // still sensor should read ~9.8
    } else {
      Serial.println("!! MPU reads failing -> loose SDA/SCL or power");
      hasMPU = false;
    }
  }

  // ---------- DHT11 (max one read every 2 s) ----------
  if (now - lastDht > 2000) {
    lastDht = now;
    dhtT = dht.readTemperature();
    dhtH = dht.readHumidity();
  }
  bool dhtOk = !isnan(dhtT) && !isnan(dhtH);

  // ---------- INA219 ----------
  float busV = 0, shuntmV = 0, mA = 0, mW = 0;
  if (hasINA) {
    busV = ina.getBusVoltage_V();
    shuntmV = ina.getShuntVoltage_mV();
    mA = ina.getCurrent_mA();
    mW = ina.getPower_mW();
  }

  // ---------- MQ gas ----------
  long raw = 0;
  for (int i = 0; i < 16; i++) raw += analogRead(PIN_GAS);
  raw /= 16;
  float pinV = analogReadMilliVolts(PIN_GAS) / 1000.0;
  float aoV = pinV * 1.5;                          // undo the 10k/20k divider
  bool warm = now - bootMs > 60000;
  if (warm && gasBase < 0) gasBase = raw;
  bool gasOk = raw > 30 && raw < 4060;             // stuck at 0 or 4095 = wiring problem

  // ---------- print ----------
  Serial.println("--------------------------------------------------");
  if (hasMPU) Serial.printf("MPU-6050 : total %.2f m/s2 (x %.2f y %.2f z %.2f)  vibration %.3f m/s2  chip %.1f C  %s\n",
                            mag, ax, ay, az, vib, mt, mpuOk ? "OK" : "CHECK (total should be ~9.8 when still)");
  else Serial.println("MPU-6050 : NOT FOUND");
  if (dhtOk) Serial.printf("DHT11    : %.1f C  %.0f %%  OK\n", dhtT, dhtH);
  else Serial.println("DHT11    : no reading -> check DATA on GPIO16, 3V3, GND (some bare DHT11 need a 10k pull-up)");
  if (hasINA) Serial.printf("INA219   : bus %.2f V  shunt %.2f mV  current %.1f mA  power %.0f mW  %s\n",
                            busV, shuntmV, mA, mW, fabs(mA) < 5 ? "(no current: motor off or not wired through VIN+/VIN-)" : "OK");
  else Serial.println("INA219   : NOT FOUND");
  Serial.printf("MQ gas   : raw %ld  pin %.2f V  sensor AO ~%.2f V  %s%s\n", raw, pinV, aoV,
                gasOk ? "OK" : "CHECK WIRING (stuck at 0 or max)",
                warm ? (gasBase > 0 && raw > gasBase * 1.4 ? "  ** GAS / SMOKE RISE **" : "") : "  (warming up)");
  Serial.printf("SUMMARY  : MPU %s | DHT %s | INA %s | MQ %s\n",
                mpuOk ? "OK" : "FAIL", dhtOk ? "OK" : "FAIL", hasINA ? "OK" : "FAIL", gasOk ? "OK" : "FAIL");
  delay(800);
}
