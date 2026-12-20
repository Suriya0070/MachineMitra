/*
  MachineMitra v4 - Smart Machine Health & Production Tracker
  Smart engine: per-machine learned vibration fingerprint (FFT), anomaly score,
  persistence + context checks (ignores knocks / motor-off shaking / sensor glitches),
  fault diagnosis, temperature trend + time-to-limit prediction.
  v5: LOAD-AWARE learning (up to 4 load modes per machine: vibration expected for the
  present load), MQ smell sensor with learned product-smell level + heat/current fusion
  to separate burning from normal product smell, relay hard-off fix, touch fixes.
  HackZen '26 | PS3 | Board: ESP32 WROOM-32 (38 pin)

  4 machine profiles (each with its own temperature / vibration / current limit).
  The selected ("active") machine is the one this node is attached to: live sensors
  and the relay use its limits. Over the limit -> relay OFF. Relay comes back ON
  automatically only after the machine is back to normal (temp below limit - 3 C,
  vibration below 70% of limit, held for 5 s, at least 10 s off). 3 auto-restarts
  within 3 minutes -> LOCKOUT (operator must press START).

  Display: 2.8" ILI9341 240x320 SPI TFT. TOUCH IS OFF (USE_TOUCH = false): leave T_CLK, T_CS,
           T_DIN, T_DO, T_IRQ unconnected. The screen shows the 4 machines; all control is on the
           web page (start/stop, auto/watch-only, limits, learn, auto restart, buzzer, display).
  MOTOR (L298N version, USE_L298N = true):
    12V adapter + -> L298N +12V        12V adapter - -> L298N GND  (+ ESP32 GND on the same screw)
    L298N OUT1 -> INA219 VIN+          INA219 VIN- -> motor +       motor - -> L298N OUT2
    ESP32 GPIO32 -> L298N IN1          L298N IN2 -> GND             ENA jumper ON
    INA219: VCC->3V3 GND->GND SDA->21 SCL->22
  Sensors: INA219 (current), DS18B20 (motor temp), MPU6050 (vibration),
           MQ gas sensor (burning smell), DHT11 (room), relay, buzzer, RGB LED

  Libraries (Library Manager):
    Adafruit ILI9341, Adafruit GFX Library, XPT2046_Touchscreen (Paul Stoffregen),
    Adafruit INA219, Adafruit MPU6050, Adafruit Unified Sensor, Adafruit BusIO,
    OneWire, DallasTemperature, DHT sensor library

  App: connect phone to Wi-Fi "MachineMitra" (password 12345678), open http://192.168.4.1
*/

#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <SPI.h>
#include <Preferences.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <XPT2046_Touchscreen.h>
#include <Adafruit_INA219.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <DHT.h>

// ---------------- PINS ----------------
// I2C sensors
#define PIN_SDA    21   // INA219 + MPU6050
#define PIN_SCL    22
// one-wire / single pin sensors
#define PIN_DS18   4    // DS18B20 data (4.7k pull-up to 3.3V if bare probe)
#define PIN_DHT    16   // DHT11 data
#define PIN_GAS    35   // MQ sensor AO through 10k/20k divider (ADC1, input only)
// outputs
#define PIN_RELAY  32   // relay IN
#define PIN_BUZZ   25   // active buzzer
#define PIN_LED_R  13   // RGB LED (common cathode, 220R each) - optional
#define PIN_LED_G  12
#define PIN_LED_B  2
// TFT on the hardware SPI bus (VSPI)
#define TFT_SCK    18   // TFT SCK  + T_CLK
#define TFT_MOSI   23   // TFT SDI  + T_DIN
#define TFT_MISO   19   // TFT SDO  + T_DO
#define TFT_CS     5
#define TFT_DC     27
#define TFT_RST    33
// TOUCH has its OWN SPI bus (HSPI) so it never fights the display on MISO
#define TOUCH_CLK  26   // T_CLK
#define TOUCH_DIN  15   // T_DIN
#define TOUCH_DO   34   // T_DO  (input-only pin, fine for data in)
#define TOUCH_CS   14   // T_CS
#define TOUCH_IRQ  36   // T_IRQ (optional, VP pin, input only)

// ---------------- SETTINGS ----------------
const char* AP_SSID = "MachineMitra";
const char* AP_PASS = "12345678";

// ---- motor switch ----
// USE_L298N = true : L298N motor driver. GPIO32 -> IN1, IN2 -> GND, ENA jumper ON.  HIGH = motor ON, LOW = OFF
// USE_L298N = false: relay module (blue 5V relay, switches ON with LOW)
#define USE_L298N true
#if USE_L298N
bool  RELAY_ACTIVE_LOW = false;  // L298N: IN1 HIGH = run
bool  RELAY_OFF_HIGHZ  = false;  // L298N: OFF = drive IN1 LOW (never leave it floating)
#else
bool  RELAY_ACTIVE_LOW = true;   // most blue relay modules switch ON with LOW
bool  RELAY_OFF_HIGHZ  = true;   // OFF = pin released (fixes 5V relay boards that stay ON with a 3.3V HIGH)
#endif
bool  AUTO_TRIP        = true;   // relay OFF automatically when over a limit

float VIB_TRIP_FRAC = 0.8;       // vibration STOP level = 80% of the vibration limit (same level that shows WARNING)
float TH_OFF_A      = 0.03;      // below = machine has no current (OFF)
const unsigned long GAS_WARM_MS = 60000;  // MQ heater warm-up before smell is judged
const float TEMP_HYST       = 3.0;     // restart only below (limit - 3 C)
const float VIB_RESUME_FRAC = 0.70;    // restart only below 70% of vibration limit
const unsigned long MIN_OFF_MS      = 10000;   // stay off at least 10 s after a trip
const unsigned long NORMAL_HOLD_MS  = 5000;    // must stay normal for 5 s
const unsigned long LOCK_WINDOW_MS  = 180000;  // 3 auto-restarts in 3 min -> lockout
const int           LOCK_MAX_RESTARTS = 3;
unsigned long IDLE_AFTER_MS  = 15000;  // running but no part for this long = IDLE
unsigned long START_GRACE_MS = 2000;   // ignore motor start surge

bool  USE_TOUCH     = false;     // false = touch panel not used: the TFT only SHOWS status, everything is controlled from the web page
const uint32_t I2C_HZ = 200000;  // I2C speed. 200 kHz is enough for 1 kHz sampling and more tolerant of jumper wires
bool  USE_TOUCH_IRQ = false;     // set true only if T_IRQ is wired to GPIO 36 AND has a 10k pull-up to 3.3V
int   TOUCH_MIN_Z   = 350;       // minimum pressure for a real touch (raise if ghost touches remain)
bool  buzzerOn = true, autoRestart = true;   // changed from the SET screen
// MANUAL mode = monitor only: no alerts, no automatic relay cut-off (workshops often keep
// running a machine with a known issue until the repair day). Everything is still measured,
// logged and sent to the backend, plus a "would have stopped" event for later analysis.
bool  manualMode = false;
bool  smokeCutInManual = true;    // fire safety: burning smell still cuts power in manual (can be turned off)
unsigned long lastManualEv = 0;
// ---- camera safety guard (ESP32-CAM + laptop vision) ----
int guardZone = 0;                       // 0 clear, 1 person in WARNING zone, 2 person in DANGER zone
unsigned long guardSeenMs = 0;           // last report from the vision system
unsigned long personDangerMs = 0;        // last time a person was in the danger zone
unsigned long lastGuardEv = 0;
bool personCutInManual = true;           // human safety stops the machine even in Watch-only mode
uint8_t themeIdx = 0;                        // 0 = colour, 1 = black & white

// touch calibration (watch "[TOUCH] raw" lines in Serial Monitor and adjust)
int  TS_MINX = 300, TS_MAXX = 3800, TS_MINY = 300, TS_MAXY = 3800;   // used only until calibrated
bool TS_FLIP_X = false, TS_FLIP_Y = false;
// 4-point calibration result (saved in flash): screen = a * raw + b, with optional X/Y swap
struct TouchCal { uint8_t valid, swap; float ax, bx, ay, by; };
TouchCal tcal = { 0, 0, 0, 0, 0, 0 };

// ---------------- MACHINE PROFILES ----------------
struct Machine { char name[13]; float tLim; float vLim; float aLim; };
Machine mc[4] = {
  { "Lathe",    40.0, 1.50, 0.80 },
  { "Drill",    38.0, 1.20, 0.80 },
  { "Grinder",  45.0, 2.00, 1.00 },
  { "Conveyor", 35.0, 1.00, 0.60 },
};
int active = 0;
Preferences prefs;

// learned healthy fingerprint of each machine (saved in flash)
struct Baseline {
  uint8_t valid;
  float rmsM, rmsS, crestM, crestS, ampM, ampS, domF, harm, matchM, matchS, gasM, gasS;
  float band[3];
  float spec[32];
};
// Each machine can learn up to 4 LOAD MODES (e.g. empty, light, normal, heavy).
// base[active] is the mode that fits the present load (rmsM = vibration expected now).
#define NREG 4
Baseline regs[4][NREG];
Baseline base[4];
int selReg = -1, nRegs = 0;
float expRms = 0;            // vibration expected at the present load
bool loadExplains = false;   // vibration higher than the lightest mode but explained by load

// touch button rectangle (declared early so Arduino's auto-prototypes see it)
struct Btn { int16_t x, y, w, h; };
enum Screen { SCR_HOME, SCR_MACHINE, SCR_SETTINGS, SCR_SMART, SCR_CAL };

// ---------------- OBJECTS ----------------
Adafruit_ILI9341 tft(TFT_CS, TFT_DC, TFT_RST);
SPIClass touchSPI(HSPI);
XPT2046_Touchscreen ts(TOUCH_CS);
Adafruit_INA219 ina;
Adafruit_MPU6050 mpu;
OneWire oneWire(PIN_DS18);
DallasTemperature ds18(&oneWire);
DHT dht(PIN_DHT, DHT11);
WebServer server(80);

bool hasINA = false, hasMPU = false, hasTemp = false, hasDHT = false, hasGas = false;
int  dsCount = 0, dsFail = 0;

enum MState { S_OFF, S_IDLE, S_RUNNING, S_WARNING, S_TRIPPED, S_STOPPED, S_LOCKOUT };
const char* STATE_NAME[] = { "OFF", "IDLE", "RUNNING", "WARNING", "TRIPPED", "STOPPED", "LOCKOUT" };
MState state = S_STOPPED;

enum Reason { R_NONE, R_TEMP, R_VIB, R_CUR, R_ANOM, R_SMOKE, R_PERSON, R_WARN };
const char* REASON_NAME[] = { "", "overheat", "vibration", "overload", "anomaly", "burning smell", "person in danger zone", "warning too long" };
unsigned long WARN_TRIP_MS = 10000;   // a WARNING that lasts this long also turns the relay OFF (0 = never)
unsigned long warnSinceMs = 0;

// live values
float amps = 0, ampsEMA = 0, volts = 0, watts = 0;
float tempC = 0, ambC = 0, hum = 0;
float vibRMS = 0, vibEMA = 0;
float health = 100;

// production + time accounting
unsigned long partCount = 0, lastPartMs = 0;   // parts = load cycles (product loading the motor)
bool loadHigh = false;
unsigned long msRun = 0, msIdle = 0, msOff = 0, msAlarm = 0;
double energyWh = 0, idleWh = 0;

// relay / protection
bool relayOn = false, tripped = false, lockout = false;
Reason tripReason = R_NONE;
unsigned long lastStartMs = 0, tripMs = 0, normalSinceMs = 0;
unsigned long restartTimes[LOCK_MAX_RESTARTS] = {0};
int restartIdx = 0;

// timers
unsigned long lastTick = 0, lastPing = 0, lastTempReq = 0, lastDsScan = 0, lastDht = 0, lastTft = 0, lastSerial = 0;
unsigned long lastTouchMs = 0, saveAtMs = 0;

// vibration accumulator
double vSum = 0, vSumSq = 0;
int vN = 0;

// ---------------- EVENT LOG ----------------
struct Ev { unsigned long t; char msg[48]; };
const int EV_MAX = 12;
Ev evs[EV_MAX];
int evHead = 0, evCount = 0;

void logEvent(const char* m) {
  evs[evHead].t = millis();
  strncpy(evs[evHead].msg, m, sizeof(evs[evHead].msg) - 1);
  evs[evHead].msg[sizeof(evs[evHead].msg) - 1] = 0;
  evHead = (evHead + 1) % EV_MAX;
  if (evCount < EV_MAX) evCount++;
  Serial.printf("[EVENT] %s\n", m);
}

// ---------------- STORAGE ----------------
void saveMachines() {
  prefs.begin("mm", false);
  prefs.putBytes("mc", mc, sizeof(mc));
  prefs.putUChar("act", (uint8_t)active);
  prefs.end();
}

void loadMachines() {
  if (!prefs.begin("mm", false)) return;
  if (prefs.getBytesLength("mc") == sizeof(mc)) prefs.getBytes("mc", mc, sizeof(mc));
  active = prefs.getUChar("act", 0);
  themeIdx = prefs.getUChar("th", 0) ? 1 : 0;
  buzzerOn = prefs.getBool("bz", true);
  autoRestart = prefs.getBool("ar", true);
  manualMode = prefs.getBool("man", false);
  smokeCutInManual = prefs.getBool("smc", true);
  if (prefs.getBytesLength("regs") == sizeof(regs)) prefs.getBytes("regs", regs, sizeof(regs));
  if (prefs.getBytesLength("tcal") == sizeof(tcal)) prefs.getBytes("tcal", &tcal, sizeof(tcal));
  for (int m = 0; m < 4; m++) { base[m].valid = 0; for (int r = 0; r < NREG; r++) if (regs[m][r].valid) { base[m] = regs[m][r]; break; } }
  prefs.end();
  if (active < 0 || active > 3) active = 0;
  for (int i = 0; i < 4; i++) mc[i].name[sizeof(mc[i].name) - 1] = 0;
}

// ---------------- HELPERS ----------------
void setRelay(bool on) {
  relayOn = on;
  if (RELAY_ACTIVE_LOW && !on && RELAY_OFF_HIGHZ) {
    pinMode(PIN_RELAY, INPUT);          // released: the board's own pull-up switches it OFF fully
  } else {
    pinMode(PIN_RELAY, OUTPUT);
    digitalWrite(PIN_RELAY, RELAY_ACTIVE_LOW ? !on : on);
  }
}

void setLED(bool r, bool g, bool b) {
  digitalWrite(PIN_LED_R, r); digitalWrite(PIN_LED_G, g); digitalWrite(PIN_LED_B, b);
}

float penalty(float v, float lo, float hi, float weight) {
  if (hi <= lo) return 0;
  float x = (v - lo) / (hi - lo);
  if (x < 0) x = 0;
  if (x > 1) x = 1;
  return x * weight;
}

extern float sScore;   // from the smart engine below
float computeHealth() {
  const Machine& m = mc[active];
  float h = 100;
  if (hasTemp) h -= penalty(tempC, m.tLim - 10, m.tLim, 40);
  if (base[active].valid && relayOn) h -= penalty(sScore, 1.0, 4.0, 45);   // learned fingerprint
  else if (hasMPU) h -= penalty(vibEMA, m.vLim * 0.3, m.vLim, 35);
  if (hasINA)  h -= penalty(ampsEMA, m.aLim * 0.4, m.aLim, 25);
  return h < 0 ? 0 : h;
}

float utilizationPct() {
  unsigned long total = msRun + msIdle + msOff + msAlarm;
  return total ? 100.0 * msRun / total : 0;
}

float partsPerHour() {
  unsigned long total = msRun + msIdle + msOff + msAlarm;
  return total ? partCount * 3600000.0 / total : 0;
}

float resumeTemp() { return mc[active].tLim - TEMP_HYST; }

// ---------------- SENSOR READS ----------------
// DS18B20: (re)scan the bus. Called at boot and every 5 s while nothing is found.
void dsInit() {
  ds18.begin();
  dsCount = ds18.getDeviceCount();
  if (dsCount > 0) {
    ds18.setResolution(11);
    ds18.setWaitForConversion(false);
    ds18.requestTemperatures();
    dsFail = 0;
  }
}

void updateTemp(unsigned long now) {
  if (dsCount == 0) {
    hasTemp = false;
    if (now - lastDsScan > 5000) {
      lastDsScan = now;
      dsInit();
      if (dsCount) { logEvent("DS18B20 found"); lastTempReq = now; }
    }
    return;
  }
  if (now - lastTempReq < 800) return;     // 11-bit conversion = 375 ms
  float t = ds18.getTempCByIndex(0);
  if (t == DEVICE_DISCONNECTED_C || t < -55 || t > 125) {
    if (++dsFail >= 3) { hasTemp = false; dsCount = 0; logEvent("DS18B20 lost"); }
  } else if (!(t == 85.0 && !hasTemp) && plausibleTemp(t)) {    // 85.0 = power-on value
    tempC = t; hasTemp = true; dsFail = 0;
  }
  ds18.requestTemperatures();
  lastTempReq = now;
}

// ================================================================
//        SMART ENGINE: learned fingerprint + context checks
// ================================================================
// Why fixed limits are not enough: every machine vibrates and warms up
// while it runs. So each machine first LEARNS its own healthy "fingerprint"
// (vibration level, frequency spectrum, peakiness, current). After that we
// alarm only on DEVIATION from that fingerprint, only if it LASTS, and only
// if the CONTEXT makes sense (motor really running, not just started, not a
// knock on the table, not a sensor glitch).
//
// A background task on core 0 samples the MPU6050 at 1 kHz (256 samples,
// ~0.26 s window), runs an FFT and also reads the INA219.

#define FFT_N      256
#define FS_HZ      1000.0f
#define BIN_HZ     (FS_HZ / FFT_N)          // 3.9 Hz per bin
#define NBINS      (FFT_N / 2)
#define SPEC_BANDS 32                       // fingerprint resolution (15.6 Hz each)

struct VibWin { float rms, crest, amps, volts; float P[NBINS]; uint32_t seq; };
VibWin shared;                               // written by task, copied by loop
portMUX_TYPE winMux = portMUX_INITIALIZER_UNLOCKED;
uint8_t mpuAddr = 0x68;

// --- live smart results (main loop) ---
float sSpec[SPEC_BANDS];                     // current fingerprint (unit vector)
float sBand[3];                              // energy share low / mid / high
float sDomF = 0, sCrest = 0, sMatch = 1, sScore = 0, sHarm = 0;
float zRms = 0, zSpec = 0, zCrest = 0, zAmp = 0;
int   anomCount = 0;                         // persistence counter
bool  anomaly = false;                       // confirmed (lasted > ~2 s)
int   spikeRun = 0;                          // windows of a short spike
unsigned long ignoredSpikes = 0, ignoredOff = 0, ignoredGlitch = 0;
unsigned long lastOffEv = 0, lastSpikeEv = 0;
float offNoise = 0.05;                       // vibration floor when motor is off
int   vibHardCount = 0;                      // hard-limit persistence
uint32_t lastSeq = 0;
String diagText = "Learning needed", heatText = "";

// --- smell (MQ) ---
float gasRaw = 0, gasEMA = 0, gasClean = 0, gasSlope = 0, zGas = 0;
float gasHist[20]; int gasHead = 0, gasCnt = 0;
unsigned long gasStartMs = 0, lastGasMs = 0, lastGasHist = 0;
int smellCount = 0, smokeCount = 0;
bool smellAlert = false, smokeTrip = false;
String smellText = "Smell sensor warming up";

// --- learning ---
bool learning = false;
unsigned long learnStartMs = 0;
const unsigned long LEARN_MS = 20000;
const int LEARN_MAX = 90;
float learnSpec[LEARN_MAX][SPEC_BANDS];
int   learnN = 0;
double lRms, lRms2, lCrest, lCrest2, lAmp, lAmp2, lDom, lBand[3], lHarm, lGas, lGas2;

// --- temperature trend ---
const int TH_N = 60;                         // 2 min of history, one sample / 2 s
float tHist[TH_N];
int   tHead = 0, tCount = 0;
unsigned long lastTHist = 0;
float tSlope = 0, tSlopePrev = 0;            // C per minute (last 60 s, previous 60 s)
float ttlMin = -1;                           // minutes to temperature limit (-1 = not heading there)

// ---------- tiny radix-2 FFT ----------
void fft(float* re, float* im, int n) {
  for (int i = 1, j = 0; i < n; i++) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (int len = 2; len <= n; len <<= 1) {
    float ang = -2 * PI / len, wr = cos(ang), wi = sin(ang);
    for (int i = 0; i < n; i += len) {
      float cr = 1, ci = 0;
      for (int k = 0; k < len / 2; k++) {
        float ur = re[i + k], ui = im[i + k];
        float vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
        float vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ur + vr; im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
        float nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}

volatile uint32_t i2cErr = 0;
bool mpuRaw(int16_t& ax, int16_t& ay, int16_t& az) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) { i2cErr++; return false; }
  if (Wire.requestFrom(mpuAddr, (uint8_t)6) != 6) { i2cErr++; return false; }
  ax = (Wire.read() << 8) | Wire.read();
  ay = (Wire.read() << 8) | Wire.read();
  az = (Wire.read() << 8) | Wire.read();
  // all-ones / saturated = bus error, not real acceleration
  if ((ax == -1 && ay == -1 && az == -1) || ax == -32768 || ay == -32768 || az == -32768) { i2cErr++; return false; }
  return true;
}

void sensorTask(void*) {
  static int16_t ax[FFT_N], ay[FFT_N], az[FFT_N];
  static float re[FFT_N], im[FFT_N], P[NBINS], win[FFT_N];
  const float G = 9.80665f / 8192.0f;              // +-4 g range
  for (int i = 0; i < FFT_N; i++) win[i] = 0.5f - 0.5f * cos(2 * PI * i / (FFT_N - 1));   // Hann
  for (;;) {
    float rms = 0, crest = 0;
    if (hasMPU) {
      TickType_t wake = xTaskGetTickCount();
      for (int i = 0; i < FFT_N; i++) {
        vTaskDelayUntil(&wake, 1);                   // 1 kHz (1 ms RTOS tick), lets Wi-Fi run
        if (!mpuRaw(ax[i], ay[i], az[i])) { ax[i] = i ? ax[i - 1] : 0; ay[i] = i ? ay[i - 1] : 0; az[i] = i ? az[i - 1] : 0; }
      }
      // remove gravity (mean), time-domain RMS + crest factor
      double mx = 0, my = 0, mz = 0;
      for (int i = 0; i < FFT_N; i++) { mx += ax[i]; my += ay[i]; mz += az[i]; }
      mx /= FFT_N; my /= FFT_N; mz /= FFT_N;
      double ss = 0, pk = 0;
      for (int i = 0; i < FFT_N; i++) {
        double dx = ax[i] - mx, dy = ay[i] - my, dz = az[i] - mz, m2 = dx * dx + dy * dy + dz * dz;
        ss += m2; if (m2 > pk) pk = m2;
      }
      rms = sqrt(ss / FFT_N) * G;
      crest = rms > 0.0001f ? sqrt(pk) * G / rms : 0;
      // power spectrum, summed over the 3 axes
      for (int k = 0; k < NBINS; k++) P[k] = 0;
      for (int a = 0; a < 3; a++) {
        int16_t* s = a == 0 ? ax : a == 1 ? ay : az;
        double m = a == 0 ? mx : a == 1 ? my : mz;
        for (int i = 0; i < FFT_N; i++) { re[i] = (s[i] - m) * G * win[i]; im[i] = 0; }
        fft(re, im, FFT_N);
        for (int k = 0; k < NBINS; k++) P[k] += re[k] * re[k] + im[k] * im[k];
      }
    } else {
      for (int k = 0; k < NBINS; k++) P[k] = 0;
      delay(250);
    }
    float a = 0, v = 0;
    if (hasINA) {
      for (int i = 0; i < 3; i++) a += fabs(ina.getCurrent_mA()) / 1000.0f;
      a /= 3;
      v = ina.getBusVoltage_V();
    }
    portENTER_CRITICAL(&winMux);
    shared.rms = rms; shared.crest = crest; shared.amps = a; shared.volts = v;
    memcpy(shared.P, P, sizeof(P));
    shared.seq++;
    portEXIT_CRITICAL(&winMux);
    vTaskDelay(1);
  }
}

// ---------- feature extraction ----------
static VibWin cur;   // loop's private copy

void extractFeatures() {
  // fingerprint: amplitude in 32 bands (skip < 8 Hz), unit length
  double n2 = 0, tot = 0;
  for (int b = 0; b < SPEC_BANDS; b++) {
    double e = 0;
    for (int k = b * 4; k < b * 4 + 4; k++) if (k >= 3) e += cur.P[k];
    sSpec[b] = sqrt(e); n2 += e; tot += e;
  }
  float nn = sqrt(n2);
  for (int b = 0; b < SPEC_BANDS; b++) sSpec[b] = nn > 1e-9 ? sSpec[b] / nn : 0;
  // bands: low 8-43 Hz, mid 43-121 Hz, high 121-500 Hz
  double lo = 0, mi = 0, hi = 0, pk = 0; int pkK = 3;
  for (int k = 3; k < NBINS; k++) {
    if (k <= 10) lo += cur.P[k]; else if (k <= 30) mi += cur.P[k]; else hi += cur.P[k];
    if (cur.P[k] > pk) { pk = cur.P[k]; pkK = k; }
  }
  double s = lo + mi + hi;
  sBand[0] = s > 0 ? lo / s : 0; sBand[1] = s > 0 ? mi / s : 0; sBand[2] = s > 0 ? hi / s : 0;
  sDomF = pkK * BIN_HZ;
  sCrest = cur.crest;
  // harmonic ratio: energy at 2x and 3x of the learned running frequency vs 1x
  Baseline& B = base[active];
  float f1 = B.valid ? B.domF : sDomF;
  int k1 = (int)(f1 / BIN_HZ + 0.5f);
  auto around = [&](int k) { double e = 0; for (int j = k - 1; j <= k + 1; j++) if (j >= 2 && j < NBINS) e += cur.P[j]; return e; };
  double e1 = around(k1), e23 = around(2 * k1) + around(3 * k1);
  sHarm = e1 > 1e-9 ? e23 / e1 : 0;
}

float cosMatch(const float* a, const float* b) {
  double d = 0;
  for (int i = 0; i < SPEC_BANDS; i++) d += a[i] * b[i];
  return d;
}

// ---------- learning ----------
bool motorRunning(unsigned long now) {
  if (!relayOn || now - lastStartMs < 3000) return false;     // ignore start-up surge
  return hasINA ? ampsEMA >= TH_OFF_A : true;
}

void startLearning() {
  learning = true; learnStartMs = millis(); learnN = 0;
  lRms = lRms2 = lCrest = lCrest2 = lAmp = lAmp2 = lDom = lHarm = lGas = lGas2 = 0;
  lBand[0] = lBand[1] = lBand[2] = 0;
  char m[48]; snprintf(m, sizeof(m), "M%d: learning this load mode (20 s)", active + 1); logEvent(m);
}

void finishLearning() {
  learning = false;
  if (learnN < 15) { logEvent("Learning failed: machine not running"); return; }
  Baseline T; memset(&T, 0, sizeof(T));
  Baseline& B = T;
  int n = learnN;
  auto sd = [&](double s, double s2) { double v = s2 / n - (s / n) * (s / n); return (float)sqrt(v > 0 ? v : 0); };
  B.rmsM = lRms / n;   B.rmsS = sd(lRms, lRms2);
  B.crestM = lCrest / n; B.crestS = sd(lCrest, lCrest2);
  B.ampM = lAmp / n;   B.ampS = sd(lAmp, lAmp2);
  B.domF = lDom / n;   B.harm = lHarm / n;
  B.gasM = lGas / n;   B.gasS = sd(lGas, lGas2);
  for (int i = 0; i < 3; i++) B.band[i] = lBand[i] / n;
  // mean fingerprint, then how closely each learning window matched it
  for (int b = 0; b < SPEC_BANDS; b++) { double s = 0; for (int w = 0; w < n; w++) s += learnSpec[w][b]; B.spec[b] = s / n; }
  double nn = 0; for (int b = 0; b < SPEC_BANDS; b++) nn += B.spec[b] * B.spec[b];
  nn = sqrt(nn); for (int b = 0; b < SPEC_BANDS; b++) B.spec[b] = nn > 0 ? B.spec[b] / nn : 0;
  double ms = 0, ms2 = 0;
  for (int w = 0; w < n; w++) { float c = cosMatch(learnSpec[w], B.spec); ms += c; ms2 += c * c; }
  B.matchM = ms / n; B.matchS = sd(ms, ms2);
  B.valid = 1;
  // store as a load mode: replace the mode with similar load, else use a free slot
  int slot = -1;
  for (int r = 0; r < NREG; r++) {
    const Baseline& R = regs[active][r];
    if (!R.valid) continue;
    bool same = hasINA ? fabs(R.ampM - B.ampM) < max(0.12f * B.ampM, 0.04f)
                       : (fabs(R.domF - B.domF) <= 2 * BIN_HZ && cosMatch(R.spec, B.spec) > 0.95f);
    if (same) { slot = r; break; }
  }
  if (slot < 0) for (int r = 0; r < NREG; r++) if (!regs[active][r].valid) { slot = r; break; }
  if (slot < 0) slot = NREG - 1;
  regs[active][slot] = B;
  base[active] = B;
  // safety backstops derived from ALL learned modes (heaviest normal mode x 3)
  Machine& m = mc[active];
  float maxR = 0, maxA = 0;
  for (int r = 0; r < NREG; r++) if (regs[active][r].valid) { maxR = max(maxR, regs[active][r].rmsM); maxA = max(maxA, regs[active][r].ampM); }
  // keep the user's limits; only raise them if they are so low that normal running would trip
  if (hasMPU && m.vLim * VIB_TRIP_FRAC < maxR * 1.5f) m.vLim = (maxR * 1.5f) / VIB_TRIP_FRAC;
  if (hasINA && maxA > TH_OFF_A && m.aLim < maxA * 1.3f) m.aLim = maxA * 1.3f;
  saveMachines();
  saveBaselines();
  anomCount = 0; anomaly = false;
  char e[48];
  snprintf(e, sizeof(e), "M%d mode %d: %.2fm/s2 %.0fHz %.2fA", active + 1, slot + 1, B.rmsM, B.domF, B.ampM);
  logEvent(e);
}

// ---------- diagnosis: what kind of fault looks like this? ----------
String diagnose() {
  const Baseline& B = base[active];
  if (hasINA && zAmp > 3 && sDomF < B.domF - 2 * BIN_HZ) return "Jam/overload: current up, speed down";
  if (hasINA && zAmp > 3)  return "Overload: drawing more current than normal";
  if (hasINA && zAmp < -3) return "Under-load: belt slip / no load";
  float dLo = sBand[0] - B.band[0], dMi = sBand[1] - B.band[1], dHi = sBand[2] - B.band[2];
  if ((dHi > 0.12 && dHi >= dLo && dHi >= dMi) || zCrest > 3) return "Bearing wear / rubbing (high-freq impacts)";
  if (sHarm > B.harm * 2 + 0.2) return "Looseness/misalignment (2x,3x harmonics)";
  if (zRms > 3 && fabs(sDomF - B.domF) <= 2 * BIN_HZ) return "Imbalance (strong at running speed)";
  return "Unusual vibration pattern";
}

// ---------- per-window analysis ----------
void analyseWindow(unsigned long now) {
  extractFeatures();
  if (hasINA) {
    amps = cur.amps; volts = cur.volts; watts = amps * volts;
    ampsEMA = ampsEMA * 0.7 + amps * 0.3;
  }
  vibRMS = cur.rms;
  vibEMA = vibEMA * 0.7 + vibRMS * 0.3;
  bool run = motorRunning(now);

  // VIBRATION STOP: motor switched ON + vibration at/above 80% of the limit for ~0.6 s -> stop.
  // Checked before everything else so it works before learning and even if the current reading is low.
  float vTrip = mc[active].vLim * VIB_TRIP_FRAC;
  bool vibHigh = relayOn && !learning && now - lastStartMs > START_GRACE_MS && (vibRMS >= vTrip || vibEMA >= vTrip);
  vibHardCount = vibHigh ? vibHardCount + 1 : 0;

  // 1) motor OFF but table shaking -> external vibration, never a machine fault
  if (!run) {
    if (!relayOn || (hasINA && ampsEMA < TH_OFF_A)) {
      if (vibRMS > max(0.15f, offNoise * 4)) {
        ignoredOff++;
        if (now - lastOffEv > 10000) { logEvent("Vibration while motor OFF: external, ignored"); lastOffEv = now; }
      } else {
        offNoise = offNoise * 0.95f + vibRMS * 0.05f;
      }
    }
    anomCount = 0; anomaly = false; sScore = 0; spikeRun = 0;
    diagText = learning ? "Learning: start the machine" : "Motor not running";
    if (learning && now - learnStartMs > LEARN_MS) finishLearning();
    return;
  }

  // 2) learning mode: collect the healthy fingerprint
  if (learning) {
    if (learnN < LEARN_MAX) {
      memcpy(learnSpec[learnN], sSpec, sizeof(sSpec));
      lRms += vibRMS; lRms2 += vibRMS * vibRMS; lCrest += sCrest; lCrest2 += sCrest * sCrest;
      lAmp += amps; lAmp2 += amps * amps; lDom += sDomF; lHarm += sHarm;
      lGas += gasEMA; lGas2 += gasEMA * gasEMA;
      for (int i = 0; i < 3; i++) lBand[i] += sBand[i];
      learnN++;
    }
    diagText = "Learning normal fingerprint...";
    if (now - learnStartMs > LEARN_MS) finishLearning();
    return;
  }


  selectRegime();
  updateLoadCycles(now);
  Baseline& B = base[active];
  if (!B.valid) { sScore = 0; diagText = "Not learned yet: tap LEARN"; return; }

  // 3) compare with this machine's own normal
  if (hasMPU) {
    float sR = max(max(B.rmsS, 0.10f * B.rmsM), 0.02f);
    zRms   = (vibRMS - expRms) / sR;      // compared with what THIS LOAD should give
    sMatch = cosMatch(sSpec, B.spec);
    zSpec  = (B.matchM - sMatch) / max(B.matchS, 0.02f);
    zCrest = (sCrest - B.crestM) / max(B.crestS, 0.15f);
  } else { zRms = zSpec = zCrest = 0; sMatch = 1; }
  zAmp   = hasINA ? (amps - B.ampM) / max(max(B.ampS, 0.05f * B.ampM), 0.01f) : 0;
  float zr = max(0.0f, zRms), zs = max(0.0f, zSpec), zc = max(0.0f, zCrest);
  sScore = sqrt((zr * zr + zs * zs + zc * zc + zAmp * zAmp) / 4.0f);

  // 4) persistence: a knock lasts < 1 s, a fault keeps going
  if (sScore > 3) { anomCount = min(anomCount + 1, 20); spikeRun++; }
  else {
    if (spikeRun > 0 && spikeRun <= 3 && !anomaly) {
      ignoredSpikes++;
      if (now - lastSpikeEv > 10000) { logEvent("Short vibration spike (knock?) ignored"); lastSpikeEv = now; }
    }
    spikeRun = 0;
    anomCount = max(anomCount - 1, 0);
  }
  bool was = anomaly;
  if (anomCount >= 6) anomaly = true;        // ~2 s of continuous deviation
  if (anomCount == 0) anomaly = false;
  if (anomaly) diagText = diagnose();
  else if (sScore >= 2) diagText = "Slight deviation, watching";
  else if (loadExplains) diagText = "Higher vibration explained by load (normal)";
  else diagText = "Normal: matches learned fingerprint";
  if (anomaly && !was) { String e = "ANOMALY M" + String(active + 1) + ": " + diagText; logEvent(e.substring(0, 47).c_str()); }
  if (!anomaly && was) logEvent("Back to normal fingerprint");
}

// ---------- load modes: which learned mode fits the present load? ----------
void selectRegime() {
  Baseline* R = regs[active];
  nRegs = 0; for (int r = 0; r < NREG; r++) if (R[r].valid) nRegs++;
  if (!nRegs) { selReg = -1; base[active].valid = 0; return; }
  int best = -1; float bestD = 1e9;
  for (int r = 0; r < NREG; r++) {
    if (!R[r].valid) continue;
    float d;
    if (hasINA) d = fabs(amps - R[r].ampM) / max(max(R[r].ampS, 0.05f * R[r].ampM), 0.01f);  // nearest load
    else        d = 1.0f - cosMatch(sSpec, R[r].spec);                                        // nearest pattern
    if (d < bestD) { bestD = d; best = r; }
  }
  selReg = best;
  base[active] = R[best];
  // expected vibration for THIS load: interpolate between the two nearest learned loads
  expRms = R[best].rmsM;
  if (hasINA && nRegs >= 2) {
    int lo = -1, hi = -1;
    for (int r = 0; r < NREG; r++) if (R[r].valid) {
      if (R[r].ampM <= amps && (lo < 0 || R[r].ampM > R[lo].ampM)) lo = r;
      if (R[r].ampM >= amps && (hi < 0 || R[r].ampM < R[hi].ampM)) hi = r;
    }
    if (lo >= 0 && hi >= 0 && hi != lo && R[hi].ampM > R[lo].ampM) {
      float f = (amps - R[lo].ampM) / (R[hi].ampM - R[lo].ampM);
      expRms = R[lo].rmsM + f * (R[hi].rmsM - R[lo].rmsM);
    }
  }
  float minR = 1e9; for (int r = 0; r < NREG; r++) if (R[r].valid) minR = min(minR, R[r].rmsM);
  loadExplains = nRegs >= 2 && vibRMS > minR * 1.3f && expRms > minR * 1.2f;
}

// parts = load cycles: each product loads the motor (current up) and then releases it
float cycHi = 0, cycLo = 0;
unsigned long lastLoadMs = 0;
void updateLoadCycles(unsigned long now) {
  if (!hasINA || nRegs < 2) return;
  float mn = 1e9, mx = 0;
  for (int r = 0; r < NREG; r++) if (regs[active][r].valid) { mn = min(mn, regs[active][r].ampM); mx = max(mx, regs[active][r].ampM); }
  if (mx - mn < 0.03) return;
  cycHi = mn + 0.6f * (mx - mn); cycLo = mn + 0.4f * (mx - mn);
  if (!loadHigh && amps > cycHi) { loadHigh = true; lastLoadMs = now; }
  else if (loadHigh && amps < cycLo) { loadHigh = false; partCount++; lastPartMs = now; }
  if (loadHigh) lastLoadMs = now;
}

// ---------- MQ smell sensor: product smell vs burning ----------
// One MQ sensor cannot tell chemicals apart. So we do what a technician does:
// 1) learn the normal smell level WHILE the product is running (chocolate smell is
//    part of "normal"), 2) alarm only on a big rise above that learned band,
// 3) confirm with heat / current: burning insulation comes with rising motor
//    temperature or overload, a stronger product smell does not.

bool gasWarm() { return hasGas && millis() - gasStartMs > GAS_WARM_MS; }

void updateGas(unsigned long now) {
  if (now - lastGasMs < 250) return;
  lastGasMs = now;
  uint32_t a = 0;
  for (int i = 0; i < 8; i++) a += analogRead(PIN_GAS);
  gasRaw = a / 8.0f;
  gasEMA = gasEMA == 0 ? gasRaw : gasEMA * 0.8f + gasRaw * 0.2f;
  if (now - lastGasHist >= 500) {                  // 10 s history for rise speed
    lastGasHist = now;
    gasHist[gasHead] = gasEMA; gasHead = (gasHead + 1) % 20; if (gasCnt < 20) gasCnt++;
    if (gasCnt == 20) gasSlope = gasEMA - gasHist[gasHead];   // change over the last 10 s
  }
  if (!hasGas) { smellText = "Smell sensor not connected"; return; }
  if (!gasWarm()) { gasClean = gasEMA; smellText = "Smell sensor warming up"; return; }
  // clean-air reference drifts slowly while the motor is off
  if (!relayOn && !smellAlert) gasClean = gasClean * 0.995f + gasEMA * 0.005f;

  // reference: learned product-smell level of this load mode, else clean air
  const Baseline& B = base[active];
  bool learned = B.valid && B.gasM > 0;
  float ref = learned ? B.gasM : gasClean;
  float spread = learned ? max(max(B.gasS * 3, 0.06f * ref), 40.0f) : max(0.08f * ref, 50.0f);
  zGas = (gasEMA - ref) / spread;
  float ratio = ref > 1 ? gasEMA / ref : 1;

  bool heatEvidence = hasTemp && (tSlope > 1.0f || tempC > mc[active].tLim - 5);
  bool loadEvidence = hasINA && zAmp > 2;
  bool suspicious = zGas > 2 && ratio > 1.15f;
  bool strong = zGas > 5 && ratio > 1.5f;

  smellCount = suspicious ? min(smellCount + 1, 40) : max(smellCount - 1, 0);      // 4 counts = 1 s
  smokeCount = (suspicious && (heatEvidence || loadEvidence)) || strong ? min(smokeCount + 1, 40) : max(smokeCount - 2, 0);

  bool wasAlert = smellAlert;
  smellAlert = smellCount >= 12;                       // 3 s of unusual smell
  smokeTrip = smokeCount >= (strong ? 20 : 12);        // 3 s with heat/load proof, 5 s if very strong alone

  if (smokeTrip)        smellText = heatEvidence ? "BURNING: smell + motor heating" : loadEvidence ? "BURNING: smell + overload current" : "STRONG SMOKE level";
  else if (smellAlert)  smellText = "Unusual smell, no heat/load proof: watching";
  else if (learned)     smellText = gasSlope > spread ? "Smell rising, within product range" : "Smell normal (product level)";
  else                  smellText = "Smell normal (clean air ref)";
  if (smellAlert && !wasAlert) logEvent("Unusual smell detected, checking heat/current");
}

// ---------- temperature trend + heat-vs-load check ----------
float slopeOf(int from, int count) {        // C per minute, linear regression over history samples
  if (count < 5) return 0;
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (int i = 0; i < count; i++) {
    int idx = (tHead - from - count + i + 2 * TH_N) % TH_N;
    double x = i * 2.0 / 60.0, y = tHist[idx];   // 2 s per sample -> minutes
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  double d = count * sxx - sx * sx;
  return d != 0 ? (count * sxy - sx * sy) / d : 0;
}

void updateThermal(unsigned long now) {
  if (!hasTemp || now - lastTHist < 2000) return;
  lastTHist = now;
  tHist[tHead] = tempC; tHead = (tHead + 1) % TH_N; if (tCount < TH_N) tCount++;
  int half = min(tCount, 30);
  tSlope = slopeOf(0, half);
  tSlopePrev = tCount >= 60 ? slopeOf(30, 30) : tSlope;
  const Machine& m = mc[active];
  ttlMin = (tSlope > 0.05 && tempC < m.tLim) ? (m.tLim - tempC) / tSlope : -1;
  bool loadHigh = hasINA && base[active].valid && zAmp > 2;
  if (tSlope < 0.3) heatText = tSlope < -0.3 ? "Cooling down" : "Temperature stable";
  else if (tSlope < tSlopePrev * 0.7) heatText = "Normal warm-up (rise is slowing)";
  else if (loadHigh) heatText = "Heating from overload";
  else heatText = "Abnormal heating at normal load (friction/cooling)";
}

// sensor plausibility: a DS18B20 cannot jump 8 C in under a second
int glitchStreak = 0;
bool plausibleTemp(float t) {
  if (hasTemp && fabs(t - tempC) > 8.0 && glitchStreak < 2) {
    glitchStreak++; ignoredGlitch++;
    logEvent("Temp sensor glitch ignored");
    return false;
  }
  glitchStreak = 0;                           // a real change repeats, so accept it
  return true;
}

void smartUpdate(unsigned long now) {
  bool fresh = false;
  portENTER_CRITICAL(&winMux);
  if (shared.seq != lastSeq) { memcpy(&cur, &shared, sizeof(cur)); lastSeq = shared.seq; fresh = true; }
  portEXIT_CRITICAL(&winMux);
  if (fresh) analyseWindow(now);
  updateThermal(now);
}

void saveBaselines() {
  prefs.begin("mm", false);
  prefs.putBytes("regs", regs, sizeof(regs));
  prefs.end();
}

// ---------------- PROTECTION / STATE ----------------
void tripNow(Reason r) {
  char m[48];
  if (r == R_TEMP)     snprintf(m, sizeof(m), "AUTO-STOP M%d: overheat %.1fC", active + 1, tempC);
  else if (r == R_VIB) snprintf(m, sizeof(m), "AUTO-STOP M%d: vibration %.2f", active + 1, vibRMS);
  else if (r == R_ANOM) snprintf(m, sizeof(m), "AUTO-STOP M%d: severe anomaly", active + 1);
  else if (r == R_SMOKE) snprintf(m, sizeof(m), "AUTO-STOP M%d: BURNING SMELL", active + 1);
  else if (r == R_PERSON) snprintf(m, sizeof(m), "SAFETY STOP M%d: person in danger zone", active + 1);
  else if (r == R_WARN) snprintf(m, sizeof(m), "AUTO-STOP M%d: warning for %lus", active + 1, WARN_TRIP_MS / 1000);
  else                 snprintf(m, sizeof(m), "AUTO-STOP M%d: overload %.2fA", active + 1, ampsEMA);
  logEvent(m);
  setRelay(false);
  tripped = true;
  tripReason = r;
  tripMs = millis();
  normalSinceMs = 0;
  if (r == R_SMOKE || r == R_PERSON) lockout = true;    // fire / human risk: never restart by itself
}

void operatorStart(const char* who) {
  tripped = false; lockout = false; tripReason = R_NONE;
  setRelay(true);
  lastStartMs = millis();
  char m[48];
  snprintf(m, sizeof(m), "M%d started by %s", active + 1, who);
  logEvent(m);
}

void operatorStop(const char* who) {
  tripped = false; lockout = false; tripReason = R_NONE;
  setRelay(false);
  char m[48];
  snprintf(m, sizeof(m), "M%d stopped by %s", active + 1, who);
  logEvent(m);
}

// returns empty string if start allowed, else the reason
String startBlockedReason() {
  if (personDangerMs && millis() - personDangerMs < 3000)
    return "A person is inside the danger zone. Clear the area first.";
  if (manualMode) return (smokeTrip && smokeCutInManual) ? "Burning smell present. Ventilate and check wiring first." : "";
  if (hasTemp && tempC >= resumeTemp())
    return "Motor is still hot. Wait until it cools below " + String(resumeTemp(), 1) + " C.";
  if (smokeTrip || smellAlert)
    return "Burning/unusual smell still present. Check wiring and ventilate before starting.";
  return "";
}

void protect(unsigned long now) {
  const Machine& m = mc[active];
  bool inGrace = now - lastStartMs < START_GRACE_MS;

  if (manualMode) {
    // monitor only: record what the automatic mode WOULD have done
    const char* would = nullptr;
    if (hasTemp && tempC >= m.tLim) would = "overheat";
    else if (hasMPU && vibHardCount >= 2) would = "vibration";
    else if (hasINA && !inGrace && ampsEMA >= m.aLim) would = "overload";
    else if (anomaly) would = "anomaly";
    else if (smokeTrip || smellAlert) would = "gas / smell";
    if (would && relayOn && now - lastManualEv > 30000) {
      char e[48]; snprintf(e, sizeof(e), "MANUAL M%d: would stop (%s)", active + 1, would); logEvent(e);
      lastManualEv = now;
    }
    if (smokeTrip && smokeCutInManual && relayOn && !tripped) tripNow(R_SMOKE);   // fire risk only
    return;
  }

  if (AUTO_TRIP && relayOn && !tripped) {
    if (hasTemp && tempC >= m.tLim)                       tripNow(R_TEMP);
    else if (hasMPU && vibHardCount >= 2)                 tripNow(R_VIB);    // ANY ONE condition = OFF (~0.6 s)
    else if (hasINA && !inGrace && ampsEMA >= m.aLim)     tripNow(R_CUR);
    else if (anomaly)                                     tripNow(R_ANOM);   // abnormal vibration pattern
    else if (smokeTrip || smellAlert)                     tripNow(R_SMOKE);  // gas/smell alone is enough
    // a warning that does not go away also stops the machine
    else if (WARN_TRIP_MS && state == S_WARNING) {
      if (!warnSinceMs) warnSinceMs = now;
      if (now - warnSinceMs >= WARN_TRIP_MS)              tripNow(R_WARN);
    }
  }
  if (state != S_WARNING || tripped || !relayOn) warnSinceMs = 0;

  // auto-restart when everything is back to normal
  if (tripped && !lockout && autoRestart) {
    bool tOk = !hasTemp || tempC <= m.tLim - TEMP_HYST;
    bool vOk = true;   // motor is off while tripped, so vibration is checked again after restart
    if (tOk && vOk && now - tripMs >= MIN_OFF_MS) {
      if (!normalSinceMs) normalSinceMs = now;
      if (now - normalSinceMs >= NORMAL_HOLD_MS) {
        int count = 0;
        for (int i = 0; i < LOCK_MAX_RESTARTS; i++)
          if (restartTimes[i] && now - restartTimes[i] < LOCK_WINDOW_MS) count++;
        if (count >= LOCK_MAX_RESTARTS) {
          lockout = true;
          logEvent("LOCKOUT: too many trips, press START");
        } else {
          restartTimes[restartIdx] = now;
          restartIdx = (restartIdx + 1) % LOCK_MAX_RESTARTS;
          tripped = false; tripReason = R_NONE;
          setRelay(true);
          lastStartMs = now;
          char msg[48];
          snprintf(msg, sizeof(msg), "AUTO-RESTART M%d: back to normal", active + 1);
          logEvent(msg);
        }
      }
    } else {
      normalSinceMs = 0;
    }
  }
}

MState decideState(unsigned long now) {
  const Machine& m = mc[active];
  if (lockout) return S_LOCKOUT;
  if (tripped) return S_TRIPPED;
  if (!relayOn) return S_STOPPED;
  if (hasINA && ampsEMA < TH_OFF_A && now - lastStartMs > START_GRACE_MS) return S_OFF;
  if ((hasTemp && tempC >= m.tLim - 3) || anomaly || smellAlert || (ttlMin >= 0 && ttlMin < 3) ||
      (hasMPU && vibEMA >= m.vLim * VIB_TRIP_FRAC) || health < 60) return S_WARNING;
  if (hasINA && nRegs >= 2 && lastLoadMs && now - lastLoadMs > IDLE_AFTER_MS) return S_IDLE;   // spinning with no product
  return S_RUNNING;
}

// short beeps while tripped (first 10 s), then silent
bool now_beep() { return millis() - tripMs < 10000 && (millis() / 400) % 2; }

void updateIndicators() {
  bool blink = (millis() / 400) % 2;
  switch (state) {
    case S_RUNNING: setLED(0, 1, 0); digitalWrite(PIN_BUZZ, LOW); break;
    case S_IDLE:    setLED(1, 1, 0); digitalWrite(PIN_BUZZ, LOW); break;
    case S_OFF:
    case S_STOPPED: setLED(0, 0, 1); digitalWrite(PIN_BUZZ, LOW); break;
    case S_WARNING: setLED(blink, blink, 0); digitalWrite(PIN_BUZZ, LOW); break;
    case S_TRIPPED: setLED(blink, 0, 0); digitalWrite(PIN_BUZZ, now_beep()); break;
    default:        setLED(1, 0, 0); digitalWrite(PIN_BUZZ, blink); break;  // lockout
  }
  bool guardFresh = guardSeenMs && millis() - guardSeenMs < 3000;
  if (guardFresh && guardZone == 1 && relayOn && (millis() / 150) % 4 == 0) digitalWrite(PIN_BUZZ, HIGH);  // chirp: person near
  if (!buzzerOn || (manualMode && !tripped)) digitalWrite(PIN_BUZZ, LOW);   // manual: no alarms
}

// ================================================================
//                         TFT + TOUCH UI
// ================================================================
#define RGB565(r, g, b) ((((r) & 0xF8) << 8) | (((g) & 0xFC) << 3) | ((b) >> 3))

// Two themes, switchable from the SET screen: vivid COLOR and high-contrast B&W
struct Theme {
  uint16_t bg, panel, panel2, text, soft, line;
  uint16_t run, idle, warn, off, alarm;
  uint16_t acc[4];                 // one accent per machine
  uint16_t cTemp, cVib, cAmp;      // row accents
  bool mono;
};
const Theme THEMES[2] = {
  { // COLOR
    RGB565(8, 12, 30), RGB565(24, 33, 64), RGB565(40, 52, 96), 0xFFFF, RGB565(160, 175, 205), RGB565(80, 96, 140),
    RGB565(0, 210, 100), RGB565(255, 196, 0), RGB565(255, 128, 0), RGB565(30, 144, 255), RGB565(255, 45, 70),
    { RGB565(0, 200, 255), RGB565(175, 105, 255), RGB565(255, 150, 0), RGB565(255, 80, 170) },
    RGB565(255, 120, 40), RGB565(175, 105, 255), RGB565(0, 200, 255),
    false },
  { // BLACK & WHITE
    0x0000, 0x0000, RGB565(60, 60, 60), 0xFFFF, RGB565(180, 180, 180), 0xFFFF,
    0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
    { 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF },
    0xFFFF, 0xFFFF, 0xFFFF,
    true },
};
#define TH (THEMES[themeIdx])
const uint16_t C_BLACK = 0x0000, C_WHITE = 0xFFFF;

uint16_t stateColor(MState s) {
  switch (s) {
    case S_RUNNING: return TH.run;
    case S_IDLE:    return TH.idle;
    case S_WARNING: return TH.warn;
    case S_OFF: case S_STOPPED: return TH.off;
    default:        return TH.alarm;
  }
}
bool isAlarm(MState s) { return s == S_TRIPPED || s == S_LOCKOUT || s == S_WARNING; }
// fill / text colours for a state band or pill
uint16_t bandFill(MState s) { return TH.mono ? (isAlarm(s) ? C_WHITE : C_BLACK) : stateColor(s); }
uint16_t bandText(MState s) {
  if (TH.mono) return isAlarm(s) ? C_BLACK : C_WHITE;
  return (s == S_IDLE || s == S_RUNNING) ? C_BLACK : C_WHITE;
}

const Btn HOME_BTN[4] = { {4, 38, 154, 98}, {162, 38, 154, 98}, {4, 140, 154, 98}, {162, 140, 154, 98} };
const Btn SET_BTN  = { 252, 3, 64, 28 };
const Btn BACK_BTN = { 0, 0, 78, 34 };
const Btn BOT_BTN[5] = { {2, 204, 60, 34}, {66, 204, 60, 34}, {130, 204, 60, 34}, {194, 204, 60, 34}, {258, 204, 60, 34} };
const Btn OPT_BTN[4] = { {176, 40, 138, 36}, {176, 80, 138, 36}, {176, 120, 138, 36}, {176, 160, 138, 36} };

Screen screen = SCR_HOME;
int viewM = 0;
bool needFull = true;
MState lastDrawnState = (MState)255;
int lastDrawnActive = -1;
bool lastDrawnRelay = false;
String lastInfo;
unsigned long screenChangedMs = 0;

bool hit(const Btn& b, int x, int y) { return x >= b.x && x < b.x + b.w && y >= b.y && y < b.y + b.h; }

void txt(int x, int y, uint8_t size, uint16_t fg, uint16_t bg, const char* s) {
  tft.setTextSize(size); tft.setTextColor(fg, bg); tft.setCursor(x, y); tft.print(s);
}
void txtC(const Btn& b, uint8_t size, uint16_t fg, uint16_t bg, const char* s) {   // centred in a box
  int tw = strlen(s) * 6 * size, th = 8 * size;
  txt(b.x + (b.w - tw) / 2, b.y + (b.h - th) / 2, size, fg, bg, s);
}

// filled button in colour mode, outlined button in B&W mode
void drawButton(const Btn& b, const char* label, uint16_t col) {
  if (TH.mono) {
    tft.fillRoundRect(b.x, b.y, b.w, b.h, 6, C_BLACK);
    tft.drawRoundRect(b.x, b.y, b.w, b.h, 6, C_WHITE);
    tft.drawRoundRect(b.x + 1, b.y + 1, b.w - 2, b.h - 2, 6, C_WHITE);
    txtC(b, 2, C_WHITE, C_BLACK, label);
  } else {
    tft.fillRoundRect(b.x, b.y, b.w, b.h, 6, col);
    txtC(b, 2, C_WHITE, col, label);
  }
}

void drawBar(int x, int y, int w, int h, float val, float lim) {
  float f = lim > 0 ? val / lim : 0;
  if (f < 0) f = 0;
  uint16_t c = TH.mono ? C_WHITE : (f < 0.8 ? TH.run : f < 1.0 ? TH.warn : TH.alarm);
  int fw = (int)((w - 2) * (f > 1 ? 1 : f));
  tft.drawRoundRect(x, y, w, h, 3, TH.line);
  tft.fillRect(x + 1, y + 1, fw, h - 2, c);
  tft.fillRect(x + 1 + fw, y + 1, w - 2 - fw, h - 2, TH.bg);
  // limit marker at 80% (warning point)
  int mx = x + 1 + (int)((w - 2) * 0.8);
  tft.drawFastVLine(mx, y + 1, h - 2, f >= 0.8 ? TH.bg : TH.soft);
}

void drawHeader(const char* title, uint16_t fill, uint16_t ink, bool back) {
  tft.fillRect(0, 0, 320, 34, fill);
  if (back) txt(8, 10, 2, ink, fill, "< BACK");
  txt(back ? 92 : 8, 10, 2, ink, fill, title);
}

// ---------- HOME: 4 machine buttons ----------
void drawHomeCard(int i, bool full) {
  const Btn& b = HOME_BTN[i];
  bool act = i == active;
  uint16_t acc = TH.acc[i];
  char s[24];
  if (full) {
    tft.fillRoundRect(b.x, b.y, b.w, b.h, 8, TH.panel);
    if (TH.mono) tft.drawRoundRect(b.x, b.y, b.w, b.h, 8, act ? C_WHITE : TH.soft);
    if (act && !TH.mono) for (int t = 0; t < 2; t++) tft.drawRoundRect(b.x + t, b.y + t, b.w - 2 * t, b.h - 2 * t, 8, acc);
    // coloured name strip
    tft.fillRoundRect(b.x, b.y, b.w, 24, 8, acc);
    tft.fillRect(b.x, b.y + 16, b.w, 8, acc);
    snprintf(s, sizeof(s), "M%d %s", i + 1, mc[i].name);
    for (char* p = s; *p; p++) *p = toupper(*p);
    s[12] = 0;
    txt(b.x + 8, b.y + 5, 2, C_BLACK, acc, s);
  }
  if (act) {
    uint16_t tc = hasTemp && tempC >= mc[i].tLim ? (TH.mono ? C_WHITE : TH.alarm) : TH.text;
    if (hasTemp) snprintf(s, sizeof(s), "%5.1f/%-3.0fC ", tempC, mc[i].tLim);
    else         snprintf(s, sizeof(s), "  --/%-3.0fC ", mc[i].tLim);
    txt(b.x + 8, b.y + 31, 2, tc, TH.panel, s);
    snprintf(s, sizeof(s), "vib %4.2f/%-4.2f", vibEMA, mc[i].vLim);
    txt(b.x + 8, b.y + 53, 1, TH.soft, TH.panel, s);
    if (full || state != lastDrawnState) {
      Btn pill = { (int16_t)(b.x + 8), (int16_t)(b.y + 68), (int16_t)(b.w - 16), 22 };
      tft.fillRoundRect(pill.x, pill.y, pill.w, pill.h, 11, bandFill(state));
      if (TH.mono && !isAlarm(state)) tft.drawRoundRect(pill.x, pill.y, pill.w, pill.h, 11, C_WHITE);
      snprintf(s, sizeof(s), "LIVE %s", STATE_NAME[state]);
      txtC(pill, 1, bandText(state), bandFill(state), s);
    }
  } else if (full) {
    snprintf(s, sizeof(s), "Temp %.0fC", mc[i].tLim);
    txt(b.x + 8, b.y + 33, 1, TH.soft, TH.panel, "LIMITS");
    txt(b.x + 8, b.y + 45, 2, TH.text, TH.panel, s);
    snprintf(s, sizeof(s), "Vib  %.2f", mc[i].vLim);
    txt(b.x + 8, b.y + 65, 1, TH.soft, TH.panel, s);
    txt(b.x + 8, b.y + 80, 1, acc == C_WHITE ? TH.soft : acc, TH.panel, USE_TOUCH ? "Tap to open >" : "Select on web page");
  }
}

void drawHome(bool full) {
  if (full) {
    tft.fillScreen(TH.bg);
    tft.fillRect(0, 0, 320, 34, TH.panel);
    if (!TH.mono) for (int i = 0; i < 4; i++) tft.fillRect(i * 80, 32, 80, 2, TH.acc[i]);   // colour stripe
    else tft.drawFastHLine(0, 33, 320, C_WHITE);
    txt(8, 10, 2, TH.text, TH.panel, "Machine");
    txt(92, 10, 2, TH.mono ? C_WHITE : TH.acc[0], TH.panel, "Mitra");
    if (manualMode) { tft.fillRoundRect(156, 8, 70, 18, 9, TH.warn); txt(168, 13, 1, C_BLACK, TH.warn, "MANUAL"); }
    else txt(158, 14, 1, TH.soft, TH.panel, "HackZen'26");
    if (USE_TOUCH) drawButton(SET_BTN, "SET", TH.mono ? C_BLACK : TH.panel2);
    else txt(236, 14, 1, TH.soft, TH.panel, "192.168.4.1");
    for (int i = 0; i < 4; i++) drawHomeCard(i, true);
    lastDrawnState = state; lastDrawnActive = active;
    return;
  }
  if (active != lastDrawnActive) {
    for (int i = 0; i < 4; i++) drawHomeCard(i, true);
    lastDrawnActive = active;
  } else {
    drawHomeCard(active, false);
  }
  lastDrawnState = state;
}

// ---------- MACHINE PAGE ----------
String infoLine() {
  char s[64];
  if (viewM != active) return "Not monitored. Tap USE to attach this node.";
  if (learning) { snprintf(s, sizeof(s), "Learning normal fingerprint... %lus / 20s", (millis() - learnStartMs) / 1000); return s; }
  if (anomaly) return ("ANOMALY: " + diagText).substring(0, 52);
  if (ttlMin >= 0 && ttlMin < 3) { snprintf(s, sizeof(s), "Heating up: will reach %.0fC in %.1f min", mc[active].tLim, ttlMin); return s; }
  if (relayOn && !tripped && !lockout && !base[active].valid) return "Not learned yet: run normally, tap LEARN";
  if (lockout) return "LOCKOUT: too many trips. Check machine, tap START.";
  if (tripped) {
    if (!autoRestart) { snprintf(s, sizeof(s), "Auto-stop: %s. Tap START when safe.", REASON_NAME[tripReason]); return s; }
    snprintf(s, sizeof(s), "Auto-stop: %s. Restarts below %.1fC / %.2f",
             REASON_NAME[tripReason], resumeTemp(), mc[active].vLim * VIB_RESUME_FRAC);
    return s;
  }
  if (!relayOn) return "Stopped by operator. Tap START to run.";
  snprintf(s, sizeof(s), "Relay ON. Auto-stop above %.0fC or vib %.2f", mc[active].tLim, mc[active].vLim);
  return s;
}

void drawMachineBottom() {
  drawButton(BOT_BTN[0], "T-", TH.cTemp);
  drawButton(BOT_BTN[1], "T+", TH.cTemp);
  drawButton(BOT_BTN[2], "LEARN", TH.cVib);
  drawButton(BOT_BTN[3], "WHY", TH.mono ? C_BLACK : TH.acc[viewM]);
  if (viewM != active) drawButton(BOT_BTN[4], "USE", TH.off);
  else if (relayOn)    drawButton(BOT_BTN[4], "STOP", TH.alarm);
  else                 drawButton(BOT_BTN[4], "START", RGB565(0, 170, 80));
  lastDrawnRelay = relayOn;
}

void drawStatusBand() {
  bool act = viewM == active;
  MState s = act ? state : S_STOPPED;
  uint16_t f = act ? bandFill(state) : TH.panel2, ink = act ? bandText(state) : TH.text;
  Btn band = { 4, 38, 312, 38 };
  tft.fillRect(0, 36, 320, 42, TH.bg);
  tft.fillRoundRect(band.x, band.y, band.w, band.h, 8, f);
  if (TH.mono && (!act || !isAlarm(s))) tft.drawRoundRect(band.x, band.y, band.w, band.h, 8, C_WHITE);
  txtC(band, 3, ink, f, act ? STATE_NAME[state] : "NOT MONITORED");
  lastDrawnState = state;
}

void drawRowLabel(int y, uint16_t col, const char* label) {
  tft.fillRoundRect(4, y, 6, 20, 2, col);
  txt(16, y + 3, 2, TH.mono ? C_WHITE : col, TH.bg, label);
}

void drawMachine(bool full) {
  const Machine& m = mc[viewM];
  bool act = viewM == active;
  char s[48];
  if (full) {
    tft.fillScreen(TH.bg);
    snprintf(s, sizeof(s), "M%d %s", viewM + 1, m.name);
    uint16_t acc = TH.acc[viewM];
    drawHeader(s, TH.mono ? C_WHITE : acc, C_BLACK, true);
    if (act) {
      tft.fillRoundRect(266, 8, 48, 18, 9, C_BLACK);
      txt(278, 13, 1, TH.mono ? C_WHITE : TH.run, C_BLACK, "LIVE");
    }
    drawRowLabel(94, TH.cTemp, "TEMP");
    drawRowLabel(124, TH.cVib, "VIB");
    drawRowLabel(154, TH.cAmp, "AMPS");
    drawStatusBand();
    drawMachineBottom();
    lastInfo = "";
  }
  if (state != lastDrawnState) drawStatusBand();
  if (relayOn != lastDrawnRelay) drawMachineBottom();

  String info = infoLine();
  if (info != lastInfo) {
    tft.fillRect(0, 80, 320, 10, TH.bg);
    txt(6, 81, 1, act && (tripped || lockout) ? (TH.mono ? C_WHITE : TH.alarm) : TH.soft, TH.bg, info.c_str());
    lastInfo = info;
  }

  uint16_t hot = TH.mono ? C_WHITE : TH.alarm;
  if (act && hasTemp) snprintf(s, sizeof(s), "%5.1f/%-5.1fC", tempC, m.tLim);
  else                snprintf(s, sizeof(s), "  --/%-5.1fC", m.tLim);
  txt(76, 97, 2, act && hasTemp && tempC >= m.tLim ? hot : TH.text, TH.bg, s);
  drawBar(226, 96, 90, 16, act && hasTemp ? tempC : 0, m.tLim);

  if (act && hasMPU) snprintf(s, sizeof(s), "%5.2f/%-5.2f", vibEMA, m.vLim);
  else               snprintf(s, sizeof(s), "  --/%-5.2f", m.vLim);
  txt(76, 127, 2, act && vibEMA >= m.vLim ? hot : TH.text, TH.bg, s);
  drawBar(226, 126, 90, 16, act ? vibEMA : 0, m.vLim);

  if (act && hasINA) snprintf(s, sizeof(s), "%5.2f/%-4.2fA", ampsEMA, m.aLim);
  else               snprintf(s, sizeof(s), "  --/%-4.2fA", m.aLim);
  txt(76, 157, 2, act && ampsEMA >= m.aLim ? hot : TH.text, TH.bg, s);
  drawBar(226, 156, 90, 16, act ? ampsEMA : 0, m.aLim);

  const char* sm = !hasGas ? "--" : !gasWarm() ? "warm" : smokeTrip ? "BURN" : smellAlert ? "ODD" : "OK";
  snprintf(s, sizeof(s), "Smell %-4s Cycles %-5lu", sm, partCount);
  txt(6, 182, 2, (smokeTrip || smellAlert) ? hot : TH.soft, TH.bg, s);
}

// ---------- SMART CHECK screen ----------
void drawSmart(bool full) {
  const Baseline& B = base[active];
  static bool pLearn = false, pValid = false;
  if (!full && (pLearn != learning || pValid != (bool)B.valid)) full = true;   // mode changed: redraw all
  pLearn = learning; pValid = B.valid;
  char s[64];
  if (full) {
    tft.fillScreen(TH.bg);
    snprintf(s, sizeof(s), "M%d SMART CHECK", active + 1);
    drawHeader(s, TH.mono ? C_WHITE : TH.acc[active], C_BLACK, true);
  }
  if (learning) {
    if (full) tft.fillRect(0, 36, 320, 204, TH.bg);
    txt(8, 60, 2, TH.text, TH.bg, "LEARNING NORMAL...");
    txt(8, 90, 1, TH.soft, TH.bg, "Keep the machine running normally.");
    txt(8, 102, 1, TH.soft, TH.bg, "Recording its vibration fingerprint,");
    txt(8, 114, 1, TH.soft, TH.bg, "main frequency and current.");
    float p = min(1.0f, (millis() - learnStartMs) / (float)LEARN_MS);
    drawBar(8, 140, 304, 20, p, 1.0);
    snprintf(s, sizeof(s), "%2lu / 20 s   windows: %d   ", min(20UL, (millis() - learnStartMs) / 1000), learnN);
    txt(8, 170, 2, TH.text, TH.bg, s);
    return;
  }
  if (!B.valid) {
    if (full) {
      txt(8, 50, 2, TH.text, TH.bg, "Not learned yet");
      txt(8, 80, 1, TH.soft, TH.bg, "Every machine vibrates and warms up when it runs.");
      txt(8, 92, 1, TH.soft, TH.bg, "So first we learn THIS machine's healthy");
      txt(8, 104, 1, TH.soft, TH.bg, "fingerprint, then alarm only on deviations.");
      txt(8, 128, 1, TH.text, TH.bg, "1. Start the machine (healthy, normal load)");
      txt(8, 140, 1, TH.text, TH.bg, "2. Go back and tap LEARN (takes 20 s)");
      txt(8, 152, 1, TH.text, TH.bg, "3. Change the load (empty/heavy), LEARN again");
      txt(8, 164, 1, TH.soft, TH.bg, "   Up to 4 load modes per machine.");
    }
    return;
  }
  uint16_t good = TH.mono ? C_WHITE : TH.run, bad = TH.mono ? C_WHITE : TH.alarm, mid = TH.mono ? C_WHITE : TH.warn;
  bool run = motorRunning(millis());
  // big numbers
  txt(8, 40, 1, TH.soft, TH.bg, "FINGERPRINT MATCH");
  txt(170, 40, 1, TH.soft, TH.bg, "ANOMALY SCORE");
  if (run && hasMPU) snprintf(s, sizeof(s), "%3.0f%% ", max(0.0f, sMatch) * 100);
  else snprintf(s, sizeof(s), " -- ");
  txt(8, 52, 3, sMatch > B.matchM - 2 * B.matchS ? good : mid, TH.bg, s);
  snprintf(s, sizeof(s), "%4.1f ", run ? sScore : 0);
  txt(170, 52, 3, sScore > 3 ? bad : sScore > 2 ? mid : good, TH.bg, s);
  txt(262, 62, 1, TH.soft, TH.bg, "alarm>3");
  drawBar(8, 80, 150, 8, run ? max(0.0f, sMatch) : 0, 1.0);
  drawBar(170, 80, 142, 8, run ? sScore : 0, 3.75);    // 80% marker = 3.0
  // now vs normal
  snprintf(s, sizeof(s), "Vibration %5.2f  expected at this load %5.2f ", vibRMS, expRms);
  txt(8, 92, 1, zRms > 3 ? bad : TH.text, TH.bg, s);
  snprintf(s, sizeof(s), "Freq %4.0f/%-4.0fHz  load mode %d of %d          ", sDomF, B.domF, selReg + 1, nRegs);
  txt(8, 103, 1, TH.text, TH.bg, s);
  if (hasINA) snprintf(s, sizeof(s), "Current   %5.2fA  normal %5.2fA       ", amps, B.ampM);
  else snprintf(s, sizeof(s), "Current   (INA219 missing)              ");
  txt(8, 114, 1, fabs(zAmp) > 3 ? bad : TH.text, TH.bg, s);
  if (hasTemp) {
    if (ttlMin >= 0) snprintf(s, sizeof(s), "Temp %+4.1fC/min  limit in %.0f min          ", tSlope, ttlMin);
    else snprintf(s, sizeof(s), "Temp %+4.1fC/min  not heading to limit  ", tSlope);
  } else snprintf(s, sizeof(s), "Temp sensor missing                      ");
  txt(8, 125, 1, ttlMin >= 0 && ttlMin < 3 ? bad : TH.text, TH.bg, s);
  if (hasGas) snprintf(s, sizeof(s), "Smell %4.0f  learned %4.0f  %-26s", gasEMA, B.gasM, smellText.c_str());
  else snprintf(s, sizeof(s), "Smell sensor not connected                   ");
  s[53] = 0;
  txt(8, 136, 1, smokeTrip || smellAlert ? bad : TH.text, TH.bg, s);
  // verdict
  snprintf(s, sizeof(s), "> %-50s", diagText.c_str());
  txt(8, 148, 1, anomaly ? bad : good, TH.bg, s);
  snprintf(s, sizeof(s), "> %-50s", heatText.c_str());
  txt(8, 159, 1, heatText.startsWith("Abnormal") || heatText.startsWith("Heating") ? bad : TH.soft, TH.bg, s);
  snprintf(s, sizeof(s), "Ignored: %lu knocks, %lu while OFF, %lu glitch   ", ignoredSpikes, ignoredOff, ignoredGlitch);
  txt(8, 170, 1, TH.soft, TH.bg, s);
  // live spectrum (bars) vs learned fingerprint (ticks)
  const int x0 = 8, y0 = 184, h = 44, bw = 9;
  for (int b = 0; b < SPEC_BANDS; b++) {
    int x = x0 + b * bw;
    int hn = run ? (int)(min(1.0f, sSpec[b] * 1.6f) * h) : 0;
    int hb = (int)(min(1.0f, B.spec[b] * 1.6f) * h);
    tft.fillRect(x, y0, bw - 2, h, TH.bg);
    tft.fillRect(x, y0 + h - hn, bw - 2, hn, TH.mono ? C_WHITE : TH.acc[active]);
    tft.drawFastHLine(x - 1, y0 + h - hb, bw, TH.mono ? TH.soft : C_WHITE);
  }
  tft.drawFastHLine(x0, y0 + h, SPEC_BANDS * bw, TH.line);
  txt(x0, y0 + h + 3, 1, TH.soft, TH.bg, "0 Hz   bars=now  lines=learned normal   500 Hz");
}

// ---------- SETTINGS ----------
void drawSettings(bool full) {
  if (!full) return;
  tft.fillScreen(TH.bg);
  drawHeader("SETTINGS", TH.mono ? C_WHITE : TH.panel2, TH.mono ? C_BLACK : C_WHITE, true);
  const char* labels[4] = { "Display", "Buzzer", "Auto restart", "Touch" };
  for (int i = 0; i < 4; i++) txt(8, OPT_BTN[i].y + 10, 2, TH.text, TH.bg, labels[i]);
  drawButton(OPT_BTN[0], themeIdx == 0 ? "COLOUR" : "B & W", TH.mono ? C_BLACK : TH.acc[1]);
  drawButton(OPT_BTN[1], buzzerOn ? "ON" : "OFF", buzzerOn ? RGB565(0, 170, 80) : TH.panel2);
  drawButton(OPT_BTN[2], autoRestart ? "ON" : "OFF", autoRestart ? RGB565(0, 170, 80) : TH.panel2);
  drawButton(OPT_BTN[3], "CALIBRATE", TH.mono ? C_BLACK : TH.acc[0]);
  if (!TH.mono) for (int i = 0; i < 4; i++) tft.fillRoundRect(8 + i * 22, 70, 18, 6, 3, TH.acc[i]);  // colour preview
  char s[64];
  txt(8, 204, 1, TH.soft, TH.bg, "Wi-Fi MachineMitra / 12345678  http://192.168.4.1");
  snprintf(s, sizeof(s), "INA %s  MPU %s  DS18 %s  DHT %s  GAS %s",
           hasINA ? "ok" : "--", hasMPU ? "ok" : "--", hasTemp ? "ok" : "--", hasDHT ? "ok" : "--", hasGas ? "ok" : "--");
  txt(8, 218, 1, TH.text, TH.bg, s);
}

// ---------- TOUCH CALIBRATION (4 corners) ----------
const int CAL_X[4] = { 24, 296, 296, 24 }, CAL_Y[4] = { 24, 24, 216, 216 };
int calStep = 0;
int calRawX[4], calRawY[4];

void drawCross(int x, int y, uint16_t c) {
  tft.drawFastHLine(x - 12, y, 25, c); tft.drawFastVLine(x, y - 12, 25, c);
  tft.drawCircle(x, y, 6, c);
}

void drawCal(bool full) {
  if (!full) return;
  tft.fillScreen(C_BLACK);
  txt(60, 90, 2, C_WHITE, C_BLACK, "TOUCH CALIBRATION");
  char s[48];
  snprintf(s, sizeof(s), "Press and release the cross  (%d/4)", calStep + 1);
  txt(56, 120, 1, TH.mono ? C_WHITE : TH.acc[0], C_BLACK, s);
  txt(56, 136, 1, RGB565(160, 160, 160), C_BLACK, "Use a pen tip or fingernail for accuracy");
  drawCross(CAL_X[calStep], CAL_Y[calStep], TH.mono ? C_WHITE : TH.alarm);
}

void startCalibration() { calStep = 0; goScreen(SCR_CAL); logEvent("Touch calibration started"); }

void finishCalibration() {
  // which raw axis follows screen X? the one that changes most between left and right taps
  float dX = fabs((calRawX[1] + calRawX[2]) / 2.0f - (calRawX[0] + calRawX[3]) / 2.0f);
  float dY = fabs((calRawY[1] + calRawY[2]) / 2.0f - (calRawY[0] + calRawY[3]) / 2.0f);
  bool swap = dY > dX;
  float ux[4], uy[4];
  for (int i = 0; i < 4; i++) { ux[i] = swap ? calRawY[i] : calRawX[i]; uy[i] = swap ? calRawX[i] : calRawY[i]; }
  float L = (ux[0] + ux[3]) / 2, R = (ux[1] + ux[2]) / 2, T = (uy[0] + uy[1]) / 2, B = (uy[2] + uy[3]) / 2;
  if (fabs(R - L) < 400 || fabs(B - T) < 400) {      // taps too close together: bad data, try again
    logEvent("Calibration failed, try again");
    calStep = 0; needFull = true; return;
  }
  tcal.swap = swap;
  tcal.ax = (CAL_X[1] - CAL_X[0]) / (R - L); tcal.bx = CAL_X[0] - tcal.ax * L;
  tcal.ay = (CAL_Y[2] - CAL_Y[1]) / (B - T); tcal.by = CAL_Y[1] - tcal.ay * T;
  tcal.valid = 1;
  prefs.begin("mm", false); prefs.putBytes("tcal", &tcal, sizeof(tcal)); prefs.end();
  Serial.printf("[CAL] swap=%d ax=%.4f bx=%.1f ay=%.4f by=%.1f\n", tcal.swap, tcal.ax, tcal.bx, tcal.ay, tcal.by);
  logEvent("Touch calibrated and saved");
  goScreen(SCR_HOME);
}

void tftRefresh(bool full) {
  if (screen == SCR_HOME) drawHome(full);
  else if (screen == SCR_MACHINE) drawMachine(full);
  else if (screen == SCR_SMART) drawSmart(full);
  else if (screen == SCR_CAL) drawCal(full);
  else drawSettings(full);
}

void goScreen(Screen s) {
  screen = s; needFull = true; screenChangedMs = millis();
}

// ---------- TOUCH (filtered) ----------
// A tap counts only if the finger is held steady for several reads with real
// pressure, and it fires on release. This removes the "ghost" touches that
// open a machine by themselves.
bool touchDown = false, touchFault = false;
uint8_t stableCnt = 0, releaseCnt = 0;
int lastRawX = 0, lastRawY = 0, tapRawX = 0, tapRawY = 0;

bool rawTouch(int& rx, int& ry) {
  if (USE_TOUCH_IRQ && digitalRead(TOUCH_IRQ) == HIGH) return false;   // pen not down
  if (!ts.touched()) return false;
  TS_Point p = ts.getPoint();
  static unsigned long lastDbg = 0, satSince = 0;
  if (millis() - lastDbg > 300) { lastDbg = millis(); Serial.printf("[TOUCH raw] x=%d y=%d z=%d\n", p.x, p.y, p.z); }
  // z = 4095 means the touch chip's data line is being overdriven (usually the TFT SDO
  // pin fighting on MISO). A real finger never gives full-scale pressure: reject it.
  if (p.z >= 4000) {
    if (!satSince) satSince = millis();
    if (millis() - satSince > 3000 && !touchFault) {
      touchFault = true;
      logEvent("Touch bus conflict: unplug TFT SDO pin");
    }
    return false;
  }
  satSince = 0;
  if (p.z < TOUCH_MIN_Z || p.x < 150 || p.x > 3950 || p.y < 150 || p.y > 3950) return false;
  rx = p.x; ry = p.y;
  return true;
}

bool pollTap(int& x, int& y) {
  static unsigned long lastPoll = 0;
  if (millis() - lastPoll < 15) return false;
  lastPoll = millis();
  int rx, ry;
  if (rawTouch(rx, ry)) {
    releaseCnt = 0;
    if (stableCnt == 0 || (abs(rx - lastRawX) < 200 && abs(ry - lastRawY) < 200)) {
      if (stableCnt < 250) stableCnt++;
    } else {
      stableCnt = 1;                         // jumped: start again
    }
    lastRawX = rx; lastRawY = ry;
    if (stableCnt >= 4 && !touchDown) { touchDown = true; tapRawX = rx; tapRawY = ry; }
    return false;
  }
  stableCnt = 0;
  if (!touchDown) return false;
  if (++releaseCnt < 3) return false;        // must be released for ~45 ms
  touchDown = false; releaseCnt = 0;
  if (tcal.valid) {
    float u = tcal.swap ? tapRawY : tapRawX, v = tcal.swap ? tapRawX : tapRawY;
    x = (int)(tcal.ax * u + tcal.bx);
    y = (int)(tcal.ay * v + tcal.by);
  } else {
    x = map(tapRawX, TS_MINX, TS_MAXX, 0, 320);
    y = map(tapRawY, TS_MINY, TS_MAXY, 0, 240);
    if (TS_FLIP_X) x = 320 - x;
    if (TS_FLIP_Y) y = 240 - y;
  }
  x = constrain(x, 0, 319); y = constrain(y, 0, 239);
  Serial.printf("[TOUCH] raw %d,%d -> screen %d,%d\n", tapRawX, tapRawY, x, y);
  return true;
}

void saveSettings() {
  prefs.begin("mm", false);
  prefs.putUChar("th", themeIdx);
  prefs.putBool("bz", buzzerOn);
  prefs.putBool("ar", autoRestart);
  prefs.putBool("man", manualMode);
  prefs.putBool("smc", smokeCutInManual);
  prefs.end();
}

void setActive(int i, const char* who) {
  if (i == active) return;
  setRelay(false);
  tripped = false; lockout = false; tripReason = R_NONE;
  active = i;
  learning = false; anomaly = false; anomCount = 0; sScore = 0; tCount = 0;
  memset(restartTimes, 0, sizeof(restartTimes));
  saveMachines();
  char m[48];
  snprintf(m, sizeof(m), "Node moved to M%d %s (%s)", i + 1, mc[i].name, who);
  logEvent(m);
}

void handleTouch() {
  int x, y;
  if (!pollTap(x, y)) return;
  if (millis() - screenChangedMs < 400) return;   // ignore taps carried over from the last screen

  if (screen == SCR_CAL) {
    calRawX[calStep] = tapRawX; calRawY[calStep] = tapRawY;
    Serial.printf("[CAL] point %d raw %d,%d\n", calStep + 1, tapRawX, tapRawY);
    if (++calStep >= 4) finishCalibration();
    else { needFull = true; screenChangedMs = millis(); }
    return;
  }

  if (screen == SCR_HOME) {
    if (hit(SET_BTN, x, y)) { goScreen(SCR_SETTINGS); return; }
    for (int i = 0; i < 4; i++) if (hit(HOME_BTN[i], x, y)) { viewM = i; goScreen(SCR_MACHINE); return; }
    return;
  }
  if (hit(BACK_BTN, x, y)) { goScreen(screen == SCR_SMART ? SCR_MACHINE : SCR_HOME); return; }
  if (screen == SCR_SMART) return;

  if (screen == SCR_SETTINGS) {
    if (hit(OPT_BTN[0], x, y)) { themeIdx = themeIdx ? 0 : 1; logEvent(themeIdx ? "Display: black & white" : "Display: colour"); }
    else if (hit(OPT_BTN[1], x, y)) { buzzerOn = !buzzerOn; logEvent(buzzerOn ? "Buzzer on" : "Buzzer off"); }
    else if (hit(OPT_BTN[2], x, y)) { autoRestart = !autoRestart; logEvent(autoRestart ? "Auto restart on" : "Auto restart off"); }
    else if (hit(OPT_BTN[3], x, y)) { startCalibration(); return; }
    else return;
    saveSettings();
    needFull = true;
    return;
  }

  // machine page
  Machine& m = mc[viewM];
  if (hit(BOT_BTN[0], x, y)) { m.tLim = max(20.0f, m.tLim - 1); saveAtMs = millis() + 3000; }
  else if (hit(BOT_BTN[1], x, y)) { m.tLim = min(120.0f, m.tLim + 1); saveAtMs = millis() + 3000; }
  else if (hit(BOT_BTN[2], x, y)) {
    if (viewM != active) { logEvent("LEARN: attach node first (USE)"); return; }
    if (!motorRunning(millis())) { logEvent("LEARN: start the machine first"); lastInfo = ""; return; }
    startLearning(); viewM = active; goScreen(SCR_SMART); return;
  }
  else if (hit(BOT_BTN[3], x, y)) { if (viewM == active) goScreen(SCR_SMART); return; }
  else if (hit(BOT_BTN[4], x, y)) {
    if (viewM != active) { setActive(viewM, "touch"); needFull = true; }
    else if (relayOn) operatorStop("touch");
    else {
      String why = startBlockedReason();
      if (why.length()) logEvent("Start refused: motor hot");
      else operatorStart("touch");
    }
  }
  else return;
  tftRefresh(needFull);
  needFull = false;
}

// ================================================================
//                         WEB DASHBOARD
// ================================================================
const char PAGE[] PROGMEM = R"HTML(<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#ffffff"><meta name="mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-capable" content="yes">
<title>MachineMitra</title>
<style>
:root{--bg:#f5f5f7;--plate:#ffffff;--ink:#1d1d1f;--soft:#6e6e73;--faint:#86868b;--track:#e5e5ea;--line:#d2d2d7;
--run:#30b158;--idle:#f5a623;--warn:#ff8a00;--off:#0a84ff;--alarm:#ff3b30;--dark:#1d1d1f;--r:20px}
*{box-sizing:border-box;-webkit-font-smoothing:antialiased}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;letter-spacing:-.01em}
.top{position:sticky;top:0;z-index:5;background:rgba(255,255,255,.85);backdrop-filter:saturate(180%) blur(18px);-webkit-backdrop-filter:saturate(180%) blur(18px);border-bottom:1px solid var(--track)}
.top>div{max-width:1100px;margin:0 auto;padding:12px 20px;display:flex;align-items:center;justify-content:space-between;gap:12px}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:38px;height:38px;border-radius:11px;background:var(--ink);color:#fff;display:grid;place-items:center;font-weight:800;font-size:15px;letter-spacing:-.04em}
.nav{display:flex;gap:22px;font-size:14px}.nav a{color:var(--soft);text-decoration:none}.nav a:hover{color:var(--ink)}
section,.sec{scroll-margin-top:80px}
.brand b{display:block;font-size:18px;letter-spacing:-.02em}.brand small{color:var(--soft);font-size:12.5px}
#conn{font-size:13px;color:var(--soft);background:var(--bg);border:1px solid var(--track);padding:6px 12px;border-radius:980px;white-space:nowrap}
main{max-width:1100px;margin:0 auto;padding:20px;display:grid;gap:18px}
.sec{font-size:13px;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:var(--soft);margin:10px 2px -6px}
.card,.panel{background:var(--plate);border-radius:var(--r);padding:22px;box-shadow:0 1px 2px rgba(0,0,0,.04),0 6px 24px rgba(0,0,0,.04)}
.panel h2,.card h2{font-size:19px;margin:0 0 12px;letter-spacing:-.02em}
/* machine selector */
.tabs{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.tab{text-align:left;padding:14px 16px;border:1.5px solid transparent;background:var(--plate);border-radius:16px;cursor:pointer;font:inherit;color:var(--ink);box-shadow:0 1px 2px rgba(0,0,0,.05);transition:border-color .2s,transform .1s}
.tab:active{transform:scale(.98)}
.tab b{display:block;font-size:16px;letter-spacing:-.01em}
.tab small{color:var(--soft);font-size:12.5px}
.tab br{display:none}
.tab .live{display:block;width:max-content;margin-top:8px;font-size:11px;font-weight:700;letter-spacing:.04em;color:#fff;background:var(--ink);padding:3px 9px;border-radius:980px}
.tab.sel{border-color:var(--ink)}
/* hero */
.hero{display:grid;grid-template-columns:230px 1fr;gap:34px;align-items:center;background:radial-gradient(120% 140% at 0% 0%,#2a2a35 0%,#111114 55%,#0a0a0c 100%);color:#f5f5f7;border-radius:28px;padding:36px;box-shadow:0 20px 50px rgba(0,0,0,.18)}
.hero .ring>div{background:#141418}.hero .ring small,.hero #tamil{color:#a1a1a6}.hero #hv:after{color:#a1a1a6}.hero #since{color:#e8e8ed}
.hero .sw{background:rgba(255,255,255,.08)}.hero button{background:rgba(255,255,255,.12);color:#fff}.hero button.stop{background:var(--alarm)}.hero button.start{background:var(--run)}.hero button.use{background:var(--off)}.hero .sub{color:#a1a1a6}
.eyebrow{font-size:12px;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:#a1a1a6;margin-bottom:6px}
.hero .ring{width:220px;box-shadow:0 0 60px rgba(48,177,88,.18)}
.ring{width:200px;padding:0;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;transition:background .6s}
.ring>div{width:82%;aspect-ratio:1;border-radius:50%;background:var(--plate);display:grid;place-content:center;text-align:center}
#hv{font-size:56px;font-weight:700;line-height:1;letter-spacing:-.04em}
#hv:after{content:"%";font-size:22px;color:var(--soft);margin-left:2px}
.ring small{color:var(--soft);font-size:13px;margin-top:4px}
#state{font-size:clamp(34px,5vw,52px);font-weight:700;line-height:1.02;letter-spacing:-.035em}
#tamil{font-size:17px;color:var(--soft);margin-top:6px}
#since{color:var(--ink);font-size:16px;margin:10px 0 18px}
.btns{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
button{font:inherit;font-size:15px;font-weight:600;padding:11px 20px;border:0;background:var(--bg);color:var(--ink);border-radius:980px;cursor:pointer;transition:transform .1s,opacity .2s}
button:hover{opacity:.88}button:active{transform:scale(.97)}
button.stop{background:var(--alarm);color:#fff}
button.start{background:var(--run);color:#fff}
button.use{background:var(--off);color:#fff}
button[type=submit]{background:var(--ink);color:#fff}
button:focus-visible{outline:3px solid var(--off);outline-offset:2px}
/* switch */
.sw{display:inline-flex;align-items:center;gap:12px;margin:0 0 14px;cursor:pointer;background:var(--bg);padding:8px 16px 8px 8px;border-radius:980px}
.sw input{display:none}
.sw span{width:50px;height:30px;border-radius:15px;background:var(--run);position:relative;transition:background .2s;flex:none}
.sw span:after{content:'';position:absolute;top:3px;left:3px;width:24px;height:24px;border-radius:50%;background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.25);transition:left .2s}
.sw input:checked+span{background:var(--warn)}.sw input:checked+span:after{left:23px}
.sw b{font-size:15px}
/* numbers */
.nums,.sgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.n{background:var(--plate);border-radius:16px;padding:16px 18px;box-shadow:0 1px 2px rgba(0,0,0,.04);position:relative}
.sgrid .n{background:var(--bg);box-shadow:none}
.n b{display:block;font-size:26px;font-weight:700;letter-spacing:-.03em;line-height:1.15}
.n span{color:var(--soft);font-size:13px}
.n.over{background:var(--alarm)!important}.n.over b,.n.over span{color:#fff}
.diag{font-size:20px;font-weight:700;letter-spacing:-.02em;margin:16px 0 4px}
.sub{color:var(--soft);font-size:14px;margin:6px 0}
details{margin-top:12px;background:var(--bg);border-radius:14px;padding:12px 16px}summary{cursor:pointer;font-weight:600}
details ol{padding-left:20px}details li{margin:6px 0}
/* limits */
.grid2{display:grid;grid-template-columns:1fr 1.6fr;gap:18px}
.lim{display:grid;grid-template-columns:repeat(4,1fr) auto;gap:10px;align-items:end}
.lim label{display:grid;gap:5px;font-size:13px;color:var(--soft)}
.lim input{font:inherit;padding:10px 12px;border:1px solid var(--track);border-radius:12px;background:var(--bg);color:var(--ink);width:100%}
.lim input:focus{outline:2px solid var(--off);background:#fff}
#bAR,#bBZ,#bTH{background:var(--bg);font-weight:500}
/* shift bar */
.bar{display:flex;height:14px;border-radius:7px;overflow:hidden;margin:12px 0;background:var(--track)}
.bar div{height:100%;transition:width .4s}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:14px;color:var(--soft)}
.legend b{color:var(--ink)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
#util{color:var(--run)}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:18px}
canvas{width:100%;height:140px;display:block}
#cS{height:150px}
#ev{list-style:none;margin:0;padding:0;max-height:260px;overflow:auto}
#ev li{display:flex;gap:14px;padding:10px 0;border-bottom:1px solid var(--track);font-size:15px}
#ev li:last-child{border:0}
#ev time{color:var(--faint);min-width:82px;font-size:13px;padding-top:2px}
footer{color:var(--faint);font-size:12.5px;text-align:center;padding:8px 0 24px}
@media(max-width:900px){.grid2{grid-template-columns:1fr}.nav{display:none}}
@media(max-width:680px){main{padding:14px;gap:14px}.tabs{grid-template-columns:repeat(2,1fr)}
.hero{grid-template-columns:1fr;justify-items:center;text-align:center;padding:26px 20px}.hero .ring{width:190px}
.btns{justify-content:center}.nums,.sgrid{grid-template-columns:repeat(2,1fr)}.charts{grid-template-columns:1fr}
.lim{grid-template-columns:1fr 1fr}.n b{font-size:22px}.brand small{display:none}#conn{max-width:52vw;overflow:hidden;text-overflow:ellipsis;font-size:12px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style></head><body>
<header class="top"><div><div class="brand"><span class="logo">MM</span><div><b>MachineMitra</b><small>Smart Machine Health &amp; Production Tracker</small></div></div><nav class="nav"><a href="#live">Readings</a><a href="#smart">Smart check</a><a href="#control">Control</a><a href="#prod">Production</a></nav><span id="conn">Connecting…</span></div></header>
<main>
<nav class="tabs" id="tabs"></nav>
<section class="hero">
 <div class="ring" id="ring"><div><b id="hv">–</b><small>Machine health</small></div></div>
 <div>
  <div class="eyebrow">Live status</div><div id="state">–</div><div id="tamil"></div><div id="since"></div>
  <label class="sw"><input type="checkbox" id="manual"><span></span><b id="manLbl">AUTO protection</b></label>
  <p id="manNote" class="sub" hidden>Watch-only mode: monitoring and recording only. No alerts, no automatic power cut-off<span id="smokeNote">, except burning smell (fire safety)</span>.</p>
  <div class="btns" id="actBtns"><button id="mbtn">Stop machine</button><button id="learn">Learn normal</button><button id="reset">New shift</button></div>
  <div class="btns" id="useBtns" hidden><button id="use" class="use">Attach node to this machine</button></div>
 </div>
</section>
<h3 class="sec" id="live">Live readings</h3>
<section class="nums">
 <div class="n" id="nT"><b id="temp">–</b><span>Motor temp / limit (°C)</span></div>
 <div class="n" id="nV"><b id="vib">–</b><span>Vibration / limit (m/s²)</span></div>
 <div class="n" id="nA"><b id="amps">–</b><span>Current / limit (A)</span></div>
 <div class="n"><b id="watts">–</b><span>Power (W)</span></div>
 <div class="n"><b id="parts">–</b><span>Parts made</span></div>
 <div class="n"><b id="pph">–</b><span>Parts per hour</span></div>
 <div class="n"><b id="amb">–</b><span>Room temp (°C)</span></div>
 <div class="n"><b id="hum">–</b><span>Humidity (%)</span></div>
</section>
<h3 class="sec" id="smart">Smart check</h3>
<section class="panel">
 <h2>Is this vibration really a fault?</h2>
 <div class="sgrid">
  <div class="n"><b id="sMatch">–</b><span>Fingerprint match</span></div>
  <div class="n" id="nS"><b id="sScore">–</b><span>Anomaly score (alarm &gt; 3)</span></div>
  <div class="n"><b id="sFreq">–</b><span>Main frequency now / normal</span></div>
  <div class="n" id="nTr"><b id="sTrend">–</b><span>Temperature trend</span></div>
  <div class="n"><b id="sVib">–</b><span>Vibration now / expected</span></div>
  <div class="n"><b id="sMode">–</b><span>Load mode (learned)</span></div>
  <div class="n" id="nG"><b id="sGas">–</b><span>Smell / learned level</span></div>
  <div class="n" id="nG2"><b id="sSmell">–</b><span>Smell verdict</span></div>
 </div>
 <p id="sDiag" class="diag">–</p>
 <p id="sHeat" class="sub"></p>
 <canvas id="cS" width="1000" height="150"></canvas>
 <p class="sub">Bars: vibration spectrum now · Line: this machine's learned normal fingerprint</p>
 <p id="sIgn" class="sub"></p>
 <div class="btns"><button id="learn2">Learn this load mode (20 s)</button><button id="forget">Forget learned modes</button><span id="sLearn" class="sub"></span></div>
 <details><summary>How it avoids false alarms</summary><ol class="sub">
  <li><b>Own normal, not a fixed number.</b> Each machine learns its healthy vibration, frequency fingerprint and current.</li>
  <li><b>Pattern, not just size.</b> A fault changes the shape of the spectrum, not only its height.</li>
  <li><b>Must last.</b> A knock lasts under 1 s and is ignored; a fault keeps going.</li>
  <li><b>Context.</b> Shaking while the motor is off, the start-up surge and sensor glitches are ignored.</li>
  <li><b>Load-aware.</b> Up to 4 load modes per machine; vibration is compared with what is normal for the present load.</li>
  <li><b>Smell.</b> The normal product smell is learned; burning needs smell plus rising heat or overload.</li>
 </ol></details>
</section>
<h3 class="sec" id="control">Control</h3>
<div class="grid2">
<section class="panel">
 <h2>Settings</h2>
 <div class="btns"><button id="bAR">Auto restart: –</button><button id="bBZ">Buzzer: –</button><button id="bTH">Display: –</button></div>
 <p class="sub">Auto restart ON: after a safety stop the machine starts again once it is back to normal. OFF: an operator must press Start.</p>
</section>
<section class="panel">
 <h2 id="limTitle">Limits</h2>
 <form class="lim" id="limForm">
  <label>Name<input id="fN" maxlength="12"></label>
  <label>Temp (°C)<input id="fT" type="number" step="0.5" min="20" max="120"></label>
  <label>Vibration<input id="fV" type="number" step="0.05" min="0.1" max="20"></label>
  <label>Current (A)<input id="fA" type="number" step="0.05" min="0.05" max="10"></label>
  <button type="submit">Save</button>
 </form>
 <p class="sub">Over a limit the relay turns OFF. It restarts only after it is back to normal for 5 s; 3 restarts in 3 minutes locks it.</p>
</section>
</div>
<h3 class="sec" id="prod">Production</h3>
<section class="panel">
 <h2>This shift: <span id="util">0%</span> productive</h2>
 <div class="bar"><div id="bRun" style="background:var(--run)"></div><div id="bIdle" style="background:var(--idle)"></div>
 <div id="bOff" style="background:var(--off)"></div><div id="bAlarm" style="background:var(--alarm)"></div></div>
 <div class="legend"><span><i style="background:var(--run)"></i>Running <b id="tRun"></b></span>
 <span><i style="background:var(--idle)"></i>Idle <b id="tIdle"></b></span>
 <span><i style="background:var(--off)"></i>Off <b id="tOff"></b></span>
 <span><i style="background:var(--alarm)"></i>Alarm <b id="tAlarm"></b></span></div>
 <p id="energy" class="sub" style="margin-top:12px"></p>
</section>
<section class="charts">
 <div class="panel"><h2>Motor temperature</h2><canvas id="cT" width="500" height="140"></canvas></div>
 <div class="panel"><h2>Vibration</h2><canvas id="cV" width="500" height="140"></canvas></div>
</section>
<section class="panel"><h2>Event log</h2><ul id="ev"><li>No events yet</li></ul></section>
<footer><div id="sens"></div><div style="margin-top:6px">MachineMitra · Smart Machine Health &amp; Production Tracker · HackZen '26</div></footer>
</main>
<script>
const ST={RUNNING:["இயங்குகிறது","--run"],IDLE:["செயலற்ற நிலை","--idle"],OFF:["மின்னோட்டம் இல்லை","--off"],
WARNING:["கவனம் தேவை","--warn"],TRIPPED:["பாதுகாப்புக்காக நிறுத்தப்பட்டது","--alarm"],
STOPPED:["இயக்குநரால் நிறுத்தப்பட்டது","--off"],LOCKOUT:["பூட்டப்பட்டது — கைமுறையாக தொடங்கவும்","--alarm"]};
const $=id=>document.getElementById(id);
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt=ms=>{let s=Math.floor(ms/1000),h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h}h ${m}m`:`${m}m ${s%60}s`};
let hT=[],hV=[],last="",since=Date.now(),on=true,view=-1,formFor=-1,D=null;
for(let i=0;i<4;i++){const b=document.createElement("button");b.className="tab";b.id="tab"+i;
 b.onclick=()=>{view=i;formFor=-1;if(D)render(D);};$("tabs").append(b);}
function chart(id,data,limit,unit){const c=$(id),x=c.getContext("2d"),W=c.width,H=c.height;x.clearRect(0,0,W,H);
 if(data.length<2)return;const lo=Math.min(...data,limit*0.5),hi=Math.max(...data,limit)*1.08,
 y=v=>H-8-(v-lo)/(hi-lo||1)*(H-16);
 x.strokeStyle=css("--alarm");x.setLineDash([6,4]);x.beginPath();x.moveTo(0,y(limit));x.lineTo(W,y(limit));x.stroke();x.setLineDash([]);
 x.fillStyle=css("--soft");x.font="12px sans-serif";x.fillText("Limit "+limit+unit,4,y(limit)-4);
 x.strokeStyle=css("--ink");x.lineWidth=2;x.beginPath();
 data.forEach((v,i)=>{const px=i/119*W;i?x.lineTo(px,y(v)):x.moveTo(px,y(v))});x.stroke();}
function render(d){D=d;
 if(view<0)view=d.active;
 const m=d.m[view],act=view===d.active;
 d.m.forEach((q,i)=>{const t=$("tab"+i);t.className="tab"+(i===view?" sel":"");
  t.innerHTML="";const b=document.createElement("b");b.textContent=`M${i+1} ${q.n}`;
  const s=document.createElement("small");s.textContent=` ${q.t}°C · vib ${q.v}`;t.append(b,s);
  if(i===d.active){const l=document.createElement("span");l.className="live";l.textContent="LIVE · "+d.state;t.append(document.createElement("br"),l);}});
 if(d.state!==last){last=d.state;since=Date.now();}
 $("actBtns").hidden=!act;$("useBtns").hidden=act;
 if(act){const [ta,col]=ST[d.state]||["","--soft"];
  $("state").textContent=d.state;$("state").style.color=css(col);$("tamil").textContent=ta;
  let s="for "+fmt(Date.now()-since);
  if(d.state==="TRIPPED")s=d.auto?`Auto-stopped (${d.reason}). Restarts by itself below ${d.resumeT} °C`:`Auto-stopped (${d.reason}). Press Start when it is safe.`;
  if(d.state==="LOCKOUT")s="Too many trips. Check the machine, then press Start.";
  $("since").textContent=s;
  $("manual").checked=d.manual;$("manLbl").textContent=d.manual?"MANUAL mode (monitor only)":"AUTO protection";
  $("manNote").hidden=!d.manual;$("smokeNote").hidden=!d.smokeCut;
  const hc=d.health>=80?"--run":d.health>=60?"--idle":"--alarm";
  $("ring").style.background=`conic-gradient(${css(hc)} ${d.health*3.6}deg, ${css("--track")} 0)`;$("hv").textContent=d.health;
 }else{$("state").textContent="NOT MONITORED";$("state").style.color=css("--soft");
  $("tamil").textContent="கண்காணிக்கப்படவில்லை";$("since").textContent=`The node is attached to M${d.active+1} ${d.m[d.active].n}.`;
  $("ring").style.background=css("--track");$("hv").textContent="–";}
 on=d.on;const b=$("mbtn");b.textContent=on?"Stop machine":"Start machine";b.className=on?"stop":"start";
 const pair=(ok,v,l,dp)=>act&&ok?`${v.toFixed(dp)} / ${l}`:`– / ${l}`;
 $("temp").textContent=pair(d.hasTemp,d.temp,m.t,1);$("nT").className="n"+(act&&d.hasTemp&&d.temp>=m.t?" over":"");
 $("vib").textContent=pair(d.hasMPU,d.vib,m.v,2);$("nV").className="n"+(act&&d.vib>=m.v?" over":"");
 $("amps").textContent=pair(d.hasINA,d.amps,m.a,2);$("nA").className="n"+(act&&d.amps>=m.a?" over":"");
 $("watts").textContent=d.watts.toFixed(1);$("parts").textContent=d.parts;$("pph").textContent=d.pph;
 $("amb").textContent=d.hasDHT?d.amb.toFixed(1):"n/a";$("hum").textContent=d.hasDHT?d.hum:"n/a";
 $("limTitle").textContent=`Limits for M${view+1} ${m.n}`;
 if(formFor!==view&&!$("limForm").contains(document.activeElement)){formFor=view;
  $("fN").value=m.n;$("fT").value=m.t;$("fV").value=m.v;$("fA").value=m.a;}
 $("util").textContent=d.util+"%";const tot=d.run+d.idle+d.off+d.alarm||1;
 [["Run","run"],["Idle","idle"],["Off","off"],["Alarm","alarm"]].forEach(([a,k])=>{$("b"+a).style.width=(100*d[k]/tot)+"%";$("t"+a).textContent=fmt(d[k])});
 $("energy").textContent=`Energy used: ${d.wh.toFixed(2)} Wh, of which ${d.idleWh.toFixed(2)} Wh was wasted while idle.`;
 const am=d.m[d.active];
 chart("cT",hT,am.t,"°C");chart("cV",hV,am.v," m/s²");
 const ul=$("ev");ul.innerHTML="";
 if(!d.ev.length){ul.innerHTML="<li>No events yet</li>";}
 d.ev.slice().reverse().forEach(e=>{const li=document.createElement("li"),t=document.createElement("time"),s=document.createElement("span");
  t.textContent=new Date(Date.now()-(d.up-e.t)).toLocaleTimeString();s.textContent=e.m;li.append(t,s);ul.append(li);});
 smart(d);
 $("bAR").textContent="Auto restart: "+(d.auto?"ON":"OFF");$("bBZ").textContent="Buzzer: "+(d.buzz?"ON":"OFF");
 $("bTH").textContent="Display: "+(d.theme?"black & white":"colour");
 $("sens").textContent="Sensors: "+d.sensors;$("conn").textContent="Live • "+new Date().toLocaleTimeString();}
function smart(d){const s=d.smart;
 if(!s){return;}
 $("sMatch").textContent=s.learned&&s.run?Math.max(0,s.match*100).toFixed(0)+"%":"–";
 $("sScore").textContent=s.learned&&s.run?s.score.toFixed(1):"–";$("nS").className="n"+(s.anom?" over":"");
 $("sFreq").textContent=s.learned?`${s.domF.toFixed(0)} / ${s.bDomF.toFixed(0)} Hz`:`${s.domF.toFixed(0)} Hz`;
 $("sTrend").textContent=(s.slope>=0?"+":"")+s.slope.toFixed(1)+" °C/min";
 $("nTr").className="n"+(s.ttl>=0&&s.ttl<3?" over":"");
 $("sDiag").textContent=(s.anom?"⚠ ":"✓ ")+s.diag;$("sDiag").style.color=css(s.anom?"--alarm":"--run");
 $("sHeat").textContent=(s.heat||"")+(s.ttl>=0?` · reaches limit in ~${s.ttl.toFixed(1)} min`:"");
 $("sIgn").textContent=`False alarms prevented: ${s.ign} short knocks, ${s.ignOff} shakes while motor OFF, ${s.glitch} sensor glitches.`;
 $("sLearn").textContent=s.learning>=0?` Learning… ${s.learning}%`:(s.learned?` ${s.modes} load mode(s) learned. Change the load and learn again to add more.`:" Not learned yet.");
 $("sVib").textContent=s.learned&&s.run?`${s.vib.toFixed(2)} / ${s.expRms.toFixed(2)}`:"–";
 $("sMode").textContent=s.learned?`${s.mode} of ${s.modes}${s.loadEx?" (heavy)":""}`:"0";
 $("sGas").textContent=!s.gas?"n/a":!s.gasWarm?"warming":`${s.gasV.toFixed(0)} / ${s.gasRef.toFixed(0)}`;
 $("sSmell").textContent=!s.gas?"not connected":s.smell;$("nG").className=$("nG2").className="n"+(s.smellA||s.smoke?" over":"");
 const c=$("cS"),x=c.getContext("2d"),W=c.width,H=c.height,n=d.spec.length,bw=W/n;x.clearRect(0,0,W,H);
 x.fillStyle=css("--off");d.spec.forEach((v,i)=>{const h=Math.min(1,v*1.6)*(H-18);x.fillRect(i*bw+1,H-14-h,bw-2,h);});
 if(s.learned){x.strokeStyle=css("--alarm");x.lineWidth=2;x.beginPath();
  d.bspec.forEach((v,i)=>{const h=Math.min(1,v*1.6)*(H-18),px=i*bw+bw/2;i?x.lineTo(px,H-14-h):x.moveTo(px,H-14-h);});x.stroke();}
 x.fillStyle=css("--soft");x.font="12px sans-serif";x.fillText("0 Hz",2,H-2);x.fillText("250 Hz",W/2-18,H-2);x.fillText("500 Hz",W-44,H-2);}
async function tick(){try{const d=await (await fetch("/data",{cache:"no-store"})).json();
 hT.push(d.temp);hV.push(d.vib);if(hT.length>120){hT.shift();hV.shift();}render(d);}
 catch(e){$("conn").textContent="Lost connection. Join the MachineMitra Wi-Fi and reload.";}}
async function act(url){const r=await fetch(url);const t=await r.text();if(t!=="ok")alert(t);tick();}
$("mbtn").onclick=()=>{if(on){if(confirm("Stop the machine now?"))act("/machine?on=0");}else act("/machine?on=1");};
$("learn").onclick=$("learn2").onclick=()=>{if(confirm("Is the machine running healthy right now? It will learn this LOAD MODE (vibration, current and product smell) for 20 seconds. Repeat at other loads."))act("/learn");};
$("manual").onchange=e=>{const m=e.target.checked;
 if(m&&!confirm("Switch to MANUAL mode? The machine will only be monitored and recorded. No alerts and no automatic stop."))
 {e.target.checked=false;return;}act("/mode?manual="+(m?1:0));};
$("bAR").onclick=()=>{if(D)act("/mode?ar="+(D.auto?0:1));};
$("bBZ").onclick=()=>{if(D)act("/mode?bz="+(D.buzz?0:1));};
$("bTH").onclick=()=>{if(D)act("/mode?th="+(D.theme?0:1));};
$("forget").onclick=()=>{if(confirm("Forget all learned load modes for the active machine?"))act("/forget");};
$("reset").onclick=()=>{if(confirm("Reset parts, energy and shift times?")){hT=[];hV=[];act("/reset");}};
$("use").onclick=()=>{if(confirm(`Attach the sensors and relay to M${view+1}? The relay switches OFF until you start it.`)){hT=[];hV=[];act("/select?m="+view);}};
$("limForm").onsubmit=e=>{e.preventDefault();const q=new URLSearchParams({m:view,n:$("fN").value,t:$("fT").value,v:$("fV").value,a:$("fA").value});
 formFor=-1;document.activeElement.blur();act("/limits?"+q);};
setInterval(tick,1000);tick();
</script>
</body></html>
)HTML";

void handleRoot() { server.send_P(200, "text/html", PAGE); }

static inline float fz(float x) { return isfinite(x) ? x : 0.0f; }   // NaN/inf would break the JSON

void handleData() {
  char sens[128];
  snprintf(sens, sizeof(sens), "INA219 %s, MPU6050 %s, DS18B20 %s, DHT11 %s, MQ gas %s",
           hasINA ? "ok" : "missing", hasMPU ? "ok" : "missing",
           hasTemp ? "ok" : "missing", hasDHT ? "ok" : "missing", hasGas ? "ok" : "missing");

  char b[1100];
  snprintf(b, sizeof(b),
    "{\"state\":\"%s\",\"reason\":\"%s\",\"health\":%.0f,\"amps\":%.3f,\"volts\":%.2f,\"watts\":%.2f,"
    "\"temp\":%.1f,\"hasTemp\":%s,\"hasMPU\":%s,\"hasINA\":%s,\"hasDHT\":%s,\"amb\":%.1f,\"hum\":%.0f,\"vib\":%.3f,"
    "\"parts\":%lu,\"pph\":%.0f,\"util\":%.0f,\"run\":%lu,\"idle\":%lu,\"off\":%lu,\"alarm\":%lu,"
    "\"wh\":%.4f,\"idleWh\":%.4f,\"on\":%s,\"resumeT\":%.1f,\"auto\":%s,\"manual\":%s,\"smokeCut\":%s,\"up\":%lu,\"active\":%d,\"sensors\":\"%s\",\"guard\":%d,\"guardAge\":%ld,\"buzz\":%s,\"theme\":%d,\"m\":[",
    STATE_NAME[state], REASON_NAME[tripReason], fz(health), fz(ampsEMA), fz(volts), fz(watts),
    fz(tempC), hasTemp ? "true" : "false", hasMPU ? "true" : "false", hasINA ? "true" : "false",
    hasDHT ? "true" : "false", fz(ambC), fz(hum), fz(vibEMA),
    partCount, fz(partsPerHour()), fz(utilizationPct()), msRun, msIdle, msOff, msAlarm,
    fz(energyWh), fz(idleWh), relayOn ? "true" : "false", fz(resumeTemp()), autoRestart ? "true" : "false",
    manualMode ? "true" : "false", smokeCutInManual ? "true" : "false", millis(), active, sens,
    (guardSeenMs && millis() - guardSeenMs < 3000) ? guardZone : 0, guardSeenMs ? (long)(millis() - guardSeenMs) : -1L, buzzerOn ? "true" : "false", (int)themeIdx);

  String j;
  j.reserve(4600);
  j += b;
  for (int i = 0; i < 4; i++) {
    char e[96];
    snprintf(e, sizeof(e), "%s{\"n\":\"%s\",\"t\":%.1f,\"v\":%.2f,\"a\":%.2f}",
             i ? "," : "", mc[i].name, mc[i].tLim, mc[i].vLim, mc[i].aLim);
    j += e;
  }
  {
    const Baseline& B = base[active];
    char sm[1400];   // was 620: long diag/heat/smell texts cut the JSON -> "Not connected"
    String dg = diagText, ht = heatText, st = smellText;
    dg.replace("\"", "'"); ht.replace("\"", "'"); st.replace("\"", "'");
    snprintf(sm, sizeof(sm),
      "],\"smart\":{\"learned\":%s,\"learning\":%d,\"run\":%s,\"match\":%.3f,\"score\":%.2f,\"anom\":%s,"
      "\"domF\":%.1f,\"bDomF\":%.1f,\"bRms\":%.3f,\"bAmp\":%.3f,\"zA\":%.1f,\"slope\":%.2f,\"ttl\":%.1f,"
      "\"ign\":%lu,\"ignOff\":%lu,\"glitch\":%lu,\"diag\":\"%s\",\"heat\":\"%s\","
      "\"modes\":%d,\"mode\":%d,\"expRms\":%.3f,\"vib\":%.3f,\"amps\":%.3f,\"loadEx\":%s,"
      "\"gas\":%s,\"gasWarm\":%s,\"gasV\":%.0f,\"gasRef\":%.0f,\"zGas\":%.1f,\"smellA\":%s,\"smoke\":%s,\"smell\":\"%s\"",
      B.valid ? "true" : "false", learning ? (int)min(100UL, (millis() - learnStartMs) / 200) : -1,
      motorRunning(millis()) ? "true" : "false", fz(sMatch), fz(sScore), anomaly ? "true" : "false",
      fz(sDomF), fz(B.domF), fz(B.rmsM), fz(B.ampM), fz(zAmp), fz(tSlope), fz(ttlMin), ignoredSpikes, ignoredOff, ignoredGlitch,
      dg.c_str(), ht.c_str(),
      nRegs, selReg + 1, fz(expRms), fz(vibRMS), fz(amps), loadExplains ? "true" : "false",
      hasGas ? "true" : "false", gasWarm() ? "true" : "false", fz(gasEMA), fz(B.valid ? B.gasM : gasClean), fz(zGas),
      smellAlert ? "true" : "false", smokeTrip ? "true" : "false", st.c_str());
    j += sm;
    // extra pattern features for the backend's pre-trained AI models
    snprintf(sm, sizeof(sm),
      ",\"crest\":%.3f,\"bCrest\":%.3f,\"band\":[%.4f,%.4f,%.4f],\"bBand\":[%.4f,%.4f,%.4f],\"harm\":%.4f,\"bHarm\":%.4f},\"spec\":[",
      fz(sCrest), fz(B.crestM), fz(sBand[0]), fz(sBand[1]), fz(sBand[2]), fz(B.band[0]), fz(B.band[1]), fz(B.band[2]), fz(sHarm), fz(B.harm));
    j += sm;
    for (int b = 0; b < SPEC_BANDS; b++) { j += (b ? "," : ""); j += String(fz(sSpec[b]), 3); }
    j += "],\"bspec\":[";
    for (int b = 0; b < SPEC_BANDS; b++) { j += (b ? "," : ""); j += String(fz(B.spec[b]), 3); }
  }
  j += "],\"ev\":[";
  for (int i = 0; i < evCount; i++) {
    int idx = (evHead - evCount + i + EV_MAX) % EV_MAX;
    char e[80];
    snprintf(e, sizeof(e), "%s{\"t\":%lu,\"m\":\"%s\"}", i ? "," : "", evs[idx].t, evs[idx].msg);
    j += e;
  }
  j += "]}";
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "application/json", j);
}

void handleReset() {
  partCount = 0; lastPartMs = millis();
  msRun = msIdle = msOff = msAlarm = 0;
  energyWh = idleWh = 0;
  logEvent("New shift started");
  server.send(200, "text/plain", "ok");
}

// /guard?z=0|1|2  sent ~3x per second by the laptop vision system (camera)
void handleGuard() {
  int z = server.arg("z").toInt();
  if (z < 0 || z > 2) z = 0;
  unsigned long now = millis();
  guardZone = z; guardSeenMs = now;
  if (z == 2) {
    personDangerMs = now;
    if (relayOn && !tripped && (!manualMode || personCutInManual)) tripNow(R_PERSON);
  } else if (z == 1 && relayOn && now - lastGuardEv > 20000) {
    char e[48]; snprintf(e, sizeof(e), "WARNING M%d: person near machine", active + 1); logEvent(e);
    lastGuardEv = now;
  }
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "text/plain", relayOn ? "running" : "stopped");
}

void handleMachine() {
  bool on = server.arg("on") == "1";
  if (on) {
    String why = startBlockedReason();
    if (why.length()) { server.send(200, "text/plain", why); return; }
    operatorStart("app");
  } else {
    operatorStop("app");
  }
  server.send(200, "text/plain", "ok");
}

void handleSelect() {
  int i = server.arg("m").toInt();
  if (i < 0 || i > 3) { server.send(200, "text/plain", "Bad machine number"); return; }
  setActive(i, "app");
  needFull = true;
  server.send(200, "text/plain", "ok");
}

void handleLimits() {
  int i = server.arg("m").toInt();
  if (i < 0 || i > 3) { server.send(200, "text/plain", "Bad machine number"); return; }
  Machine& m = mc[i];
  if (server.hasArg("n")) {
    String n = server.arg("n"), clean;
    for (unsigned k = 0; k < n.length() && clean.length() < sizeof(m.name) - 1; k++) {
      char c = n[k];
      if (isalnum((unsigned char)c) || c == ' ' || c == '-' || c == '_') clean += c;
    }
    clean.trim();
    if (clean.length()) strncpy(m.name, clean.c_str(), sizeof(m.name) - 1);
  }
  if (server.hasArg("t")) { float t = server.arg("t").toFloat(); if (t >= 20 && t <= 120) m.tLim = t; }
  if (server.hasArg("v")) { float v = server.arg("v").toFloat(); if (v >= 0.1 && v <= 20) m.vLim = v; }
  if (server.hasArg("a")) { float a = server.arg("a").toFloat(); if (a >= 0.05 && a <= 10) m.aLim = a; }
  saveMachines();
  char e[48];
  snprintf(e, sizeof(e), "M%d limits: %.1fC vib %.2f %.2fA", i + 1, m.tLim, m.vLim, m.aLim);
  logEvent(e);
  needFull = true;
  server.send(200, "text/plain", "ok");
}

void handleLearn() {
  if (!motorRunning(millis())) {
    server.send(200, "text/plain", "Start the machine and let it run normally (healthy, normal load), then press Learn normal.");
    return;
  }
  startLearning();
  server.send(200, "text/plain", "ok");
}

void handleMode() {
  if (server.hasArg("manual")) {
    manualMode = server.arg("manual") == "1";
    logEvent(manualMode ? "MANUAL mode ON: monitor only" : "AUTO protection ON");
  }
  if (server.hasArg("smoke")) smokeCutInManual = server.arg("smoke") == "1";
  if (server.hasArg("ar")) { autoRestart = server.arg("ar") == "1"; logEvent(autoRestart ? "Auto restart on" : "Auto restart off"); }
  if (server.hasArg("bz")) { buzzerOn = server.arg("bz") == "1"; logEvent(buzzerOn ? "Buzzer on" : "Buzzer off"); }
  if (server.hasArg("th")) { themeIdx = server.arg("th") == "1" ? 1 : 0; logEvent(themeIdx ? "Display: black & white" : "Display: colour"); }
  saveSettings();
  needFull = true;
  server.send(200, "text/plain", "ok");
}

void handleCalib() {
  if (!USE_TOUCH) { server.send(200, "text/plain", "Touch is switched off in this firmware (USE_TOUCH = false)."); return; }
  startCalibration(); server.send(200, "text/plain", "ok");
}

void handleForget() {
  memset(regs[active], 0, sizeof(regs[active]));
  base[active].valid = 0; nRegs = 0; selReg = -1; anomaly = false; anomCount = 0;
  saveBaselines();
  char e[48]; snprintf(e, sizeof(e), "M%d: learned modes cleared", active + 1); logEvent(e);
  needFull = true;
  server.send(200, "text/plain", "ok");
}

// ---------------- BOOT SENSOR REPORT ----------------
void sensorReport() {
  Serial.println();
  Serial.println("========== MachineMitra sensor check ==========");
  Serial.println("I2C scan (SDA 21 / SCL 22):");
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      const char* n = a >= 0x40 && a <= 0x4F ? "INA219" :
                      a == 0x68 || a == 0x69 ? "MPU6050" : "unknown";
      Serial.printf("  0x%02X  %s\n", a, n);
      found++;
    }
  }
  if (!found) Serial.println("  nothing found -> check 3.3V/GND and SDA/SCL wires");

  delay(1200);
  float h = dht.readHumidity(), t = dht.readTemperature();
  hasDHT = !isnan(h) && !isnan(t);
  if (hasDHT) { hum = h; ambC = t; }

  uint32_t g = 0; int gmin = 4095, gmax = 0;
  for (int i = 0; i < 16; i++) { int v = analogRead(PIN_GAS); g += v; gmin = min(gmin, v); gmax = max(gmax, v); delay(5); }
  gasEMA = gasRaw = g / 16.0f;
  hasGas = gasRaw > 60 && gasRaw < 4050 && (gmax - gmin) < 400;   // floating pin reads 0 or jumps around

  bool owPresence = oneWire.reset();       // something pulls the bus low = device present
  float t0 = DEVICE_DISCONNECTED_C;
  if (dsCount) {
    ds18.setWaitForConversion(true);
    ds18.requestTemperatures();
    t0 = ds18.getTempCByIndex(0);
    ds18.setWaitForConversion(false);
    ds18.requestTemperatures();
    if (t0 != DEVICE_DISCONNECTED_C && t0 != 85.0) { tempC = t0; hasTemp = true; }
  }

  uint8_t tftMode = tft.readcommand8(ILI9341_RDMODE);
  uint8_t tftDiag = tft.readcommand8(ILI9341_RDSELFDIAG);

  Serial.println("-----------------------------------------------");
  Serial.printf("TFT ILI9341     : mode 0x%02X diag 0x%02X %s\n", tftMode, tftDiag,
                (tftMode == 0x00 || tftMode == 0xFF) ? "(no reply on SDO/MISO - screen may still work)" : "OK");
  Serial.printf("INA219  (0x40)  : %s\n", hasINA ? "OK" : "MISSING");
  Serial.printf("MPU6050 (0x68)  : %s\n", hasMPU ? "OK" : "MISSING (if 0x68 shows in scan, it may be an MPU6500/clone)");
  if (dsCount) Serial.printf("DS18B20 (GPIO4) : OK, %d found, %.2f C\n", dsCount, t0);
  else if (owPresence) Serial.println("DS18B20 (GPIO4) : device answers but ROM read failed -> add/check 4.7k pull-up DATA->3.3V, shorten wires");
  else Serial.println("DS18B20 (GPIO4) : MISSING, no device on bus -> check VDD 3.3V, GND, DATA on GPIO4, 4.7k pull-up");
  Serial.printf("DHT11   (GPIO16): %s", hasDHT ? "OK" : "MISSING / no response\n");
  if (hasDHT) Serial.printf("  %.1f C, %.0f %%\n", t, h);
  Serial.printf("MQ gas  (GPIO35): %s raw %.0f (min %d max %d)%s\n", hasGas ? "OK" : "MISSING",
                gasRaw, gmin, gmax, hasGas ? ", warming up 60 s" : " -> check 5V, GND, AO via 10k/20k divider to GPIO35");
  Serial.printf("Active machine  : M%d %s (T %.1fC, vib %.2f, %.2fA)\n",
                active + 1, mc[active].name, mc[active].tLim, mc[active].vLim, mc[active].aLim);
  Serial.println("===============================================");
}

// ---------------- SETUP ----------------
void setup() {
  Serial.begin(115200);

  setRelay(false);                                          // relay OFF at boot
  pinMode(PIN_BUZZ, OUTPUT);
  pinMode(PIN_LED_R, OUTPUT); pinMode(PIN_LED_G, OUTPUT); pinMode(PIN_LED_B, OUTPUT);
  pinMode(PIN_GAS, INPUT);   // ADC default range is 0 - ~3.1 V

  loadMachines();

  // display + touch on the shared SPI bus
  SPI.begin(TFT_SCK, TFT_MISO, TFT_MOSI);
  tft.begin(20000000);          // 20 MHz is safe on jumper wires
  tft.setRotation(1);           // landscape 320 x 240
  tft.fillScreen(TH.bg);
  txt(60, 96, 3, TH.text, TH.bg, "Machine");
  txt(186, 96, 3, TH.mono ? C_WHITE : TH.acc[0], TH.bg, "Mitra");
  if (!TH.mono) for (int i = 0; i < 4; i++) tft.fillRect(60 + i * 51, 124, 51, 4, TH.acc[i]);
  txt(100, 140, 2, TH.soft, TH.bg, "starting...");
  if (USE_TOUCH) {
    touchSPI.begin(TOUCH_CLK, TOUCH_DO, TOUCH_DIN, TOUCH_CS);
    ts.begin(touchSPI);
    ts.setRotation(1);
    if (USE_TOUCH_IRQ) pinMode(TOUCH_IRQ, INPUT_PULLUP);
  }

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(I2C_HZ);        // keep I2C wires short

  hasINA = ina.begin();
  hasMPU = mpu.begin(0x68);
  if (!hasMPU) { hasMPU = mpu.begin(0x69); if (hasMPU) mpuAddr = 0x69; }
  if (hasMPU) {
    mpu.setSampleRateDivisor(0);
    mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
    mpu.setFilterBandwidth(MPU6050_BAND_260_HZ);
  }

  dsInit();
  dht.begin();

  sensorReport();
  // vibration + current sampling runs on core 0, the UI/web/relay logic on core 1
  xTaskCreatePinnedToCore(sensorTask, "sense", 8192, NULL, 1, NULL, 0);

  WiFi.softAP(AP_SSID, AP_PASS, 1, 0, 8);   // up to 8 devices: laptop, phones, ESP32-CAM
  Serial.print("App: http://"); Serial.println(WiFi.softAPIP());
  server.on("/", handleRoot);
  server.on("/data", handleData);
  server.on("/reset", handleReset);
  server.on("/machine", handleMachine);
  server.on("/select", handleSelect);
  server.on("/limits", handleLimits);
  server.on("/learn", handleLearn);
  server.on("/forget", handleForget);
  server.on("/calib", handleCalib);
  server.on("/mode", handleMode);
  server.on("/guard", handleGuard);
  server.begin();

  // start running unless the motor is already over its temperature limit
  if (startBlockedReason().length() == 0) setRelay(true);
  lastStartMs = lastTick = lastTempReq = millis();
  lastPartMs = millis();
  gasStartMs = millis();
  logEvent("System started");
  needFull = true;
  // calibration is started from SET -> Touch -> CALIBRATE or the website button
}

// ---------------- LOOP ----------------
void loop() {
  server.handleClient();
  unsigned long now = millis();

  smartUpdate(now);

  updateGas(now);

  updateTemp(now);

  if (now - lastDht > 2500) {
    float h = dht.readHumidity(), t = dht.readTemperature();
    if (!isnan(h) && !isnan(t)) { hum = h; ambC = t; hasDHT = true; }
    lastDht = now;
  }

  health = computeHealth();
  protect(now);
  MState ns = decideState(now);
  if (ns != state) {
    char m[48];
    snprintf(m, sizeof(m), "M%d %s -> %s", active + 1, STATE_NAME[state], STATE_NAME[ns]);
    logEvent(m);
    state = ns;
  }

  unsigned long dt = now - lastTick;
  lastTick = now;
  double whStep = watts * dt / 3600000.0;
  energyWh += whStep;
  if (state == S_RUNNING || state == S_WARNING) msRun += dt;
  else if (state == S_IDLE) { msIdle += dt; idleWh += whStep; }
  else if (state == S_OFF || state == S_STOPPED) msOff += dt;
  else msAlarm += dt;

  updateIndicators();
  if (USE_TOUCH) handleTouch();

  if (saveAtMs && now > saveAtMs) { saveMachines(); saveAtMs = 0; logEvent("Limits saved from touch"); }

  if (needFull || now - lastTft > 500) {
    tftRefresh(needFull);
    needFull = false;
    lastTft = now;
  }

  if (now - lastSerial > 1000) {
    lastSerial = now;
    Serial.printf("M%d %s relay=%s I=%.3fA T=%.1f/%.0f (%+.1fC/min) vib=%.3f exp=%.3f mode=%d/%d f=%.0fHz match=%.0f%% score=%.1f%s gas=%.0f z=%.1f %s cycles=%lu i2cErr=%lu%s\n",
                  active + 1, STATE_NAME[state], relayOn ? "ON" : "OFF", ampsEMA, tempC, mc[active].tLim, tSlope,
                  vibRMS, expRms, selReg + 1, nRegs, sDomF, sMatch * 100, sScore, anomaly ? " ANOMALY" : "",
                  gasEMA, zGas, smokeTrip ? "BURNING" : smellAlert ? "SMELL" : "", partCount,
                  (unsigned long)i2cErr, touchFault ? " TOUCH-BUS-CONFLICT" : "");
  }
}
