# MachineMitra – Smart Machine Health & Protection Node

An ESP32 node that sits on a motor and watches it continuously. It learns the motor's normal
vibration "fingerprint", detects faults from vibration, temperature, current and smell, and
**switches the motor off automatically** when any one safety condition occurs. Any phone or
laptop can open the live dashboard over the node's own Wi-Fi – no internet needed.

![ESP32 web dashboard](screenshots/esp32_web/laptop_running.png)

| Prototype | Phone – after a vibration trip |
|---|---|
| ![prototype](screenshots/prototype.jpg) | <img src="screenshots/esp32_web/phone_tripped.png" width="260"> |

## What's in this repo

```
firmware/
  MachineMitra_v2/           main ESP32 firmware (sensing, FFT, learning, protection, web page, TFT)
  MachineMitra_SensorTest/   test sketch: MPU-6050, INA219, DHT11, MQ + I2C scan
  MachineMitra_SensorTest2/  test sketch: adds TFT display and DS18B20
  MachineMitra_Cam/          ESP32-CAM safety-camera sketch (future module)
dashboard/                   optional laptop back-end (Python Flask + SQLite + ML)
screenshots/                 ESP32 web page, laptop dashboard, prototype photo
docs/                        block diagram, PCB schematic / layout / 3D render / BOM
```

## Hardware

| Part | Job | ESP32 pin |
|---|---|---|
| ESP32-WROOM-32 (38-pin) | brain, Wi-Fi access point, web server | – |
| MPU-6050 | vibration at 1 kHz | SDA 21, SCL 22 |
| INA219 + 0.1 Ω shunt | motor current / power | SDA 21, SCL 22 |
| DS18B20 probe | motor body temperature | GPIO 4 (+4.7 kΩ to 3V3) |
| DHT11 | room temperature / humidity | GPIO 16 |
| MQ gas sensor | burning smell | AO → 10 kΩ → GPIO 35, 20 kΩ to GND |
| L298N | motor ON/OFF | IN1 = GPIO 32, IN2 = GND, ENA jumper ON |
| 2.8" ILI9341 TFT | 4 machine boxes (touch not used) | SCK 18, MOSI 23, MISO 19, CS 5, DC 27, RST 33 |
| Buzzer / RGB LED | alarm / status | 25 / 13, 12, 2 |

Motor path: `12 V + → L298N +12V`, `L298N OUT1 → INA219 VIN+`, `VIN− → motor +`,
`motor − → L298N OUT2`. **Adapter −, L298N GND and ESP32 GND must be joined.**
For a relay module instead of the L298N set `#define USE_L298N false`.

## How it works

1. **Sampling** – core 0 reads the MPU-6050 at 1 kHz into 256-sample windows.
2. **Features** – RMS, crest factor, Hann-window FFT → 32-band fingerprint, main frequency, harmonics.
3. **Learn normal** – 20 s per load mode, up to 4 load modes per machine, 4 machine profiles (saved in flash).
4. **Anomaly score** – z-scores vs the learned normal; must persist ~2 s, so knocks, start-up surge
   and shaking while the motor is off are ignored.
5. **Health score** – 100 % minus temperature, vibration and current penalties.
6. **Protection** – motor OFF when **any one** happens: temp ≥ limit, vibration ≥ 80 % of limit
   (~0.6 s), current ≥ limit, persistent anomaly, smell alert, or a WARNING lasting 10 s.
   Auto-restart after ≥ 10 s off + 5 s normal; 3 restarts in 3 min → LOCKOUT.
7. **Production** – parts counted from load cycles, utilisation, energy and idle waste.

## Run the ESP32

1. Arduino IDE, board **ESP32 Dev Module** (ESP32 core 3.x).
2. Libraries: Adafruit ILI9341, Adafruit GFX, Adafruit INA219, Adafruit MPU6050, Adafruit Unified
   Sensor, Adafruit BusIO, OneWire, DallasTemperature, DHT sensor library, XPT2046_Touchscreen.
3. Upload `firmware/MachineMitra_v2` (hold BOOT at "Connecting…").
4. Join Wi-Fi **MachineMitra** (password `12345678`) → open **http://192.168.4.1**.
5. Run the motor healthy → **Learn normal** → set limits → keep **AUTO protection** on.

## Run the laptop dashboard (optional)

```
cd dashboard
pip install -r requirements.txt
python app.py          # real node at 192.168.4.1  → http://localhost:8000
python app.py --sim    # simulated data, clearly marked "test mode"
```
On Windows just double-click `run.bat` (first time on normal internet). Phones can open it
from the QR code on the Home tab after running `allow_phone.bat` once.

![laptop dashboard](screenshots/dashboard/laptop_home.png)

## Pre-trained models (public datasets)

| Model | Data | Test | Result |
|---|---|---|---|
| Bearing fault yes/no – Random Forest | CWRU Bearing Data Center, 1,682 windows converted to the ESP32's 1 kHz features | leave-one-load-out | **99.6 %** mean (98.2–100 %) |
| Bearing fault location | same | same | ≈ 52 % – not used |
| Process failure type – Random Forest | AI4I 2020 (UCI), 10,000 records | stratified 70/30 | 98.8 % accuracy, 69.6 % balanced |

These numbers are on the public datasets, not on our prototype motor. The dashboard screenshots
were taken in simulator mode.

## Limits

Prototype on a 12 V DC motor. Industrial AC motors need an isolated contactor stage and CTs;
1 kHz vibration is enough for imbalance/looseness but not bearing-fault location; the web page
has no login (only the Wi-Fi password).

## Credits

- CWRU Bearing Data Center (Case Western Reserve University).
- AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (CC BY 4.0).
- Safety camera model: Ultralytics YOLOv8n (AGPL-3.0). It is too big for this upload, so create it once
  and put it in `dashboard/models/`:
  `pip install ultralytics` then `yolo export model=yolov8n.pt format=onnx imgsz=320` and rename the
  file to `yolov8n_320.onnx`. Everything else works without it.
