/*
  MachineMitra SafeZone camera  -  ESP32-CAM (AI-Thinker)
  ---------------------------------------------------------
  Joins the "MachineMitra" Wi-Fi made by the main ESP32 and serves pictures.
  The laptop backend fetches http://192.168.4.200/capture ~4 times per second,
  runs the person-detection AI and tells the main ESP32 to stop the machine.

  Arduino IDE:  Board  = "AI Thinker ESP32-CAM"
                PSRAM  = Enabled (default for this board)
  Upload with an ESP32-CAM-MB USB board (press IO0/BOOT while uploading), or an
  FTDI adapter: 5V->5V, GND->GND, TX->U0R, RX->U0T, and IO0 to GND while uploading.

  Endpoints:  /capture  -> one JPEG     /status -> JSON     /flash?on=1|0 -> white LED
*/
#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>

const char* WIFI_SSID = "MachineMitra";
const char* WIFI_PASS = "12345678";
IPAddress CAM_IP(192, 168, 4, 200), GATEWAY(192, 168, 4, 1), SUBNET(255, 255, 255, 0);

// AI-Thinker ESP32-CAM pins
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22
#define FLASH_LED 4
#define RED_LED 33          // small red LED on the back, LOW = on

WebServer server(80);
unsigned long frames = 0, lastReq = 0;

bool startCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_VGA;          // 640x480: enough for the AI, fast over Wi-Fi
  c.jpeg_quality = 12;                   // 10-15 good; lower = better quality, bigger file
  c.fb_count = psramFound() ? 2 : 1;
  c.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;      // always the newest picture, never an old one
  if (!psramFound()) c.frame_size = FRAMESIZE_QVGA;
  esp_err_t e = esp_camera_init(&c);
  if (e != ESP_OK) { Serial.printf("Camera init failed 0x%x\n", e); return false; }
  sensor_t* s = esp_camera_sensor_get();
  s->set_vflip(s, 0);                    // set to 1 if the picture is upside down
  s->set_hmirror(s, 0);
  return true;
}

void handleCapture() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { server.send(503, "text/plain", "camera busy"); return; }
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Cache-Control", "no-store");
  server.send_P(200, "image/jpeg", (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  frames++; lastReq = millis();
}

void handleStatus() {
  char b[160];
  snprintf(b, sizeof(b), "{\"ok\":true,\"frames\":%lu,\"rssi\":%d,\"psram\":%s,\"up\":%lu}",
           frames, WiFi.RSSI(), psramFound() ? "true" : "false", millis());
  server.send(200, "application/json", b);
}

void handleFlash() {
  digitalWrite(FLASH_LED, server.arg("on") == "1" ? HIGH : LOW);
  server.send(200, "text/plain", "ok");
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                  // no power-save: lower delay
  WiFi.config(CAM_IP, GATEWAY, SUBNET);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Joining MachineMitra Wi-Fi");
  for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) { delay(250); Serial.print("."); digitalWrite(RED_LED, i % 2); }
  Serial.println(WiFi.status() == WL_CONNECTED ? "\nConnected: http://" + WiFi.localIP().toString() + "/capture" : "\nNot connected yet (is the main ESP32 on?)");
}

void setup() {
  Serial.begin(115200);
  pinMode(FLASH_LED, OUTPUT); digitalWrite(FLASH_LED, LOW);
  pinMode(RED_LED, OUTPUT);
  if (!startCamera()) { delay(3000); ESP.restart(); }
  connectWifi();
  server.on("/capture", handleCapture);
  server.on("/status", handleStatus);
  server.on("/flash", handleFlash);
  server.begin();
}

void loop() {
  server.handleClient();
  static unsigned long lastCheck = 0;
  if (millis() - lastCheck > 5000) {     // reconnect if the main ESP32 restarted
    lastCheck = millis();
    if (WiFi.status() != WL_CONNECTED) { WiFi.disconnect(); connectWifi(); }
  }
  digitalWrite(RED_LED, (WiFi.status() == WL_CONNECTED && millis() - lastReq < 2000) ? LOW : HIGH);  // red LED = laptop is watching
}
