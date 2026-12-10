#include <Arduino.h>
#include <Wire.h>
#include "driver/gpio.h"

constexpr int PIN_PWM  = 25;
constexpr int PIN_TACH = 26;
constexpr uint32_t PWM_FREQ = 25000;
constexpr uint8_t  PWM_BITS = 10;
constexpr uint32_t PWM_MAX  = (1u << PWM_BITS) - 1;
constexpr bool PWM_OPEN_DRAIN = false;

constexpr int      PULSES_PER_REV  = 2;
constexpr uint32_t TACH_MIN_US     = 5000;
constexpr uint32_t TACH_TIMEOUT_US = 500000;

constexpr uint32_t STATUS_MS = 100;
constexpr uint32_t DWELL_MS  = 60000;

const float SWEEP[] = {50, 40, 30, 20, 50, 60, 70, 80, 50};
constexpr int SWEEP_N = sizeof(SWEEP) / sizeof(SWEEP[0]);

const float TBL_DUTY[] = {0, 10, 20, 30, 40, 46, 55, 60, 70, 80, 90, 100};
const float TBL_RPM[]  = {3900, 3900, 2860, 1740, 630, 0, 0, 500, 1750, 2800, 3925, 4000};
constexpr int TBL_N = sizeof(TBL_DUTY) / sizeof(TBL_DUTY[0]);

constexpr int PIN_SDA = 21, PIN_SCL = 22;
uint8_t fxAddr = 0x1F;

constexpr uint8_t REG_F_STATUS    = 0x00;
constexpr uint8_t REG_OUT_X_MSB   = 0x01;
constexpr uint8_t REG_F_SETUP     = 0x09;
constexpr uint8_t REG_WHO_AM_I    = 0x0D;
constexpr uint8_t REG_XYZ_CFG     = 0x0E;
constexpr uint8_t REG_CTRL_REG1   = 0x2A;
constexpr uint8_t REG_CTRL_REG2   = 0x2B;
constexpr uint8_t REG_M_CTRL_REG1 = 0x5B;

constexpr int FIFO_MAX = 32;
constexpr int CHUNK_SAMPLES = 20;

volatile uint32_t lastEdgeUs = 0, periodUs = 0;
float dutyPct = 50.0f;
bool sweeping = false;
int sweepIdx = 0;
uint32_t stepStartMs = 0, lastStatusMs = 0;
uint32_t sampleIdx = 0;
bool fxOk = false;
String rxLine;

bool fxWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(fxAddr);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

bool fxRead(uint8_t reg, uint8_t *buf, size_t n) {
  Wire.beginTransmission(fxAddr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)fxAddr, (int)n) != (int)n) return false;
  for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

bool fxBegin() {
  for (uint8_t a : {0x1F, 0x1E, 0x1D, 0x1C}) {
    fxAddr = a;
    uint8_t who = 0;
    if (fxRead(REG_WHO_AM_I, &who, 1)) {
      Serial.printf("# FXOS8700 at 0x%02X, WHO_AM_I=0x%02X%s\n", a, who,
                    who == 0xC7 ? " (OK)" : " (unexpected)");
      fxWrite(REG_CTRL_REG1, 0x00);
      fxWrite(REG_CTRL_REG2, 0x02);
      fxWrite(REG_M_CTRL_REG1, 0x00);
      fxWrite(REG_XYZ_CFG, 0x01);
      fxWrite(REG_F_SETUP, 0x40);
      fxWrite(REG_CTRL_REG1, 0x05);
      return true;
    }
  }
  Serial.println("# FXOS8700 not found on 0x1C-0x1F - check wiring");
  return false;
}

void fxDrain() {
  uint8_t st;
  if (!fxRead(REG_F_STATUS, &st, 1)) return;
  if (st & 0x80) Serial.println("# WARN accel FIFO overflow - samples lost");
  int count = st & 0x3F;

  uint8_t buf[CHUNK_SAMPLES * 6];
  while (count > 0) {
    int n = min(count, CHUNK_SAMPLES);
    if (!fxRead(REG_OUT_X_MSB, buf, n * 6)) return;
    for (int i = 0; i < n * 6; i += 6) {

      int16_t x = (int16_t)((buf[i]     << 8) | buf[i + 1]) >> 2;
      int16_t y = (int16_t)((buf[i + 2] << 8) | buf[i + 3]) >> 2;
      int16_t z = (int16_t)((buf[i + 4] << 8) | buf[i + 5]) >> 2;
      Serial.printf("A,%lu,%d,%d,%d\n", (unsigned long)sampleIdx++, x, y, z);
    }
    count -= n;
  }
}

void IRAM_ATTR onTach() {
  uint32_t now = micros();
  uint32_t dt = now - lastEdgeUs;
  if (dt < TACH_MIN_US) return;
  periodUs = dt;
  lastEdgeUs = now;
}

float readRpmUnsigned() {
  noInterrupts();
  uint32_t p = periodUs, last = lastEdgeUs;
  interrupts();
  if (p == 0 || (micros() - last) > TACH_TIMEOUT_US) return 0.0f;
  return 60.0e6f / (float(p) * PULSES_PER_REV);
}

int directionFor(float d) { return d < 46.0f ? 1 : (d > 55.0f ? -1 : 0); }

float expectedRpm(float d) {
  for (int i = 0; i < TBL_N - 1; i++)
    if (d >= TBL_DUTY[i] && d <= TBL_DUTY[i + 1]) {
      float f = (d - TBL_DUTY[i]) / (TBL_DUTY[i + 1] - TBL_DUTY[i]);
      return TBL_RPM[i] + f * (TBL_RPM[i + 1] - TBL_RPM[i]);
    }
  return 0.0f;
}

void setDuty(float pct) {
  dutyPct = constrain(pct, 0.0f, 100.0f);
  ledcWrite(PIN_PWM, (uint32_t)lroundf(dutyPct / 100.0f * PWM_MAX));
}

void handleCommand(String cmd) {
  cmd.trim();
  cmd.toLowerCase();
  if (cmd.isEmpty()) return;
  if (cmd == "stop") {
    sweeping = false; setDuty(50.0f);
  } else if (cmd == "sweep") {
    sweeping = true; sweepIdx = 0; stepStartMs = millis(); setDuty(SWEEP[0]);
  } else {
    float v = cmd.toFloat();
    if (v == 0.0f && cmd[0] != '0') { Serial.println("# unknown command"); return; }
    sweeping = false; setDuty(v);
  }
  Serial.printf("# CMD %s -> duty=%.1f\n", cmd.c_str(), dutyPct);
}

void setup() {
  Serial.setTxBufferSize(8192);
  Serial.begin(921600);
  delay(200);

  ledcAttach(PIN_PWM, PWM_FREQ, PWM_BITS);
  if (PWM_OPEN_DRAIN) gpio_set_direction((gpio_num_t)PIN_PWM, GPIO_MODE_OUTPUT_OD);
  setDuty(50.0f);

  pinMode(PIN_TACH, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_TACH), onTach, FALLING);

  Wire.begin(PIN_SDA, PIN_SCL, 100000);
  delay(100);
  for (int attempt = 0; attempt < 5 && !fxOk; attempt++) {
    fxOk = fxBegin();
    if (!fxOk) delay(200);
  }

  Serial.println("# ready. commands: 0..100 | stop | sweep");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') { handleCommand(rxLine); rxLine = ""; }
    else rxLine += c;
  }

  if (fxOk) fxDrain();

  uint32_t now = millis();

  if (sweeping && now - stepStartMs >= DWELL_MS) {
    if (++sweepIdx >= SWEEP_N) {
      sweeping = false; setDuty(50.0f); Serial.println("# sweep done");
    } else {
      setDuty(SWEEP[sweepIdx]); stepStartMs = now;
      Serial.printf("# sweep step duty=%.1f\n", dutyPct);
    }
  }

  if (now - lastStatusMs >= STATUS_MS) {
    lastStatusMs = now;
    int dir = directionFor(dutyPct);
    float meas = readRpmUnsigned() * (dir == 0 ? 1 : dir);
    float expd = expectedRpm(dutyPct) * dir;
    Serial.printf("S,%lu,%lu,%.1f,%.0f,%.0f\n", (unsigned long)now,
                  (unsigned long)sampleIdx, dutyPct, meas, expd);
  }
}
