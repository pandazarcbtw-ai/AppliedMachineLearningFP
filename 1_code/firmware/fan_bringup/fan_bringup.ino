#include <Arduino.h>
#include "driver/gpio.h"

constexpr int PIN_PWM  = 25;
constexpr int PIN_TACH = 26;
constexpr int PIN_EN   = 27;

constexpr uint32_t PWM_FREQ = 25000;
constexpr uint8_t  PWM_BITS = 10;
constexpr uint32_t PWM_MAX  = (1u << PWM_BITS) - 1;

constexpr bool PWM_OPEN_DRAIN = false;

constexpr int      PULSES_PER_REV  = 2;
constexpr uint32_t TACH_MIN_US     = 5000;
constexpr uint32_t TACH_TIMEOUT_US = 500000;

constexpr uint32_t PRINT_MS = 200;
constexpr uint32_t DWELL_MS = 5000;

const float SWEEP[] = {50, 40, 30, 20, 10, 0, 10, 20, 30, 40, 50,
                       60, 70, 80, 90, 100, 90, 80, 70, 60, 50};
constexpr int SWEEP_N = sizeof(SWEEP) / sizeof(SWEEP[0]);

const float TBL_DUTY[] = {0, 10, 20, 30, 40, 46, 55, 60, 70, 80, 90, 100};
const float TBL_RPM[]  = {3900, 3900, 2860, 1740, 630, 0, 0, 500, 1750, 2800, 3925, 4000};
constexpr int TBL_N = sizeof(TBL_DUTY) / sizeof(TBL_DUTY[0]);

volatile uint32_t lastEdgeUs = 0;
volatile uint32_t periodUs   = 0;

float dutyPct    = 50.0f;
bool  powerOn    = false;
bool  sweeping   = false;
int   sweepIdx   = 0;
uint32_t stepStartMs = 0;
uint32_t lastPrintMs = 0;
String rxLine;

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

int directionFor(float d) {
  if (d < 46.0f) return 1;
  if (d > 55.0f) return -1;
  return 0;
}

float expectedRpm(float d) {
  for (int i = 0; i < TBL_N - 1; i++) {
    if (d >= TBL_DUTY[i] && d <= TBL_DUTY[i + 1]) {
      float f = (d - TBL_DUTY[i]) / (TBL_DUTY[i + 1] - TBL_DUTY[i]);
      return TBL_RPM[i] + f * (TBL_RPM[i + 1] - TBL_RPM[i]);
    }
  }
  return 0.0f;
}

void setDuty(float pct) {
  dutyPct = constrain(pct, 0.0f, 100.0f);
  ledcWrite(PIN_PWM, (uint32_t)lroundf(dutyPct / 100.0f * PWM_MAX));
}

void setPower(bool on) {
  if (on && !powerOn) {
    setDuty(50.0f);
    delay(100);
  }
  digitalWrite(PIN_EN, on ? HIGH : LOW);
  powerOn = on;
}

void handleCommand(String cmd) {
  cmd.trim();
  cmd.toLowerCase();
  if (cmd.isEmpty()) return;

  if (cmd == "on") {
    sweeping = false; setPower(true);
  } else if (cmd == "off") {
    sweeping = false; setDuty(50.0f); setPower(false);
  } else if (cmd == "stop") {
    sweeping = false; setDuty(50.0f);
  } else if (cmd == "sweep") {
    setPower(true);
    sweeping = true; sweepIdx = 0; stepStartMs = millis();
    setDuty(SWEEP[0]);
  } else {
    float v = cmd.toFloat();
    if (v == 0.0f && cmd[0] != '0') {
      Serial.println("# unknown command");
      return;
    }
    sweeping = false;
    setPower(true);
    setDuty(v);
  }
  Serial.printf("# duty=%.1f power=%d sweep=%d\n", dutyPct, powerOn, sweeping);
}

void setup() {

  pinMode(PIN_EN, OUTPUT);
  digitalWrite(PIN_EN, LOW);

  Serial.begin(115200);
  delay(200);

  ledcAttach(PIN_PWM, PWM_FREQ, PWM_BITS);
  if (PWM_OPEN_DRAIN) {
    gpio_set_direction((gpio_num_t)PIN_PWM, GPIO_MODE_OUTPUT_OD);
  }
  setDuty(50.0f);

  pinMode(PIN_TACH, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_TACH), onTach, FALLING);

  Serial.println("# fan bring-up ready. commands: on | off | 0..100 | sweep | stop");
  Serial.println("t_ms,duty_pct,rpm_meas_signed,rpm_expected_signed");
}

void loop() {

  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') { handleCommand(rxLine); rxLine = ""; }
    else rxLine += c;
  }

  uint32_t now = millis();

  if (sweeping && now - stepStartMs >= DWELL_MS) {
    sweepIdx++;
    if (sweepIdx >= SWEEP_N) {
      sweeping = false;
      setDuty(50.0f);
      Serial.println("# sweep done");
    } else {
      setDuty(SWEEP[sweepIdx]);
      stepStartMs = now;
    }
  }

  if (now - lastPrintMs >= PRINT_MS) {
    lastPrintMs = now;
    int dir = directionFor(dutyPct);

    float meas = readRpmUnsigned() * (dir == 0 ? 1 : dir);
    float expd = expectedRpm(dutyPct) * dir;
    Serial.printf("%lu,%.1f,%.0f,%.0f\n", (unsigned long)now, dutyPct, meas, expd);
  }
}
