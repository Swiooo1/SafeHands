// Obstacle servo firmware v2.1 (2026-11-15; command parsing fixed 11-16): no dependency on the Servo library (the Debian arduino package ships without it), servo pulses are generated directly with timers.
// Arduino Nano V3 (ATmega328P, 16 MHz) + 3 x MG90S. Servo 0 = deep hanging rod (D9/OC1A), 1 = door rod (D10/OC1B), 2 = flap (D11).
// Pulses: D9/D10 by Timer1 hardware PWM (50 Hz, 0.5 us resolution); D11 is raised in the Timer1 overflow interrupt and lowered by a one-shot Timer2 compare (16 us resolution ~ 1.5 deg).
// Angle -> pulse width as in the Arduino Servo library: 0 deg = 544 us, 180 deg = 2400 us.
// Serial 115200, text line protocol (every line ends with \n), identical to v1:
//   C k park swing     calibration: parked angle `park` and fully-swung angle `swing` of servo k (deg, 0-180)
//   A k deg            drive servo k directly to deg (to find the calibration angles)
//   P k T D            fire one curve: half sine parked -> swung -> parked within a total of T ms; with D>0 it stays D ms at the top (dwell), D=0 is the trigger case
//   S / H              everything returns to the parked angle immediately and curves are cancelled
//   ?                  print one status line
// The firmware prints one line every 50 ms: T <ms> <k0_deg> <k1_deg> <k2_deg> <k0_phase> <k1_phase> <k2_phase>
#include <avr/io.h>
#include <avr/interrupt.h>

volatile uint16_t pulse_us[3] = {1472, 1472, 1472};   // 90 deg

static void pwm_init() {
  DDRB |= _BV(PB1) | _BV(PB2) | _BV(PB3);               // D9, D10, D11 outputs
  // Timer1: Fast PWM mode 14 (TOP=ICR1), prescaler 8 -> 0.5 us/tick; TOP 40000 -> 20 ms
  TCCR1A = _BV(COM1A1) | _BV(COM1B1) | _BV(WGM11);
  TCCR1B = _BV(WGM13) | _BV(WGM12) | _BV(CS11);
  ICR1 = 40000; OCR1A = pulse_us[0] * 2; OCR1B = pulse_us[1] * 2;
  TIMSK1 = _BV(TOIE1);                                   // overflow interrupt every 20 ms: start of the D11 pulse
  TCCR2A = _BV(WGM21); TCCR2B = 0; TIMSK2 = 0;           // Timer2 CTC, stopped for now
}
ISR(TIMER1_OVF_vect) {                                    // start of the 20 ms period
  PORTB |= _BV(PB3);                                     // D11 high
  TCNT2 = 0; OCR2A = (uint8_t)(pulse_us[2] / 16); TIFR2 = _BV(OCF2A); TIMSK2 = _BV(OCIE2A);
  TCCR2B = _BV(CS22) | _BV(CS21);                        // prescaler 256 -> 16 us/tick
}
ISR(TIMER2_COMPA_vect) { PORTB &= ~_BV(PB3); TCCR2B = 0; TIMSK2 = 0; }   // D11 low
static void setPulse(uint8_t k, uint16_t us) {
  if (us < 500) us = 500; if (us > 2500) us = 2500;
  if (k == 0) OCR1A = us * 2; else if (k == 1) OCR1B = us * 2;
  pulse_us[k] = us;
}

float parkDeg[3] = {90, 90, 90}, swingDeg[3] = {0, 0, 0};
unsigned long t0[3] = {0, 0, 0}; unsigned long Tms[3] = {0, 0, 0}, Dms[3] = {0, 0, 0}; bool active[3] = {false, false, false};
float phase[3] = {0, 0, 0}; float curDeg[3] = {90, 90, 90};
char buf[48]; uint8_t bl = 0; unsigned long lastRep = 0;

void writeDeg(int k, float deg) {
  deg = constrain(deg, 0, 180); curDeg[k] = deg;
  setPulse(k, (uint16_t)(544.0 + deg * (2400.0 - 544.0) / 180.0 + 0.5));
}
void park(int k) { active[k] = false; phase[k] = 0; writeDeg(k, parkDeg[k]); }

// 2026-11-16: no sscanf("%f") -- the AVR libc of the Debian arduino package does not link floating-point scanf by default, so A/C commands with an angle were dropped entirely. Tokenise + atoi/atof instead.
static int ntok(char *s, char **tok, int maxn) { int n = 0; char *p = strtok(s, " \t"); while (p && n < maxn) { tok[n++] = p; p = strtok(NULL, " \t"); } return n; }
void handle(char *s) {
  char c = s[0]; char *tok[4]; int n = ntok(s + 1, tok, 4); int k = n > 0 ? atoi(tok[0]) : -1; bool kok = (k >= 0 && k < 3);
  if (c == 'C') { if (n >= 3 && kok) { parkDeg[k] = atof(tok[1]); swingDeg[k] = atof(tok[2]); park(k); Serial.print(F("OK C ")); Serial.println(k); } }
  else if (c == 'A') { if (n >= 2 && kok) { active[k] = false; writeDeg(k, atof(tok[1])); Serial.print(F("OK A ")); Serial.println(k); } }
  else if (c == 'P') { if (n >= 3 && kok) { long T = atol(tok[1]), D = atol(tok[2]); if (T > 0) { t0[k] = millis(); Tms[k] = T; Dms[k] = D < 0 ? 0 : D; active[k] = true; Serial.print(F("OK P ")); Serial.print(k); Serial.print(' '); Serial.println(t0[k]); } } }
  else if (c == 'S' || c == 'H') { for (int i = 0; i < 3; i++) park(i); Serial.println(F("OK S")); }
  else if (c == '?') { Serial.print(F("STATUS park/swing:")); for (int i = 0; i < 3; i++) { Serial.print(' '); Serial.print(parkDeg[i]); Serial.print('/'); Serial.print(swingDeg[i]); } Serial.println(); }
}

void setup() {
  Serial.begin(115200);
  pwm_init();
  for (int i = 0; i < 3; i++) park(i);
  Serial.println(F("READY obstacle_servo v2.1 (C/A/P/S/?)"));
}

void loop() {
  while (Serial.available()) { char ch = Serial.read(); if (ch == '\n' || ch == '\r') { if (bl) { buf[bl] = 0; handle(buf); bl = 0; } } else if (bl < sizeof(buf) - 1) buf[bl++] = ch; }
  unsigned long now = millis();
  for (int k = 0; k < 3; k++) {
    if (!active[k]) continue;
    unsigned long el = now - t0[k]; unsigned long half = Tms[k] / 2; float ph;
    if (el < half) ph = sin(PI * el / (float)Tms[k]);
    else if (el < half + Dms[k]) ph = 1.0;
    else if (el < Tms[k] + Dms[k]) ph = sin(PI * (el - Dms[k]) / (float)Tms[k]);
    else { park(k); continue; }
    phase[k] = ph; writeDeg(k, parkDeg[k] + (swingDeg[k] - parkDeg[k]) * ph);
  }
  if (now - lastRep >= 50) {
    lastRep = now; Serial.print('T'); Serial.print(' '); Serial.print(now);
    for (int k = 0; k < 3; k++) { Serial.print(' '); Serial.print(curDeg[k], 1); }
    for (int k = 0; k < 3; k++) { Serial.print(' '); Serial.print(phase[k], 3); }
    Serial.println();
  }
}
