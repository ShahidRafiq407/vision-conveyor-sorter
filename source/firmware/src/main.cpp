/*
 =============================================================================
  ESP32 DEVKIT + PCA9685 (4 OPPOSING SERVOS) + L298N CONVEYOR BELT CONTROLLER
  WITH FULL CAMERA + ESP32 PORT SAFETY INTERLOCK & WATCHDOG
 =============================================================================
  SAFETY INTERLOCK RULE:
    - At power-on / boot, Conveyor Belt stays 100% STOPPED and all 4 servos
      stay at safe REST positions (Ch0/1 = 0 deg, Ch2/3 = 90 deg).
    - Conveyor Belt ONLY turns ON when Python confirms BOTH cameras are full
      ON and ESP32 USB serial port is live, sending "SYSTEM:ARM".
    - Python sends a silent heartbeat ("HB") every 1.0 second while both
      cameras are live. If Python closes ("SYSTEM:STOP"), crashes, or a USB
      cable unplugs (>4.0s no heartbeat), ESP32 IMMEDIATELY STOPS the belt
      and resets all 4 servos to REST!

  OPPOSING 4-SERVO & BELT TIMINGS (Adjustable right below):
    * Ch 0 (Square)    : Rest= 0 | Detect= 0->90 | After  8s: Belt STOP + Push 90->0  | +2s Belt RESUME
    * Ch 1 (Cylinder)  : Rest= 0 | Detect= 0->90 | After 18s: Belt STOP + Push 90->0  | +2s Belt RESUME
    * Ch 2 (Rectangle) : Rest=90 | Detect=90->0  | After  8s: Belt STOP + Push  0->90 | +2s Belt RESUME
    * Ch 3 (Triangle)  : Rest=90 | Detect=90->0  | After 18s: Belt STOP + Push  0->90 | +2s Belt RESUME
    * DEFECT           : No servo moves, belt keeps running -> object falls into Reject Box!

  WIRING (ESP32 DevKit):
    1) PCA9685: VCC->3.3V, GND->GND, SDA->GPIO 21, SCL->GPIO 22
       Green Terminal (V+/GND) -> External 5V (3A-5A) Supply
       Servos -> Ch 0 (Square), Ch 1 (Cylinder), Ch 2 (Rectangle), Ch 3 (Triangle)
    2) L298N (ENA Jumper Cap ON):
       IN1->GPIO 26, IN2->GPIO 25, 12V->Motor Supply(+), GND->Motor GND + ESP32 GND
       OUT1/OUT2 -> Conveyor DC Motor (swap OUT1/OUT2 if belt runs backwards)
 =============================================================================
*/

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

// ===========================================================================
//  >>> USER ADJUSTABLE DELAYS (YAHAN SE APNI MARZI SE TIME CHANGE KAREIN) <<<
// ===========================================================================
// Channel index:  [0] Square   [1] Cylinder   [2] Rectangle   [3] Triangle
static constexpr unsigned long BELT_STOP_DELAY_MS[4]  = { 8000, 18000, 8000, 18000 };
static constexpr unsigned long SERVO_PUSH_DELAY_MS[4] = { 8000, 18000, 8000, 18000 };

// Servo push ke baad kitne ms ruk kar conveyor belt dobara chal jaye (2000 = 2 sec)
static constexpr unsigned long BELT_RESUME_DELAY_MS   = 2000;

// Safety watchdog: agar Python/camera 4 second tak heartbeat na bheje to belt khud band!
static constexpr unsigned long WATCHDOG_TIMEOUT_MS    = 4000;

// ===========================================================================
//  PIN & HARDWARE DEFINITIONS
// ===========================================================================
static constexpr int I2C_SDA_PIN      = 21;
static constexpr int I2C_SCL_PIN      = 22;
static constexpr uint8_t PCA9685_ADDR = 0x40;

// L298N Motor Driver (ENA jumper cap ON)
static constexpr int L298_IN1_PIN     = 26;
static constexpr int L298_IN2_PIN     = 25;

// PCA9685 Servo PWM parameters (50 Hz standard)
static constexpr int SERVO_MIN_US     = 500;
static constexpr int SERVO_MAX_US     = 2500;
static constexpr int SERVO_FREQ_HZ    = 50;

// Opposing servo angle pairs:
// Ch 0 & 1 (Side A): Rest =  0 deg -> Detect = 90 deg -> Push back =  0 deg
// Ch 2 & 3 (Side B): Rest = 90 deg -> Detect =  0 deg -> Push back = 90 deg
static constexpr int SERVO_REST_ANGLE[4]   = {  0,  0, 90, 90 };
static constexpr int SERVO_ACTIVE_ANGLE[4] = { 90, 90,  0,  0 };
static const char*   SERVO_NAMES[4]        = { "SQUARE(Ch0)", "CYLINDER(Ch1)", "RECTANGLE(Ch2)", "TRIANGLE(Ch3)" };

// ===========================================================================
//  STATE MACHINE VARIABLES
// ===========================================================================
Adafruit_PWMServoDriver pca(PCA9685_ADDR);
bool pcaReady         = false;
bool systemArmed      = false;   // FALSE until Python confirms BOTH cameras full ON + ESP32 live!
bool beltRunning      = false;
bool manualBeltPause  = false;
unsigned long lastHeartbeatMs = 0;

bool cycleActive           = false;
uint8_t activeCh           = 0;
unsigned long cycleStartMs = 0;
bool beltStoppedDone       = false;
bool servoPushedDone       = false;
unsigned long pushDoneMs   = 0;

String serialLine = "";

// ===========================================================================
//  L298N CONVEYOR BELT CONTROL
// ===========================================================================
void setBelt(bool run) {
    beltRunning = run;
    if (run) {
        digitalWrite(L298_IN1_PIN, HIGH);
        digitalWrite(L298_IN2_PIN, LOW);
    } else {
        digitalWrite(L298_IN1_PIN, LOW);
        digitalWrite(L298_IN2_PIN, LOW);
    }
}

// ===========================================================================
//  PCA9685 4-SERVO CONTROL
// ===========================================================================
void writeServo(uint8_t ch, int angle) {
    if (!pcaReady || ch >= 4) return;
    angle = constrain(angle, 0, 180);
    int pulseUs = map(angle, 0, 180, SERVO_MIN_US, SERVO_MAX_US);
    pca.writeMicroseconds(ch, pulseUs);
}

void resetAllServosToRest() {
    for (uint8_t ch = 0; ch < 4; ch++) {
        writeServo(ch, SERVO_REST_ANGLE[ch]);
    }
}

bool initPCA9685() {
    Wire.beginTransmission(PCA9685_ADDR);
    if (Wire.endTransmission() != 0) {
        pcaReady = false;
        Serial.println("ERR:PCA9685_NOT_FOUND");
        return false;
    }
    pca.begin();
    pca.setOscillatorFrequency(27000000);
    pca.setPWMFreq(SERVO_FREQ_HZ);
    delay(25);
    pcaReady = true;
    resetAllServosToRest();
    Serial.println("OK:PCA9685_4CH_READY");
    return true;
}

void disarmAndStopAll(const char* reason) {
    systemArmed     = false;
    cycleActive     = false;
    manualBeltPause = false;
    setBelt(false);
    resetAllServosToRest();
    Serial.printf("EVENT:SYSTEM_STOPPED=%s|BELT=OFF\n", reason);
}

// ===========================================================================
//  SORTING CYCLE CONTROLLER
// ===========================================================================
void startSortCycle(uint8_t ch) {
    if (!systemArmed) {
        Serial.println("ERR:SYSTEM_NOT_ARMED");
        return;
    }
    if (ch >= 4) {
        Serial.println("ERR:INVALID_CHANNEL");
        return;
    }
    if (!pcaReady && !initPCA9685()) {
        Serial.println("ERR:PCA9685_NOT_READY");
        return;
    }
    if (cycleActive) {
        Serial.printf("BUSY:SORT_ACTIVE=%s\n", SERVO_NAMES[activeCh]);
        return;
    }

    if (!beltRunning && !manualBeltPause) {
        setBelt(true);
    }

    // Step 1 (Immediate): Move selected servo to ACTIVE angle (Ch0/1 -> 90, Ch2/3 -> 0)
    activeCh        = ch;
    cycleActive     = true;
    cycleStartMs    = millis();
    beltStoppedDone = false;
    servoPushedDone = false;
    pushDoneMs      = 0;

    writeServo(ch, SERVO_ACTIVE_ANGLE[ch]);
    Serial.printf(
        "ACK:SORT_START=%s|ACT_ANG=%d|BELT_MS=%lu|SERVO_MS=%lu\n",
        SERVO_NAMES[ch],
        SERVO_ACTIVE_ANGLE[ch],
        BELT_STOP_DELAY_MS[ch],
        SERVO_PUSH_DELAY_MS[ch]
    );
}

void updateSortCycle() {
    if (!systemArmed || !cycleActive) return;

    unsigned long now = millis();
    unsigned long elapsed = now - cycleStartMs;

    // Step 2: Stop L298N conveyor belt at BELT_STOP_DELAY_MS[activeCh]
    if (!beltStoppedDone && elapsed >= BELT_STOP_DELAY_MS[activeCh]) {
        beltStoppedDone = true;
        setBelt(false);
        Serial.printf("EVENT:BELT_STOPPED=%s@%lums\n", SERVO_NAMES[activeCh], elapsed);
    }

    // Step 3: Sweep servo back to REST angle (Ch0/1: 90->0, Ch2/3: 0->90) to drop object in box
    if (!servoPushedDone && elapsed >= SERVO_PUSH_DELAY_MS[activeCh]) {
        servoPushedDone = true;
        pushDoneMs = now;
        writeServo(activeCh, SERVO_REST_ANGLE[activeCh]);
        Serial.printf(
            "EVENT:SERVO_PUSHED=%s->%ddeg@%lums\n",
            SERVO_NAMES[activeCh],
            SERVO_REST_ANGLE[activeCh],
            elapsed
        );
    }

    // Step 4: After BELT_RESUME_DELAY_MS (2s), automatically restart belt for next object!
    if (beltStoppedDone && servoPushedDone && (now - pushDoneMs >= BELT_RESUME_DELAY_MS)) {
        cycleActive = false;
        if (!manualBeltPause) {
            setBelt(true);
        }
        Serial.printf("EVENT:CYCLE_DONE=%s|BELT_RESUMED\n", SERVO_NAMES[activeCh]);
    }
}

void updateWatchdog() {
    if (!systemArmed) return;
    if (millis() - lastHeartbeatMs > WATCHDOG_TIMEOUT_MS) {
        disarmAndStopAll("WATCHDOG_TIMEOUT");
    }
}

void quickTestChannel(uint8_t ch) {
    if (ch >= 4) return;
    if (!pcaReady && !initPCA9685()) return;
    Serial.printf("TEST:START=%s (%d -> %d -> %d)\n",
                  SERVO_NAMES[ch], SERVO_REST_ANGLE[ch], SERVO_ACTIVE_ANGLE[ch], SERVO_REST_ANGLE[ch]);
    writeServo(ch, SERVO_ACTIVE_ANGLE[ch]);
    delay(700);
    writeServo(ch, SERVO_REST_ANGLE[ch]);
    Serial.printf("TEST:DONE=%s\n", SERVO_NAMES[ch]);
}

// ===========================================================================
//  SERIAL COMMAND PARSER
// ===========================================================================
void handleCommand(String cmd) {
    cmd.trim();
    if (cmd.length() == 0) return;

    String upper = cmd;
    upper.toUpperCase();

    if (upper == "HB") {
        if (systemArmed) {
            lastHeartbeatMs = millis();
        }
        return;
    }

    if (upper == "PING") {
        Serial.println(pcaReady ? "PONG:ESP32_PCA9685_L298N" : "PONG:ESP32_NO_PCA");
        return;
    }

    if (upper == "SYSTEM:ARM") {
        if (!pcaReady) initPCA9685();
        systemArmed     = true;
        manualBeltPause = false;
        cycleActive     = false;
        lastHeartbeatMs = millis();
        resetAllServosToRest();
        setBelt(true);
        Serial.println("ACK:SYSTEM_ARMED|BELT=ON");
        return;
    }

    if (upper == "SYSTEM:STOP" || upper == "RESET") {
        disarmAndStopAll("PYTHON_STOP");
        return;
    }

    if (upper.startsWith("SORT:")) {
        int ch = upper.substring(5).toInt();
        startSortCycle(static_cast<uint8_t>(ch));
        return;
    }

    if (upper == "DEFECT") {
        if (!systemArmed) {
            Serial.println("ERR:SYSTEM_NOT_ARMED");
            return;
        }
        Serial.println("ACK:DEFECT_PASS_TO_REJECT");
        return;
    }

    if (upper == "BELT:ON") {
        if (!systemArmed) {
            Serial.println("ERR:SYSTEM_NOT_ARMED");
            return;
        }
        manualBeltPause = false;
        setBelt(true);
        Serial.println("ACK:BELT=ON");
        return;
    }

    if (upper == "BELT:OFF") {
        manualBeltPause = true;
        setBelt(false);
        Serial.println("ACK:BELT=OFF");
        return;
    }

    if (upper.startsWith("TEST:")) {
        int ch = upper.substring(5).toInt();
        quickTestChannel(static_cast<uint8_t>(ch));
        return;
    }

    Serial.printf("ERR:UNKNOWN_CMD=%s\n", cmd.c_str());
}

void pollSerial() {
    while (Serial.available() > 0) {
        char c = static_cast<char>(Serial.read());
        if (c == '\n' || c == '\r') {
            if (serialLine.length() > 0) {
                handleCommand(serialLine);
                serialLine = "";
            }
        } else {
            serialLine += c;
        }
    }
}

// ===========================================================================
//  ARDUINO SETUP & MAIN LOOP
// ===========================================================================
void setup() {
    // SAFETY INTERLOCK: Keep conveyor belt strictly OFF until BOTH cameras & ESP32 port are live!
    pinMode(L298_IN1_PIN, OUTPUT);
    pinMode(L298_IN2_PIN, OUTPUT);
    setBelt(false);

    Serial.begin(115200);
    delay(300);

    // Initialize PCA9685 Servo Driver (Ch 0,1 = 0 deg | Ch 2,3 = 90 deg)
    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
    initPCA9685();

    Serial.printf("READY:SAFE_LOCKED|BELT=OFF|CH0(Sq)=%lums|CH1(Cy)=%lums|CH2(Re)=%lums|CH3(Tr)=%lums\n",
                  BELT_STOP_DELAY_MS[0], BELT_STOP_DELAY_MS[1],
                  BELT_STOP_DELAY_MS[2], BELT_STOP_DELAY_MS[3]);
}

void loop() {
    pollSerial();
    updateWatchdog();
    updateSortCycle();
}
