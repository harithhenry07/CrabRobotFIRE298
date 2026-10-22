
#include <Servo.h>

Servo kneeServo;

const int servoPin = 9;

void setup() {
  kneeServo.attach(servoPin);

  // Start at 90 degrees
  kneeServo.write(90);
  delay(2000);

  // Move forward slowly to 135 degrees
  for (int angle = 10; angle <= 140; angle++) {
    kneeServo.write(angle);
    delay(10);
  }

  delay(1000);

  // Move backward slowly to 70 degrees
  for (int angle = 140; angle >= 10; angle--) {
    kneeServo.write(angle);
    delay(10);
  }

  delay(1000);

  // Return to starting position at 90 degrees
  for (int angle = 10; angle <= 140; angle++) {
    kneeServo.write(angle);
    delay(10);
  }
}

void loop() {
  // Movement happens only once
}
