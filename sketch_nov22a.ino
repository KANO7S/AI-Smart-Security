const int ledPins[4] = {9, 10, 11, 12};

void setup() {
  Serial.begin(9600);
  for (int i = 0; i < 4; i++) {
    pinMode(ledPins[i], OUTPUT);
    digitalWrite(ledPins[i], LOW);
  }
}

void loop() {
  if (Serial.available() > 0) {
    char command = Serial.read();

    // Expecting a character '0' through '4' representing raised fingers
    if (command >= '0' && command <= '4') {
      int activeLeds = command - '0'; // Convert ASCII char to integer

      for (int i = 0; i < 4; i++) {
        if (i < activeLeds) {
          digitalWrite(ledPins[i], HIGH);
        } else {
          digitalWrite(ledPins[i], LOW);
        }
      }
    }
  }
}