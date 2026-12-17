// What: Switch the external LED and echo each command after the change.
// Why: Bound the visible event between the host's send and reply times.
// Goal: A camera timing reference with the servos disconnected.
const int LED_PIN = 12;  // External LED on Mega D12 through a series resistor.

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  Serial.begin(115200);
}

void loop() {
  int command = Serial.read();
  if (command == '0' || command == '1') {
    digitalWrite(LED_PIN, command == '1' ? HIGH : LOW);
    Serial.write(command);
  }
}
