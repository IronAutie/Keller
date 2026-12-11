// keyboard-test.ino
// XIAO ESP32S3 Plus (Sullivan): the initial keyboard protocol
// test.
//
// Companion to keyboard-bridge.ino, and the step before it: where
// the bridge types whatever arrives on its UART, this sketch has
// no input at all. It presents the board to the host as a USB HID
// keyboard, waits out a fixed delay, and types one known test
// string, once. That isolates the keyboard protocol itself
// (enumeration, the ASCII-to-keycode mapping, the Shift chords)
// from every question about the feed.
//
// The test string is the base64 alphabet in order, plus the
// padding character: every character class the protocol must
// carry. Capitals and '+' need Shift; '/', '=' and the rest are
// plain keys. A pass is the string landing in the host's focused
// window exactly as written below, followed by one newline.
//
// To run it: flash, plug the board into the host, focus a text
// window there, and wait out the delay. Reset the board to run
// it again.
//
// Board selection is the Plus's own entry, XIAO_ESP32S3_PLUS
// (the plain XIAO_ESP32S3 definition uploads but does not run on
// this board, settled 2026-12-09), with Flash Size "16MB" and
// PSRAM "OPI PSRAM". In the Arduino IDE / board settings, USB
// Mode must be "USB-OTG (TinyUSB)" for the native USB port to
// act as a device, as with the bridge.
//
// Andrew's design, bench code prepared 2026-12-10.

#include "USB.h"
#include "USBHIDKeyboard.h"

USBHIDKeyboard Keyboard;

// Time after USB starts before the typing begins: long enough to
// plug in and focus the target window on the host.
static const long ARM_DELAY_MS = 5000;

// Pause between keystrokes. HID reports sent flat out can
// outrun a host that is still settling; 10 ms is leisurely and
// the string is short.
static const long TYPE_DELAY_MS = 10;

// The base64 alphabet in order, plus '=': the whole character
// range the initial protocol has to prove.
static const char TEST_STRING[] =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
  "abcdefghijklmnopqrstuvwxyz"
  "0123456789+/=";

void setup() {
  // Present this board to the host as a USB keyboard.
  Keyboard.begin();
  USB.begin();

  delay(ARM_DELAY_MS);

  // Type the test string once, a character at a time.
  // USBHIDKeyboard.write() maps ASCII to keycodes plus the Shift
  // modifier where the character needs it (US layout), and sends
  // the key-down and key-up reports for each character.
  for (size_t i = 0; TEST_STRING[i] != '\0'; i++) {
    Keyboard.write((uint8_t)TEST_STRING[i]);
    delay(TYPE_DELAY_MS);
  }
  Keyboard.write((uint8_t)'\n');
}

void loop() {
  // The test is one-shot: nothing further is typed. Reset the
  // board to run it again.
}
