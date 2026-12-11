// tile-uplink.ino
// XIAO ESP32C6 (Keller): tile upload in over serial, SPI out.
//
// The C6 half of the Polar Express pair. A sender on the host
// (a terminal emulator, or a script) uploads a tile's base64
// stream over this board's USB serial port, under the protocol
// below. The board buffers the stream, checks it, and on a pass
// forwards it over SPI to the S3 slave (keyboard-spi-echo.ino),
// which types it into its host. This board never decodes
// anything: the buffer holds what it was given.
//
// The upload protocol, line by line, all ASCII:
//
//   C6:      RDY
//   Sender:  TILE <n>
//   C6:      +             the header is accepted; send the payload
//   Sender:  the payload, <n> characters, in lines of at most
//            64 characters (newlines are framing, not counted)
//   C6:      *             the whole packet is in; send the CRC
//   Sender:  CRC <8 hex digits>
//   C6:      OK            the CRC matched; the tile is accepted
//            or ERR        bad header, or the CRC did not match;
//                          the buffer is discarded, send again
//   C6:      SENT          the SPI forwarding has finished
//   C6:      RDY           ready for the next tile
//
// The CRC is CRC32 (the IEEE polynomial, as in Python's
// binascii.crc32) over the payload characters exactly as sent.
// An empty line sent while the board is waiting for a header
// earns a fresh RDY, which is the hand tester's way of asking
// "are you there". Anything else unexpected earns ERR.
//
// Worked example, a seven-character payload by hand:
//
//   RDY
//   TILE 7
//   +
//   SGVsbG8
//   *
//   CRC 8FBC5D8B
//   OK
//   SENT
//   RDY
//
// Forwarding: the slave keeps four 128-byte transactions
// queued and types each one out before requeuing it, so the
// master sends the buffer a transaction at a time with
// SEND_GAP_MS between them, long enough for one transaction's
// typing. The gap is a bench-tuned constant, not a constant of
// nature: if characters go missing at the far end, lengthen it.
// Every transaction is clocked at the full 128 bytes, the last
// one padded with zeros: a short transfer sat uncompleted in
// the slave at the bench on 2026-12-10 until a reset shook it
// loose, so completion here is by fullness, never by a partial
// count. The zeros type as nothing: the slave types only
// payload bytes.
//
// SPI is mode 0 at 1 MHz, on the silkscreen pins: SCK D8, MISO
// D9, MOSI D10, CS D3; grounds joined, and the S3's grounds
// with them. What comes back on MISO is ignored (the slave
// sends zeros; the leg is one way).
//
// Board selection is XIAO_ESP32C6, with USB CDC On Boot
// "Enabled" so the terminal emulator has a port to talk to.
//
// Andrew's design, bench code prepared 2026-12-10.

#include <SPI.h>

// Serial: the USB port a terminal emulator connects to.
static const long SERIAL_BAUD = 115200;

// The buffer: the largest stream, in characters, one upload may
// carry. The BRRL tile's stream is 1,024; this leaves room.
static const size_t BUFFER_MAX = 4096;

// SPI, matching the slave in keyboard-spi-echo.ino.
static const int SPI_SCK_PIN  = D8;
static const int SPI_MISO_PIN = D9;
static const int SPI_MOSI_PIN = D10;
static const int SPI_CS_PIN   = D3;
static const size_t SEND_CHUNK = 128;   // the slave's size
static const long SEND_GAP_MS = 3000;   // see the header note
static const long SPI_HZ = 1000000;

static char buffer[BUFFER_MAX];
static size_t buffered = 0;

// CRC32, IEEE, reflected: the same sum binascii.crc32 keeps.
static uint32_t crcUpdate(uint32_t crc, uint8_t b) {
  crc ^= b;
  for (int i = 0; i < 8; i++) {
    crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
  }
  return crc;
}

// Read one line from serial, without its terminator. CR and LF
// both end a line; empty lines are returned as empty.
static String readLine() {
  String line;
  while (true) {
    int c = Serial.read();
    if (c < 0) {
      delay(1);
      continue;
    }
    if (c == '\n') {
      return line;
    }
    if (c != '\r') {
      line += (char)c;
    }
  }
}

// Forward the buffer over SPI, a slave transaction at a time.
// Every transaction is SEND_CHUNK bytes on the wire; the tail
// of the last one is zeros, per the contract in the header.
static void forwardOverSpi() {
  static uint8_t frame[SEND_CHUNK];
  size_t sent = 0;
  while (sent < buffered) {
    size_t n = buffered - sent;
    if (n > SEND_CHUNK) {
      n = SEND_CHUNK;
    }
    memset(frame, 0, SEND_CHUNK);
    memcpy(frame, buffer + sent, n);
    SPI.beginTransaction(SPISettings(SPI_HZ, MSBFIRST, SPI_MODE0));
    digitalWrite(SPI_CS_PIN, LOW);
    SPI.transferBytes(frame, nullptr, SEND_CHUNK);
    digitalWrite(SPI_CS_PIN, HIGH);
    SPI.endTransaction();
    sent += n;
    if (sent < buffered) {
      delay(SEND_GAP_MS);
    }
  }
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  pinMode(SPI_CS_PIN, OUTPUT);
  digitalWrite(SPI_CS_PIN, HIGH);
  SPI.begin(SPI_SCK_PIN, SPI_MISO_PIN, SPI_MOSI_PIN, SPI_CS_PIN);
  delay(500);
  Serial.println("RDY");
}

void loop() {
  // Header: "TILE <n>", or an empty line asking for a fresh RDY.
  String header = readLine();
  if (header.length() == 0) {
    Serial.println("RDY");
    return;
  }
  long n = -1;
  if (header.startsWith("TILE ")) {
    n = header.substring(5).toInt();
  }
  if (n <= 0 || (size_t)n > BUFFER_MAX) {
    Serial.println("ERR");
    Serial.println("RDY");
    return;
  }
  Serial.println("+");

  // Payload: exactly n characters, newlines not counted.
  buffered = 0;
  uint32_t crc = 0xFFFFFFFFu;
  while (buffered < (size_t)n) {
    int c = Serial.read();
    if (c < 0) {
      delay(1);
      continue;
    }
    if (c == '\r' || c == '\n') {
      continue;
    }
    buffer[buffered++] = (char)c;
    crc = crcUpdate(crc, (uint8_t)c);
  }
  Serial.println("*");
  crc ^= 0xFFFFFFFFu;

  // Trailer: "CRC <8 hex digits>"; empty lines before it are
  // the payload's last line ending, and are skipped.
  String trailer;
  do {
    trailer = readLine();
  } while (trailer.length() == 0);
  uint32_t given = 0;
  bool wellFormed = trailer.startsWith("CRC ");
  if (wellFormed) {
    given = (uint32_t)strtoul(trailer.substring(4).c_str(),
                              nullptr, 16);
  }
  if (!wellFormed || given != crc) {
    buffered = 0;
    Serial.println("ERR");
    Serial.println("RDY");
    return;
  }

  // The checksum is the verdict: it matched, so the tile is
  // accepted, forwarded, and the board is ready for the next.
  Serial.println("OK");
  forwardOverSpi();
  buffered = 0;
  Serial.println("SENT");
  Serial.println("RDY");
}
