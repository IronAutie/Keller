// keyboard-spi-echo.ino
// XIAO ESP32S3 Plus (Sullivan): SPI in, USB keyboard out.
//
// The S3 side of the Polar Express pair. This board is an SPI
// slave; the C6 is the master. Whatever bytes arrive over SPI
// are typed into the host as a USB HID keyboard, a byte at a
// time, in arrival order. The loop polls for a completed SPI
// transaction; when none has completed it waits 10 ms and polls
// again, so an idle link costs the board nothing and a busy one
// is drained as fast as the keyboard can type.
//
// The leg is one way by design: the slave's MISO line sends
// zeros back, and nothing the host does reaches the master.
//
// Wiring (the board's silkscreen SPI pins): SCK on D8, MISO on
// D9, MOSI on D10, CS on D3; grounds joined. The master clocks
// in SPI mode 0. The pair's contract, settled at the bench on
// 2026-12-10 after a short transfer sat uncompleted in this
// board until a reset shook it loose: the master always clocks
// a full TRANS_BYTES transaction, padding the tail of the last
// one with zeros, so every transaction here completes by
// fullness, never by a partial count. TRANS_COUNT transactions
// are kept queued as the buffer between the link and the
// typing.
//
// Bytes are typed as ASCII, the mapping USBHIDKeyboard.write()
// provides (US layout), exactly as in keyboard-bridge.ino: the
// base64 stream the pair exists to carry is all ASCII. Two
// typing disciplines guard the keyboard. Only payload bytes
// are typed: the base64 alphabet and its '=' padding, the
// closed set a stream may contain; anything else in a buffer
// is not payload and never reaches the host. And a buffer is
// zeroed before it is handed back to the driver, so a
// transaction the driver returns twice types nothing the
// second time: only fresh clocks from the master can put
// payload back into it.
//
// Board selection is the Plus's own entry, XIAO_ESP32S3_PLUS,
// with Flash Size "16MB" and PSRAM "OPI PSRAM". In the Arduino
// IDE / board settings, USB Mode must be "USB-OTG (TinyUSB)" for
// the native USB port to act as a device.
//
// Andrew's design, bench code prepared 2026-12-10.

#include "USB.h"
#include "USBHIDKeyboard.h"
#include "driver/spi_slave.h"

USBHIDKeyboard Keyboard;

// XIAO ESP32S3 Plus SPI pins (silkscreen labels).
static const int SPI_SCK_PIN  = D8;
static const int SPI_MISO_PIN = D9;
static const int SPI_MOSI_PIN = D10;
static const int SPI_CS_PIN   = D3;

// The SPI buffer: TRANS_COUNT transactions of TRANS_BYTES each
// stay queued with the slave driver, so a burst from the master
// has somewhere to land while the keyboard is still typing the
// previous one out.
static const size_t TRANS_BYTES = 128;
static const int    TRANS_COUNT = 4;

static spi_slave_transaction_t trans[TRANS_COUNT];
static uint8_t* rxBuf[TRANS_COUNT];
static uint8_t* txBuf = nullptr;  // zeros: nothing goes back

void setup() {
  // Present this board to the host as a USB keyboard.
  Keyboard.begin();
  USB.begin();

  // DMA-capable buffers for the slave driver, zeroed at birth
  // so no buffer ever starts life holding stale bytes.
  txBuf = (uint8_t*)heap_caps_calloc(TRANS_BYTES, 1,
                                     MALLOC_CAP_DMA);
  for (int i = 0; i < TRANS_COUNT; i++) {
    rxBuf[i] = (uint8_t*)heap_caps_calloc(TRANS_BYTES, 1,
                                          MALLOC_CAP_DMA);
    memset(&trans[i], 0, sizeof(trans[i]));
    trans[i].length = TRANS_BYTES * 8;  // length is in bits
    trans[i].tx_buffer = txBuf;
    trans[i].rx_buffer = rxBuf[i];
    trans[i].user = rxBuf[i];           // find the buffer again
  }                                     // when the transfer lands

  spi_bus_config_t bus = {};
  bus.mosi_io_num = SPI_MOSI_PIN;
  bus.miso_io_num = SPI_MISO_PIN;
  bus.sclk_io_num = SPI_SCK_PIN;
  bus.quadwp_io_num = -1;
  bus.quadhd_io_num = -1;
  bus.max_transfer_sz = TRANS_BYTES;

  spi_slave_interface_config_t slave = {};
  slave.spics_io_num = SPI_CS_PIN;
  slave.flags = 0;
  slave.queue_size = TRANS_COUNT;
  slave.mode = 0;                       // the master must match
  slave.post_setup_cb = nullptr;
  slave.post_trans_cb = nullptr;

  if (spi_slave_initialize(SPI2_HOST, &bus, &slave,
                           SPI_DMA_CH_AUTO) != ESP_OK) {
    // No SPI, no sketch: sit still rather than type at random.
    while (true) {
      delay(1000);
    }
  }
  for (int i = 0; i < TRANS_COUNT; i++) {
    spi_slave_queue_trans(SPI2_HOST, &trans[i], portMAX_DELAY);
  }
}

// The closed set a base64 stream may contain, '=' padding
// included. Any other byte is not payload.
static bool isPayloadByte(uint8_t c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
         (c >= '0' && c <= '9') || c == '+' || c == '/' ||
         c == '=';
}

void loop() {
  // Poll for a completed transaction, no waiting in the call.
  spi_slave_transaction_t* done = nullptr;
  esp_err_t err = spi_slave_get_trans_result(SPI2_HOST, &done, 0);
  if (err == ESP_OK && done != nullptr) {
    // Type the payload the transaction carried, then zero its
    // buffer and hand the transaction back to the driver to be
    // filled again.
    uint8_t* buf = (uint8_t*)done->user;
    size_t n = done->trans_len / 8;     // trans_len is in bits
    if (n > TRANS_BYTES) {
      n = TRANS_BYTES;
    }
    for (size_t i = 0; i < n; i++) {
      if (isPayloadByte(buf[i])) {
        Keyboard.write(buf[i]);
      }
    }
    memset(buf, 0, TRANS_BYTES);
    if (spi_slave_queue_trans(SPI2_HOST, done,
                              portMAX_DELAY) != ESP_OK) {
      delay(10);
    }
  } else {
    // Nothing on SPI: wait 10 ms and look again.
    delay(10);
  }
}
