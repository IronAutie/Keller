#!/usr/bin/env python3
"""send_tile.py: the host end of the tile-uplink protocol.

Sends one tile's base64 stream to the C6 (tile-uplink.ino) over
its USB serial port, following the protocol so the operator
does not have to: wait for RDY, send TILE <n>, take the "+",
send the payload in lines of at most 64 characters, take the
"*", send the CRC32 of the payload exactly as sent, and report
the verdict (OK or ERR), the SENT, and the closing RDY.

The point of the pipe is focus. Once it is launched it needs no
keystrokes, so the operator can click into the window the S3
will type into and sit there while the exchange runs. The
--delay option waits that many seconds after RDY before the
TILE line goes out, which is the window for moving focus.

Usage:
    python3 send_tile.py STREAM_FILE [--port /dev/ttyACM0]
                                     [--delay SECONDS]
    python3 send_tile.py --example [--delay SECONDS]

--example sends the worked example from the sketch header
(SGVsbG8, CRC 8FBC5D8B) instead of a file. The stream file is
read as text and stripped of leading and trailing whitespace;
the stream itself carries no whitespace.

Standard library only. Andrew's design, bench code prepared
2026-12-10.
"""

import argparse
import binascii
import os
import select
import sys
import termios
import time

EXAMPLE_PAYLOAD = "SGVsbG8"


class Board:
    """A line-wise conversation with the board on its port."""

    def __init__(self, port):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY)
        attrs = termios.tcgetattr(self.fd)
        attrs[0] = 0                      # iflag: no translation
        attrs[1] = 0                      # oflag: no translation
        attrs[2] = termios.B115200 | termios.CS8 | termios.CREAD \
            | termios.CLOCAL
        attrs[3] = 0                      # lflag: raw, no echo
        attrs[4] = termios.B115200        # ispeed
        attrs[5] = termios.B115200        # ospeed
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self.pending = b""

    def send_line(self, line):
        print(f"-> {line}")
        os.write(self.fd, (line + "\n").encode("ascii"))

    def read_line(self, timeout):
        """One line from the board, or None when time runs out."""
        deadline = time.monotonic() + timeout
        while True:
            cut = self.pending.find(b"\n")
            if cut >= 0:
                raw = self.pending[:cut]
                self.pending = self.pending[cut + 1:]
                return raw.rstrip(b"\r").decode("ascii", "replace")
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            ready, _, _ = select.select([self.fd], [], [], left)
            if not ready:
                return None
            chunk = os.read(self.fd, 256)
            if chunk:
                self.pending += chunk

    def expect(self, wanted, timeout, heartbeat=False):
        """Read lines until one equals `wanted`; print them all.

        With heartbeat, an empty line goes out once if nothing
        arrives promptly: the protocol answers it with a fresh
        RDY, which covers a board that greeted before we opened
        the port.
        """
        deadline = time.monotonic() + timeout
        poked = False
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"timed out waiting for {wanted}")
            line = self.read_line(min(left, 2.0))
            if line is None:
                if heartbeat and not poked:
                    self.send_line("")
                    poked = True
                continue
            print(f"C6: {line}")
            if line == wanted:
                return
            if line == "ERR":
                raise RuntimeError("the board answered ERR")


def send_tile(board, payload, delay):
    n = len(payload)
    board.expect("RDY", 10.0, heartbeat=True)
    if delay > 0:
        print(f"waiting {delay:g} s: move focus to the typing "
              "window now")
        time.sleep(delay)
    board.send_line(f"TILE {n}")
    board.expect("+", 5.0)
    for start in range(0, n, 64):
        board.send_line(payload[start:start + 64])
    board.expect("*", 10.0)
    crc = binascii.crc32(payload.encode("ascii")) & 0xFFFFFFFF
    board.send_line(f"CRC {crc:08X}")
    board.expect("OK", 10.0)
    # Forwarding types 128 characters a transaction at 10 ms a
    # keystroke, with a 3 s gap between transactions: allow
    # room for the whole stream at that pace, plus slack.
    board.expect("SENT", 60.0 + n / 5.0)
    board.expect("RDY", 10.0)


def main():
    parser = argparse.ArgumentParser(
        description="Send one tile's stream to the C6.")
    parser.add_argument("stream_file", nargs="?",
                        help="file holding the base64 stream")
    parser.add_argument("--example", action="store_true",
                        help="send the worked example instead")
    parser.add_argument("--port", default="/dev/ttyACM0",
                        help="the C6's serial port")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="seconds to wait after RDY, before "
                             "TILE, for moving keyboard focus")
    args = parser.parse_args()

    if args.example:
        payload = EXAMPLE_PAYLOAD
    elif args.stream_file:
        with open(args.stream_file, "r", encoding="ascii") as f:
            payload = f.read().strip()
    else:
        parser.error("give a stream file, or --example")
    if not payload or not all(0x21 <= ord(c) <= 0x7E
                              for c in payload):
        print("the stream is empty or carries characters "
              "outside printable ASCII", file=sys.stderr)
        return 1

    board = Board(args.port)
    try:
        send_tile(board, payload, args.delay)
    except (TimeoutError, RuntimeError) as failure:
        print(f"stopped: {failure}", file=sys.stderr)
        return 1
    print(f"done: {len(payload)} characters accepted and "
          "forwarded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
