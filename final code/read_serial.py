"""Record NodeMCU accelerometer readings to a CSV file for later processing."""

import argparse
import csv
from pathlib import Path
import re
import time

import serial


# Match the baud rate passed to Serial.begin() in main.cpp.
BAUD_RATE = 921600

# PySerial returns bytes, so the pattern uses byte strings. Each NUMBER
# captures one signed or unsigned reading from a line like:
# X: -0.13 g    Y: 0.25 g    Z: 1.02 g
NUMBER = rb"([+-]?\d+(?:\.\d+)?)"
READING = re.compile(
    rb"X:\s*" + NUMBER + rb"\s*g\s+Y:\s*" + NUMBER + rb"\s*g\s+Z:\s*"
    + NUMBER + rb"\s*g"
)


def parse_reading(line):
    """Parse one complete firmware line into (x, y, z) in g."""
    if line.endswith(b"\n"):
        match = READING.fullmatch(line.strip())
        if match is not None:
            return tuple(map(float, match.groups()))
    return None


def record(port, output):
    samples = 0
    try:
        # Close the port and flush the CSV when capture ends. Mode "x" creates
        # a new file and raises an error if the name is already taken.
        with serial.Serial(port, BAUD_RATE, timeout=1) as connection:
            with output.open("x", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(("host_elapsed_s", "x_g", "y_g", "z_g"))
                print(f"Recording {port} to {output}. Press Ctrl+C to stop.", flush=True)
                # Start a PC-side clock that is unaffected by wall-clock changes.
                start_ns = time.monotonic_ns()
                while True:
                    # Skip partial lines, boot messages, and invalid readings.
                    sample = parse_reading(connection.readline(256))
                    if sample is None:
                        continue
                    # Record when the PC processed the line and save all three
                    # acceleration values in g to one CSV row.
                    elapsed_s = (time.monotonic_ns() - start_ns) / 1_000_000_000
                    writer.writerow((f"{elapsed_s:.6f}", *sample))
                    samples += 1
    except KeyboardInterrupt:
        # Ctrl+C ends the recording and lets the sample count print below.
        pass
    print(f"Saved {samples} samples to {output}.")


def main():
    # Read the serial port and output path from the command line.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Serial port for the NodeMCU, such as COM3")
    parser.add_argument("output", type=Path, help="Path for a new CSV file")
    args = parser.parse_args()
    try:
        record(args.port, args.output)
    except FileExistsError:
        parser.exit(1, f"Output already exists: {args.output}. Choose a new filename.\n")
    except OSError as error:
        parser.exit(1, f"Capture stopped: {error}\n")


# Start capture only when this file is run as a script.
if __name__ == "__main__":
    main()
