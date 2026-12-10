import csv
import datetime as dt
import pathlib
import re
import sys
import threading

import serial

BAUD = 921600
ODR_HZ = 800.0
G_PER_COUNT = 1.0 / 2048


def now_str():
    return dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python fan_logger.py <port>   e.g. COM4 or /dev/ttyUSB0")
    port = sys.argv[1]

    test_id = input("Test ID (e.g. T06): ").strip() or "TXX"
    desc = input("Description: ").strip()
    notes = input("Setup notes (optional): ").strip()

    logs = pathlib.Path("logs")
    logs.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", desc).strip("-")[:40] or "run"
    base = logs / f"{test_id}_{slug}_{stamp}"
    acc_path, st_path = base.with_name(base.name + "_accel.csv"), base.with_name(base.name + "_status.csv")

    header = (f"# test_id: {test_id}\n# description: {desc}\n# notes: {notes}\n"
              f"# started: {dt.datetime.now().isoformat(timespec='seconds')}\n")
    fa = open(acc_path, "w", newline="")
    fs = open(st_path, "w", newline="")
    fa.write(header + f"# accel range +-4 g, nominal ODR {ODR_HZ:.0f} Hz, t_s = idx / ODR\n"
             "idx,t_s,ax_g,ay_g,az_g\n")
    fs.write(header + "pc_time,t_ms,idx,duty_pct,rpm_meas_signed,rpm_expected_signed\n")

    ser = serial.Serial(port, BAUD, timeout=0.2)
    stop = threading.Event()
    counts = {"A": 0, "S": 0}

    def reader():
        last_print = 0
        while not stop.is_set():
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode(errors="replace").strip()
            if line.startswith("A,"):
                p = line.split(",")
                if len(p) != 5:
                    continue
                try:
                    i, x, y, z = int(p[1]), int(p[2]), int(p[3]), int(p[4])
                except ValueError:
                    continue
                fa.write(f"{i},{i / ODR_HZ:.6f},{x * G_PER_COUNT:.5f},"
                         f"{y * G_PER_COUNT:.5f},{z * G_PER_COUNT:.5f}\n")
                counts["A"] += 1
            elif line.startswith("S,"):
                fs.write(f"{now_str()},{line[2:]}\n")
                fs.flush()
                counts["S"] += 1
                if counts["S"] - last_print >= 5:
                    last_print = counts["S"]
                    print(f"[status] {line[2:]}   accel samples: {counts['A']}")
            elif line.startswith("#"):
                print(line)
                fs.write(f"# {now_str()} {line.lstrip('# ')}\n")
                fs.flush()

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    print(f"Logging to {base.name}_*.csv. Type commands; 'quit' to finish.")
    print("NOTE: 'sweep' holds each step for 60 s and STARTS with 60 s stopped (50%).")
    print("      The fan staying still for the first minute is normal. Don't close this window;")
    print("      type 'quit' when '# sweep done' appears (24 V off first).")

    try:
        while True:
            cmd = input()
            if cmd.strip().lower() in ("quit", "exit", "q"):
                break
            ser.write((cmd.strip() + "\n").encode())
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        stop.set()
        t.join(timeout=1)
        ser.close()
        end = f"# ended: {dt.datetime.now().isoformat(timespec='seconds')}\n"
        fa.write(end); fs.write(end)
        fa.close(); fs.close()

    index = logs / "test_index.csv"
    new = not index.exists()
    with open(index, "a", newline="") as fi:
        w = csv.writer(fi)
        if new:
            w.writerow(["test_id", "started", "description", "notes",
                        "accel_samples", "status_rows", "accel_file", "status_file"])
        w.writerow([test_id, stamp, desc, notes, counts["A"], counts["S"],
                    acc_path.name, st_path.name])
    print(f"Saved {counts['A']} accel samples, {counts['S']} status rows -> {base.name}_*.csv")


if __name__ == "__main__":
    main()
