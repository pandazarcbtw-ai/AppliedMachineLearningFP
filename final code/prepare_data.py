"""Extract log FFT features from an accelerometer CSV recorded by read_serial.py."""

import argparse
import csv
from pathlib import Path

import numpy as np


AXES = ("x_g", "y_g", "z_g")
CSV_COLUMNS = (("host_elapsed_s", *AXES), ("t_s", "ax_g", "ay_g", "az_g"))
SAMPLE_RATE_HZ = 800  # Nominal rate set in main.cpp.
BLOCK_SAMPLES = SAMPLE_RATE_HZ // 2  # 0.5 seconds per block.
HOP_SAMPLES = BLOCK_SAMPLES // 2  # 50% overlap, or 0.25 seconds between blocks.
BINS_PER_GROUP = 5
GROUPS_PER_AXIS = (BLOCK_SAMPLES // 2) // BINS_PER_GROUP
FEATURE_COUNT = len(AXES) * GROUPS_PER_AXIS
MAGNITUDE_FLOOR_G = 1e-12


def load_recording(csv_path):
    """Return elapsed times in seconds and matching (x, y, z) readings in g."""
    timestamps = []
    samples = []

    with Path(csv_path).open(newline="", encoding="utf-8-sig") as csv_file:
        # Lab exports include metadata comments before and after the samples.
        lines = ((number, line) for number, line in enumerate(csv_file, 1)
                 if line.strip() and not line.lstrip().startswith("#"))
        _, header_line = next(lines, (0, ""))
        header = next(csv.reader([header_line]), [])
        for columns in CSV_COLUMNS:
            if all(column in header for column in columns):
                break
        else:
            expected = " or ".join(",".join(columns) for columns in CSV_COLUMNS)
            raise ValueError(f"Expected CSV columns {expected}")

        time_column, *axis_columns = (header.index(column) for column in columns)
        for line_number, line in lines:
            row = next(csv.reader([line]))
            # Keep each timestamp aligned with its three-axis sample by index.
            try:
                timestamp = float(row[time_column])
                sample = tuple(float(row[axis]) for axis in axis_columns)
            except (IndexError, ValueError) as error:
                raise ValueError(f"Invalid reading on CSV line {line_number}") from error
            timestamps.append(timestamp)
            samples.append(sample)

    return timestamps, samples


def spectra(blocks):
    """Return one-sided amplitude spectra for blocks shaped (blocks, samples, axes)."""
    size = blocks.shape[1]
    window = np.hanning(size)
    centered = blocks - blocks.mean(axis=1, keepdims=True)
    # Taper the block edges and remove DC from the FFT result.
    spectrum = np.fft.rfft(centered * window[None, :, None], axis=1)
    magnitudes = np.abs(spectrum[:, 1:]) / window.sum()
    # The Nyquist bin has no negative-frequency partner for even block sizes.
    magnitudes[:, : (size - 1) // 2] *= 2
    return magnitudes


def features_from_blocks(blocks, n_bands=GROUPS_PER_AXIS):
    """Average adjacent FFT magnitudes and return log features ordered by axis."""
    bins = blocks.shape[1] // 2
    if n_bands < 1 or bins % n_bands:
        raise ValueError("The number of FFT bins must be divisible by the band count")
    magnitudes = spectra(blocks).transpose(0, 2, 1)
    groups = magnitudes.reshape(len(blocks), len(AXES), n_bands, bins // n_bands)
    averages = groups.mean(axis=3)
    features = np.log10(np.maximum(averages, MAGNITUDE_FLOOR_G))
    return features.reshape(len(blocks), len(AXES) * n_bands).astype(np.float32)


def extract_features(samples):
    """Return float32 features shaped (complete_blocks, 120), ordered by axis."""
    readings = np.asarray(samples, dtype=np.float64)
    if readings.shape == (0,):
        readings = readings.reshape(0, len(AXES))
    if readings.ndim != 2 or readings.shape[1] != len(AXES):
        raise ValueError("Expected acceleration readings shaped (samples, 3)")
    if not np.isfinite(readings).all():
        raise ValueError("Acceleration readings must be finite")

    # Use only complete blocks and assume consecutive rows are spaced at 800 Hz.
    starts = range(0, len(readings) - BLOCK_SAMPLES + 1, HOP_SAMPLES)
    features = np.empty((len(starts), FEATURE_COUNT), dtype=np.float32)
    offsets = np.arange(BLOCK_SAMPLES)
    # Limit temporary FFT arrays when processing long recordings.
    for first in range(0, len(starts), 128):
        batch = np.asarray(starts[first : first + 128])
        blocks = readings[batch[:, None] + offsets]
        features[first : first + len(batch)] = features_from_blocks(blocks)

    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="CSV file saved by read_serial.py")
    parser.add_argument("--output", type=Path, help="Save features to a new NumPy .npy file")
    args = parser.parse_args()

    try:
        _, samples = load_recording(args.csv_path)
        features = extract_features(samples)
        if len(features) == 0:
            raise ValueError(f"Need at least {BLOCK_SAMPLES} readings for one complete block")
        if args.output is not None:
            if args.output.suffix.lower() != ".npy":
                raise ValueError("Feature output path must end in .npy")
            with args.output.open("xb") as output_file:
                np.save(output_file, features, allow_pickle=False)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Could not read {args.csv_path}: {error}\n")

    print(f"Loaded {len(samples)} samples and extracted features with shape {features.shape}.")
    if args.output is not None:
        print(f"Saved features to {args.output}.")


if __name__ == "__main__":
    main()
