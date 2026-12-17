"""Plot training curves from log CSVs (no plotting dependency).

    python plot_training.py runs/log.csv
    python plot_training.py runs/a.csv runs/b.csv --out-dir results

Reads CSVs with step/reward/observer_entropy columns (train.py --log-csv,
or runs/log.csv with mean_reward/observer_entropy) and saves
results/reward.png and results/observer_entropy.png, one line per CSV.
"""
import argparse
import csv
import os
import struct
import zlib

COLOURS = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189),
           (255, 127, 14), (23, 190, 207)]


def read_series(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    def col(*names):
        for name in names:
            if rows and name in rows[0]:
                return [float(r[name]) for r in rows]
        raise ValueError(f"{path}: none of {names} in header")
    return {"step": col("step"), "reward": col("reward", "mean_reward"),
            "observer_entropy": col("observer_entropy")}


def _png(width, height, pixels):
    def chunk(tag, data):
        body = tag + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + bytes(pixels[y * width * 3:(y + 1) * width * 3])
                   for y in range(height))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2,
                                         0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


def draw_curve(series_list, key, path, width=900, height=520):
    pixels = bytearray([255] * width * height * 3)
    def put(x, y, colour):
        if 0 <= x < width and 0 <= y < height:
            i = (y * width + x) * 3
            pixels[i:i + 3] = bytes(colour)
    left, right, top, bottom = 70, width - 20, 20, height - 50
    xs = [x for s in series_list for x in s["step"]]
    ys = [y for s in series_list for y in s[key]]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    if x_hi == x_lo:
        x_hi = x_lo + 1
    if y_hi == y_lo:
        y_hi = y_lo + 1
    pad = 0.05 * (y_hi - y_lo)
    y_lo, y_hi = y_lo - pad, y_hi + pad
    for x in range(left, right):            # axes
        put(x, bottom, (0, 0, 0))
    for y in range(top, bottom):
        put(left, y, (0, 0, 0))
    if y_lo < 0 < y_hi:                     # zero line
        zy = int(bottom - (0 - y_lo) / (y_hi - y_lo) * (bottom - top))
        for x in range(left, right):
            put(x, zy, (200, 200, 200))
    for idx, series in enumerate(series_list):
        colour = COLOURS[idx % len(COLOURS)]
        points = [(int(left + (x - x_lo) / (x_hi - x_lo) * (right - left)),
                   int(bottom - (y - y_lo) / (y_hi - y_lo) * (bottom - top)))
                  for x, y in zip(series["step"], series[key])]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for t in range(steps + 1):
                x = x0 + (x1 - x0) * t // steps
                y = y0 + (y1 - y0) * t // steps
                for dy in (-1, 0, 1):
                    put(x, y + dy, colour)
    with open(path, "wb") as f:
        f.write(_png(width, height, pixels))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csvs", nargs="+")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    series = [read_series(p) for p in args.csvs]
    os.makedirs(args.out_dir, exist_ok=True)
    for key, name in (("reward", "reward.png"),
                      ("observer_entropy", "observer_entropy.png")):
        path = os.path.join(args.out_dir, name)
        draw_curve(series, key, path)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
