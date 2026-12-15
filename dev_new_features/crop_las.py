"""Cut a square out of a big .las/.laz without loading it all into memory.

process2_segment.py --crop-size reads the whole file first, which is slow or fails for files of many GB.
This reads the file in blocks of a few million points and keeps only the points inside the square.
The original is only opened for reading and is never changed; only the new small file is written.

Usage (from the processes folder):
  python ..\\dev_new_features\\crop_las.py <big .las> <small .las> --size 100
  python ..\\dev_new_features\\crop_las.py <big .las> <small .las> --size 100 --center 247900 6087400
Without --center the square is taken from the middle of the file's extent.
"""
import argparse
import time
from pathlib import Path

import laspy
import numpy as np


def crop(src: Path, dst: Path, size: float, center=None, chunk: int = 10_000_000) -> int:
    with laspy.open(str(src)) as f:
        h = f.header
        cx, cy = center if center else ((h.mins[0] + h.maxs[0]) / 2, (h.mins[1] + h.maxs[1]) / 2)
        half = size / 2
        x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half
        print(f"  {h.point_count:,} points; keeping {size:.0f} x {size:.0f} m around ({cx:.1f}, {cy:.1f})")
        kept, done = 0, 0
        t0 = time.time()
        out = laspy.LasHeader(point_format=h.point_format, version=h.version)
        out.scales, out.offsets = h.scales, h.offsets
        for vlr in h.vlrs:                           # keeps the coordinate system and extra fields
            out.vlrs.append(vlr)
        with laspy.open(str(dst), mode="w", header=out) as w:
            for pts in f.chunk_iterator(chunk):
                x, y = np.asarray(pts.x), np.asarray(pts.y)
                m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                if m.any():
                    w.write_points(pts[m])
                    kept += int(m.sum())
                done += len(pts)
                print(f"\r  read {done / h.point_count:5.1%}, kept {kept:,} points  ({time.time() - t0:.0f}s)",
                      end="", flush=True)
        print()
    if kept < 1000:
        dst.unlink(missing_ok=True)
        raise SystemExit(f"Only {kept} points inside the square: try another --center")
    return kept


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="big .las/.laz")
    ap.add_argument("dst", help="small .las/.laz to write")
    ap.add_argument("--size", type=float, default=100, help="square size in metres (default 100)")
    ap.add_argument("--center", nargs=2, type=float, metavar=("X", "Y"), help="centre of the square (default: middle)")
    a = ap.parse_args(argv)
    src, dst = Path(a.src), Path(a.dst)
    if not src.exists():
        raise SystemExit(f"Not found: {src}")
    if dst.resolve() == src.resolve() or (dst.exists() and dst.samefile(src)):
        raise SystemExit("The output must be a new file, not the original: give a different output path")
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Crop {src.name} -> {dst}")
    kept = crop(src, dst, a.size, a.center)
    print(f"  -> {dst.name}: {kept:,} points")


if __name__ == "__main__":
    main()