"""Print what is inside LiDAR (.las/.laz) and image (.tif) files, without loading them whole.

Usage (from the processes folder):
  .venv\\Scripts\\python.exe inspect_data.py "Z:\\Mudgegonga\\LiDAR\\Mudgegonga\\lidars\\terra_las_1_4\\cloud_merged.las"
  .venv\\Scripts\\python.exe inspect_data.py file1.las file2.tif ...
"""
import sys
from pathlib import Path

import numpy as np


def inspect_las(path: Path) -> None:
    import laspy
    with laspy.open(str(path)) as f:
        h = f.header
        n = h.point_count
        area = (h.maxs[0] - h.mins[0]) * (h.maxs[1] - h.mins[1])
        print(f"  LAS version {h.version}, point format {h.point_format.id}")
        print(f"  Points: {n:,}")
        print(f"  Extent: {h.maxs[0] - h.mins[0]:.0f} m x {h.maxs[1] - h.mins[1]:.0f} m "
              f"(about {area / 10_000:.1f} ha), height {h.mins[2]:.1f} to {h.maxs[2]:.1f} m")
        if area > 0:
            print(f"  Average density: {n / area:.0f} points per m2 (over the bounding box)")
        try:
            crs = h.parse_crs()
        except Exception:
            crs = None
        print(f"  Coordinate system: {crs.name if crs else 'none found'}")
        names = list(h.point_format.dimension_names)
        print(f"  Fields: {', '.join(names)}")
        # look at the first million points only, so big files stay quick
        pts = next(f.chunk_iterator(min(n, 1_000_000)))
        if "red" in names:
            r = np.asarray(pts.red)
            has = r.max() > 0
            print(f"  Colour (RGB): {'YES' if has else 'fields exist but are empty'}"
                  + (f", values 0 to {r.max()} ({'16-bit' if r.max() > 255 else '8-bit'})" if has else ""))
        else:
            print("  Colour (RGB): NO")
        if "intensity" in names:
            i = np.asarray(pts.intensity)
            print(f"  Intensity: {'YES' if i.max() > 0 else 'empty'}")
        if "classification" in names:
            cls, cnt = np.unique(np.asarray(pts.classification), return_counts=True)
            labels = {1: "unclassified", 2: "ground", 3: "low veg", 4: "medium veg", 5: "high veg", 6: "building", 7: "noise"}
            share = ", ".join(f"{labels.get(int(c), f'class {c}')} {100 * k / cnt.sum():.0f}%" for c, k in zip(cls, cnt))
            print(f"  Classes (first {len(pts):,} points): {share}")


def inspect_tif(path: Path) -> None:
    import rasterio
    with rasterio.open(str(path)) as r:
        px = abs(r.transform.a)
        if r.crs and r.crs.is_geographic:                 # pixel size is in degrees: convert to metres
            lat = (r.bounds.top + r.bounds.bottom) / 2
            px = px * 111_320 * np.cos(np.radians(lat))
            print("  Note: this file is in latitude/longitude (degrees), not metres like the LiDAR")
        unit = "cm" if px < 1 else "m"
        size = px * 100 if px < 1 else px
        print(f"  Size: {r.width:,} x {r.height:,} pixels, {r.count} band(s), {r.dtypes[0]}")
        print(f"  Pixel size: {size:.1f} {unit}  (covers about {r.width * px:.0f} m x {r.height * px:.0f} m)")
        print(f"  Coordinate system: {r.crs.to_string() if r.crs else 'none found'}")
        kind = {1: "single band (e.g. height model)", 3: "RGB", 4: "RGB + alpha (transparency)"}.get(
            r.count, "multispectral/hyperspectral" if r.count > 4 else "?")
        print(f"  Looks like: {kind}")


def main(paths) -> None:
    if not paths:
        print(__doc__)
        return
    for p in map(Path, paths):
        print(f"\n== {p.name}  ({p.stat().st_size / 1e9:.2f} GB)" if p.exists() else f"\n== {p}: not found")
        if not p.exists():
            continue
        try:
            if p.suffix.lower() in (".las", ".laz"):
                inspect_las(p)
            elif p.suffix.lower() in (".tif", ".tiff"):
                inspect_tif(p)
            else:
                print("  (not a .las/.laz/.tif file)")
        except Exception as e:
            print(f"  Could not read it: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])