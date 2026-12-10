"""Colour of every tree's crown, as the first step towards Foliage_condition.

Reads the result of tree_info.py (which tree each point belongs to) and the real point colours from the
file tree_info.py measured (tree_info.py repaints the trees in display colours, so the real colours must
come from its input: same points, same order). Only points in the crown are used: above the tree's crown
base, so trunks and understorey do not count.

Writes, next to the input:
  <name>_colour.csv      one row per tree: tree_id plus the colour columns below
  <name>_trees_colour.csv  <name>_trees.csv with the colour columns added (open in Excel, or join in QGIS)
  <name>_colour.png      a quick look: tree tops coloured by greenness, and how greenness is spread

Colour columns (colours scaled 0 to 1):
  crown_points      points used
  mean_r, mean_g, mean_b
  gcc               green share, G / (R + G + B): about 0.33 is grey, higher is greener
  exg               excess green, 2g - r - b on the shares: above 0 green, below 0 brown/grey
  exg_sd            how much the greenness varies inside the crown
  nongreen_frac     share of crown points that are not green (exg < --green-limit): brown, grey, bare branches
  brightness        mean of R, G, B: very dark crowns are often in shadow, so their colour is less reliable

Usage (app run folder):
  python tree_colour.py C:\\TreeProfiling\\runs\\<run>\\sat_result_merged_info.laz
Usage (process 2 output):
  python tree_colour.py results\\try_site\\li2012_py\\points_treeid_info.laz
The real colours are taken from the same name without "_info" (sat_result_merged.laz, points_treeid.laz);
use --colour-from to name another file with the same points.
"""
import argparse
import csv
import time
from pathlib import Path

import laspy
import numpy as np

CHUNK = 5_000_000
COLOUR_COLUMNS = ["crown_points", "mean_r", "mean_g", "mean_b", "gcc", "exg", "exg_sd", "nongreen_frac", "brightness"]


def read_trees(csv_path: Path) -> list:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def crown_floor(trees: list, max_id: int) -> np.ndarray:
    """Lowest z that counts as crown, per tree ID: ground (top_z - height) + crown base."""
    floor = np.full(max_id + 1, np.inf)
    for t in trees:
        tid = int(t["tree_id"])
        top, h = float(t["top_z"]), float(t["height_m"])
        try:
            base = float(t["crown_base_m"])
        except (KeyError, ValueError):
            base = float("nan")
        if not np.isfinite(base):
            base = 0.5 * h                      # no crown base measured: use the upper half of the tree
        floor[tid] = top - h + base
    return floor


def measure(info_laz: Path, colour_laz: Path, trees: list, green_limit: float) -> dict:
    """Add up colours per tree in blocks, so big files do not fill the memory."""
    max_id = max(int(t["tree_id"]) for t in trees)
    floor = crown_floor(trees, max_id)
    n = np.zeros(max_id + 1)
    s = {k: np.zeros(max_id + 1) for k in ("r", "g", "b", "exg", "exg2", "nongreen")}
    with laspy.open(str(info_laz)) as fi, laspy.open(str(colour_laz)) as fc:
        if fi.header.point_count != fc.header.point_count:
            raise SystemExit(f"{info_laz.name} has {fi.header.point_count:,} points but {colour_laz.name} has "
                             f"{fc.header.point_count:,}: they must be the same points (use --colour-from)")
        if "red" not in fc.header.point_format.dimension_names:
            raise SystemExit(f"{colour_laz.name} has no colour (red/green/blue)")
        for a, c in zip(fi.chunk_iterator(CHUNK), fc.chunk_iterator(CHUNK)):
            if not np.array_equal(np.asarray(a.X[:1000]), np.asarray(c.X[:1000])):
                raise SystemExit(f"{info_laz.name} and {colour_laz.name} are not in the same point order")
            tid = np.asarray(a.TreeID).astype(np.int64)
            keep = (tid > 0) & (tid <= max_id)
            tid = tid[keep]
            z = np.asarray(a.z)[keep]
            keep2 = z >= floor[tid]                                   # crown points only
            tid = tid[keep2]
            rgb = np.stack([np.asarray(c.red), np.asarray(c.green), np.asarray(c.blue)], 1)[keep][keep2].astype(float)
            rgb /= 65535.0 if rgb.max() > 255 else 255.0
            total = rgb.sum(1)
            ok = total > 0.03                                         # skip black points (no colour)
            tid, rgb, total = tid[ok], rgb[ok], total[ok]
            share = rgb / total[:, None]
            exg = 2 * share[:, 1] - share[:, 0] - share[:, 2]
            n += np.bincount(tid, minlength=max_id + 1)
            for k, v in (("r", rgb[:, 0]), ("g", rgb[:, 1]), ("b", rgb[:, 2]), ("exg", exg), ("exg2", exg * exg),
                         ("nongreen", (exg < green_limit).astype(float))):
                s[k] += np.bincount(tid, weights=v, minlength=max_id + 1)
    out = {}
    for t in trees:
        i = int(t["tree_id"])
        if n[i] == 0:
            out[i] = {"crown_points": 0}
            continue
        r, g, b = s["r"][i] / n[i], s["g"][i] / n[i], s["b"][i] / n[i]
        exg = s["exg"][i] / n[i]
        out[i] = {"crown_points": int(n[i]), "mean_r": r, "mean_g": g, "mean_b": b,
                  "gcc": g / (r + g + b) if r + g + b else float("nan"), "exg": exg,
                  "exg_sd": float(np.sqrt(max(s["exg2"][i] / n[i] - exg * exg, 0.0))),
                  "nongreen_frac": s["nongreen"][i] / n[i], "brightness": (r + g + b) / 3}
    return out


def fmt(v):
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.4f}"
    return v


def write_outputs(base: Path, trees: list, colour: dict) -> list:
    one = base.with_name(base.name + "_colour.csv")
    with open(one, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tree_id"] + COLOUR_COLUMNS)
        for t in trees:
            c = colour[int(t["tree_id"])]
            w.writerow([t["tree_id"]] + [fmt(c.get(k, float("nan"))) for k in COLOUR_COLUMNS])
    both = base.with_name(base.name + "_trees_colour.csv")
    with open(both, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = list(trees[0].keys())
        w.writerow(cols + COLOUR_COLUMNS)
        for t in trees:
            c = colour[int(t["tree_id"])]
            w.writerow([t[k] for k in cols] + [fmt(c.get(k, float("nan"))) for k in COLOUR_COLUMNS])
    return [one, both]


def quick_look(base: Path, trees: list, colour: dict, green_limit: float) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = [int(t["tree_id"]) for t in trees if colour[int(t["tree_id"])].get("crown_points", 0) > 0]
    x = np.array([float(t["top_x"]) for t in trees if int(t["tree_id"]) in ids])
    y = np.array([float(t["top_y"]) for t in trees if int(t["tree_id"]) in ids])
    exg = np.array([colour[i]["exg"] for i in ids])
    area = np.array([float(t.get("crown_area_m2") or 10) for t in trees if int(t["tree_id"]) in ids])
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.4, 1]})
    lim = max(abs(exg).max(), 0.05)
    sc = ax[0].scatter(x - x.min(), y - y.min(), c=exg, s=np.clip(area, 4, 400), cmap="BrBG", vmin=-lim, vmax=lim,
                       edgecolors="k", linewidths=0.3)
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].set_title("Tree tops, size = crown area, colour = greenness (ExG)")
    ax[0].set_xlabel("m")
    fig.colorbar(sc, ax=ax[0], label="ExG: brown/grey  <  0  <  green")
    ax[1].hist(exg, bins=30, color="#5a8f5a")
    ax[1].axvline(green_limit, color="#8a5a2b", ls="--", label=f"green limit {green_limit}")
    ax[1].set_title(f"Greenness of {len(ids)} crowns")
    ax[1].set_xlabel("ExG (mean over the crown)")
    ax[1].legend()
    fig.tight_layout()
    path = base.with_name(base.name + "_colour.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("info_laz", help="the _info.laz written by tree_info.py")
    ap.add_argument("--colour-from", help="file with the real colours (default: same name without _info)")
    ap.add_argument("--trees", help="the _trees.csv written by tree_info.py (default: found next to info_laz)")
    ap.add_argument("--green-limit", type=float, default=0.02,
                    help="a crown point with ExG below this counts as not green (default 0.02)")
    a = ap.parse_args(argv)
    t0 = time.time()
    info = Path(a.info_laz)
    if not info.stem.endswith("_info"):
        raise SystemExit("Give the _info.laz written by tree_info.py")
    base = info.with_name(info.stem[:-len("_info")])
    colour_laz = Path(a.colour_from) if a.colour_from else next(
        (p for p in (base.with_suffix(".laz"), base.with_suffix(".las")) if p.exists()), base.with_suffix(".laz"))
    trees_csv = Path(a.trees) if a.trees else base.with_name(base.name + "_trees.csv")
    for p in (info, colour_laz, trees_csv):
        if not p.exists():
            raise SystemExit(f"Not found: {p}")
    trees = read_trees(trees_csv)
    print(f"Tree colour: {len(trees)} trees, colours from {colour_laz.name}")
    colour = measure(info, colour_laz, trees, a.green_limit)
    files = write_outputs(base, trees, colour)
    files.append(quick_look(base, trees, colour, a.green_limit))
    exg = np.array([c["exg"] for c in colour.values() if c.get("crown_points", 0) > 0])
    empty = sum(1 for c in colour.values() if c.get("crown_points", 0) == 0)
    print(f"  greenness (ExG) per crown: median {np.median(exg):.3f}, lowest {exg.min():.3f}, highest {exg.max():.3f}")
    print(f"  {int((exg < a.green_limit).sum())} trees are mostly not green" + (f", {empty} had no crown points" if empty else ""))
    print("  -> " + ", ".join(p.name for p in files) + f"  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
