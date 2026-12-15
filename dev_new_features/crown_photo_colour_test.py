"""Leaf colour of every tree crown from an aerial photo (orthomosaic): green leaves, brown leaves, bare branches.

Why: the laser scan cannot see colour, and a crown whose leaves have turned brown is still "full" to it. A sharp
photo (about 1 cm per pixel) shows the leaves themselves. Each pixel inside a crown is sorted by its colour:
  green    green or olive leaves                       hue >= --green-hue (default 45 degrees), some colour
  brown    brown, orange or red leaves                 hue <  --green-hue, clearly coloured (saturation >= --brown-sat)
  bare     white or light grey: bare branches, bark    little colour (saturation < --bare-sat) and bright (>= --bare-v)
  shadow   too dark to judge                           brightness < --shadow-v (left out of the shares)
  other    anything else (dull grey, dark bark)
Shares are of the crown's judged pixels (everything except shadow and outside the photo).

The limits depend on the camera and the light: the same trees look brown in one photo and grey in another. They
were set on the Mudgegonga Metashape orthomosaic. On a new photo, look at the check picture and adjust them.

Usage (from the processes folder):
  python ..\\dev_new_features\\crown_photo_colour.py <crowns .shp or .gpkg> <photo .tif>
  e.g. crowns = C:\\TreeProfiling\\runs\\<run>\\sat_result_merged_crowns.shp
       photo  = Z:\\Mudgegonga\\RGB\\mudgegonga.files\\mudgegonga.tif
The photo may be in any coordinate system (the crowns are converted to match it).

Where the photo does not reach a crown (a crop past the photo's edge, a site flown without one), --points uses
the colours of the laser points instead: the DJI L2 camera colours every point. A top-down picture is made from
the highest point in each 3-10 cm cell, and only cells whose highest point belongs to the tree count, so ground
and neighbours seen through gaps are left out. The same colour rules apply. Colours from laser points are
coarser than the photo; with both, the script prints how well they agree on the crowns that have both.
  python crown_photo_colour.py <crowns .shp> <photo .tif> --points <run>\\sat_result_merged_info.laz
  python crown_photo_colour.py <crowns .shp> --points <run>\\sat_result_merged_info.laz      (no photo)

Writes next to the crowns:
  <name>_photo.csv          one row per tree: tree_id, photo_cover, green_frac, brown_frac, bare_frac, other_frac,
                            shadow_frac, n_pixels, colour_source (photo / points / none) and, with --points, the
                            laser-point shares of every crown (pts_*) for comparing the two
  <name>_trees_photo.csv    the _trees.csv with those columns added (when a _trees.csv is found)
  <name>_photo_check.png    12 crowns from least to most brown: the photo next to how its pixels were sorted
"""
import argparse
import time
from pathlib import Path

import numpy as np

CLASS_NAMES = ["green", "brown", "bare", "other", "shadow"]
CLASS_RGB = np.array([[40, 170, 60], [215, 110, 30], [245, 245, 245], [120, 120, 120], [0, 0, 0]], np.uint8)


def hsv(rgb: np.ndarray):
    """Hue (0-360), saturation and brightness (0-1) of an (..., 3) array of colours in 0-1."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    s = (mx - mn) / np.maximum(mx, 1e-6)
    return h, s, mx


def sort_pixels(rgb: np.ndarray, lim) -> np.ndarray:
    """Class index per pixel: 0 green, 1 brown, 2 bare, 3 other, 4 shadow."""
    h, s, v = hsv(rgb)
    cls = np.full(h.shape, 3, np.uint8)
    cls[v < lim.shadow_v] = 4
    lit = v >= lim.shadow_v
    cls[lit & (s < lim.bare_sat) & (v >= lim.bare_v)] = 2
    cls[lit & (h >= lim.green_hue) & (h < 180) & (s >= 0.15)] = 0
    cls[lit & ((h < lim.green_hue) | (h >= 330)) & (s >= lim.brown_sat)] = 1
    return cls


def pixel_size_m(src) -> float:
    px = abs(src.transform.a)
    if src.crs and src.crs.is_geographic:
        lat = (src.bounds.top + src.bounds.bottom) / 2
        px *= 111_320 * np.cos(np.radians(lat))
    return px


def read_crown(src, geom, step: int, pad_px: int = 0):
    """Read the photo under one crown, every `step`-th pixel. Returns (rgb 0-1, inside-crown mask, valid mask)
    or None when the crown is outside the photo."""
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds
    from affine import Affine
    win = from_bounds(*geom.bounds, transform=src.transform).round_offsets().round_lengths()
    win = rasterio.windows.Window(win.col_off - pad_px, win.row_off - pad_px,
                                  win.width + 2 * pad_px, win.height + 2 * pad_px)
    full = rasterio.windows.Window(0, 0, src.width, src.height)
    try:
        win = win.intersection(full)
    except rasterio.errors.WindowError:
        return None
    if win.width < step or win.height < step:
        return None
    oh, ow = max(1, int(win.height // step)), max(1, int(win.width // step))
    bands = [1, 2, 3] + ([4] if src.count >= 4 else [])
    a = src.read(bands, window=win, out_shape=(len(bands), oh, ow), boundless=False)
    scale = 65535.0 if a.dtype == np.uint16 else (1.0 if a.dtype.kind == "f" else 255.0)
    rgb = np.moveaxis(a[:3], 0, -1).astype(np.float32) / scale
    valid = (a[3] > 0) if len(bands) == 4 else (rgb.sum(-1) > 0)
    tr = rasterio.windows.transform(win, src.transform) * Affine.scale(win.width / ow, win.height / oh)
    inside = geometry_mask([geom], out_shape=(oh, ow), transform=tr, invert=True, all_touched=False)
    return rgb, inside, valid


def measure(crowns, photo: Path, lim, res_m: float):
    import rasterio
    rows = []
    with rasterio.open(str(photo)) as src:
        if src.count < 3:
            raise SystemExit(f"{photo.name} has {src.count} band(s): give a colour (RGB) orthomosaic")
        px = pixel_size_m(src)
        step = max(1, int(round(res_m / px))) if res_m > 0 else 1
        print(f"  photo: {src.width:,} x {src.height:,} pixels, {px * 100:.1f} cm each; reading every {step}. pixel "
              f"(about {px * step * 100:.1f} cm)")
        c = crowns.to_crs(src.crs) if src.crs and crowns.crs and crowns.crs != src.crs else crowns
        for tid, geom in zip(c.tree_id, c.geometry):
            row = {"tree_id": int(tid), "photo_cover": 0.0, "n_pixels": 0}
            got = read_crown(src, geom, step) if geom is not None and not geom.is_empty else None
            if got is not None:
                rgb, inside, valid = got
                n_in = int(inside.sum())
                use = inside & valid
                row["photo_cover"] = round(use.sum() / n_in, 3) if n_in else 0.0
                if use.sum() > 0:
                    cls = sort_pixels(rgb[use], lim)
                    counts = np.bincount(cls, minlength=5)
                    judged = counts[:4].sum()
                    row["n_pixels"] = int(use.sum())
                    row["shadow_frac"] = round(counts[4] / counts.sum(), 3)
                    for k, name in enumerate(CLASS_NAMES[:4]):
                        row[f"{name}_frac"] = round(counts[k] / judged, 3) if judged else np.nan
            rows.append(row)
    return rows, step



def points_picture(info_laz: Path, colour_laz: Path, bounds, cell: float, chunk: int = 5_000_000):
    """A top-down picture made from the coloured laser points: in each cell of `cell` metres, the colour and
    tree number of the highest point. Read in chunks, so big files do not fill the memory.
    Returns (rgb uint8 HxWx3, tree id int32 HxW, has-colour bool HxW, transform)."""
    import laspy
    from affine import Affine
    x0, y0, x1, y1 = bounds
    w, h = int(np.ceil((x1 - x0) / cell)) + 1, int(np.ceil((y1 - y0) / cell)) + 1
    zmax = np.full(w * h, -np.inf, np.float32)
    tree = np.zeros(w * h, np.int32)
    rgb = np.zeros((w * h, 3), np.uint8)
    with laspy.open(str(info_laz)) as fi, laspy.open(str(colour_laz)) as fc:
        if fi.header.point_count != fc.header.point_count:
            raise SystemExit(f"{info_laz.name} and {colour_laz.name} do not hold the same points")
        names = set(fc.header.point_format.dimension_names)
        if not {"red", "green", "blue"} <= names:
            raise SystemExit(f"{colour_laz.name} has no colour (red/green/blue)")
        tid_name = next((n for n in fi.header.point_format.dimension_names if n.lower() == "treeid"), None)
        if tid_name is None:
            raise SystemExit(f"{info_laz.name} has no TreeID: give the _info.laz written by tree_info.py")
        sixteen = None
        for a, c in zip(fi.chunk_iterator(chunk), fc.chunk_iterator(chunk)):
            x, y, z = np.asarray(a.x), np.asarray(a.y), np.asarray(a.z, dtype=np.float32)
            ix = ((x - x0) / cell).astype(np.int64)
            iy = ((y1 - y) / cell).astype(np.int64)
            inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            if not inside.any():
                continue
            flat = (iy * w + ix)[inside]
            z = z[inside]
            col = np.stack([np.asarray(c.red), np.asarray(c.green), np.asarray(c.blue)], 1)[inside]
            if sixteen is None:
                sixteen = bool(col.max() > 255)
            if sixteen:
                col = col >> 8
            t = np.asarray(getattr(a, tid_name)).astype(np.int64)[inside]
            order = np.lexsort((z, flat))                         # by cell, then height: the last is the highest
            fs = flat[order]
            top = order[np.r_[fs[1:] != fs[:-1], True]]
            f = flat[top]
            higher = z[top] > zmax[f]
            f, top = f[higher], top[higher]
            zmax[f] = z[top]
            tree[f] = t[top]
            rgb[f] = col[top].astype(np.uint8)
    has_colour = (rgb.astype(np.int32).sum(1) > 8) & np.isfinite(zmax)   # black = the camera gave no colour
    transform = Affine(cell, 0, x0, 0, -cell, y1)
    return rgb.reshape(h, w, 3), tree.reshape(h, w), has_colour.reshape(h, w), transform


def points_cell_size(info_laz: Path, bounds, max_cells: int = 40_000_000) -> float:
    """About two points per cell on the top of the canopy, never under 3 cm, and a picture of at most max_cells."""
    import laspy
    with laspy.open(str(info_laz)) as f:
        hd = f.header
        area = max((hd.maxs[0] - hd.mins[0]) * (hd.maxs[1] - hd.mins[1]), 1.0)
        density = hd.point_count / area
    cell = float(np.clip(1.5 / np.sqrt(max(density, 1e-6)), 0.03, 0.25))
    x0, y0, x1, y1 = bounds
    while ((x1 - x0) / cell) * ((y1 - y0) / cell) > max_cells:
        cell *= 1.25
    return round(cell, 3)


def measure_points(crowns, info_laz: Path, colour_laz: Path, lim, photo_px_m: float = 0.02):
    """The same shares as measure(), from the coloured laser points instead of the photo. Only cells whose highest
    point belongs to this tree count, so ground and neighbouring trees inside the outline are left out.
    n_pixels is given in photo pixels of photo_px_m (2 cm), so the same --min-lit applies."""
    from rasterio.features import geometry_mask
    from rasterio.windows import Window, from_bounds, transform as win_transform
    bounds = tuple(crowns.total_bounds)
    cell = points_cell_size(info_laz, bounds)
    rgb, tree, has_colour, tr = points_picture(info_laz, colour_laz, bounds, cell)
    h, w = tree.shape
    print(f"  laser-point picture: {w:,} x {h:,} cells of {cell * 100:.1f} cm "
          f"({has_colour.mean():.0%} of cells with a coloured point)")
    scale = (cell / photo_px_m) ** 2
    rows = []
    for tid, geom in zip(crowns.tree_id, crowns.geometry):
        row = {"tree_id": int(tid), "pts_cover": 0.0, "pts_n_pixels": 0}
        if geom is None or geom.is_empty:
            rows.append(row)
            continue
        win = from_bounds(*geom.bounds, transform=tr).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, w, h)) if win.width > 0 and win.height > 0 else None
        if win is None or win.width < 1 or win.height < 1:
            rows.append(row)
            continue
        r0, c0, hh, ww = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
        inside = geometry_mask([geom], out_shape=(hh, ww), transform=win_transform(win, tr), invert=True,
                               all_touched=False)
        n_in = int(inside.sum())
        own = inside & (tree[r0:r0 + hh, c0:c0 + ww] == int(tid)) & has_colour[r0:r0 + hh, c0:c0 + ww]
        if n_in:
            row["pts_cover"] = round(own.sum() / n_in, 3)
        if own.sum() > 0:
            cls = sort_pixels(rgb[r0:r0 + hh, c0:c0 + ww][own].astype(np.float32) / 255.0, lim)
            counts = np.bincount(cls, minlength=5)
            judged = counts[:4].sum()
            row["pts_n_pixels"] = int(round(own.sum() * scale))
            row["pts_shadow_frac"] = round(counts[4] / counts.sum(), 3)
            for k, name in enumerate(CLASS_NAMES[:4]):
                row[f"pts_{name}_frac"] = round(counts[k] / judged, 3) if judged else np.nan
        rows.append(row)
    return rows


def check_picture(path: Path, crowns, photo: Path, table, lim, step: int) -> None:
    """12 crowns from least to most brown: the photo crop with the outline, next to the sorted pixels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    ok = table[(table.photo_cover >= 0.9) & (table.n_pixels >= 3000)].sort_values("brown_frac")   # skip tiny crowns
    if len(ok) == 0:
        print("  (no crown fully inside the photo: no check picture)")
        return
    pick = ok.iloc[np.unique(np.linspace(0, len(ok) - 1, min(12, len(ok))).astype(int))]
    n = len(pick)
    cols = 4
    rws = int(np.ceil(n / 2))
    fig, axs = plt.subplots(rws, cols, figsize=(14, 3.4 * rws))
    axs = np.atleast_2d(axs)
    with rasterio.open(str(photo)) as src:
        c = crowns.to_crs(src.crs) if src.crs and crowns.crs and crowns.crs != src.crs else crowns
        geoms = dict(zip(c.tree_id.astype(int), c.geometry))
        for i, (_, r) in enumerate(pick.iterrows()):
            got = read_crown(src, geoms[int(r.tree_id)], step, pad_px=int(40 / step) * step)
            a1, a2 = axs[i // 2, (i % 2) * 2], axs[i // 2, (i % 2) * 2 + 1]
            if got is None:
                continue
            rgb, inside, valid = got
            shown = np.clip(rgb, 0, 1)
            sorted_img = CLASS_RGB[sort_pixels(rgb, lim)]
            sorted_img[~(inside & valid)] = (sorted_img[~(inside & valid)] * 0.25).astype(np.uint8)
            a1.imshow(shown)
            a1.contour(inside, levels=[0.5], colors="yellow", linewidths=1)
            a2.imshow(sorted_img)
            a1.set_title(f"tree {int(r.tree_id)}", fontsize=10)
            a2.set_title(f"green {r.green_frac:.0%}  brown {r.brown_frac:.0%}  bare {r.bare_frac:.0%}", fontsize=10)
            for a in (a1, a2):
                a.set_xticks([]), a.set_yticks([])
    for j in range(n, rws * 2):
        axs[j // 2, (j % 2) * 2].axis("off"), axs[j // 2, (j % 2) * 2 + 1].axis("off")
    fig.suptitle("Photo (crown outline yellow)  |  sorted: green leaves, brown leaves, white = bare, grey = other, "
                 "black = shadow", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crowns", help="crown outlines (.shp or .gpkg) with a tree_id column")
    ap.add_argument("photo", nargs="?", help="orthomosaic .tif (RGB, any coordinate system); optional with --points")
    ap.add_argument("--points", help="the run's _info.laz (tree_info.py): where the photo does not reach a crown, "
                                     "use the colours of the laser points instead (from the same name without _info)")
    ap.add_argument("--res", type=float, default=0.02,
                    help="read the photo at about this pixel size in metres, to save time (default 0.02; 0 = full)")
    ap.add_argument("--points-cover", type=float, default=0.3,
                    help="share of the crown that must show this tree's own coloured points (default 0.3: about a "
                         "third of the laser points have no colour, and gaps show ground or neighbours)")
    ap.add_argument("--green-hue", type=float, default=45, help="hue (degrees) from which a pixel is green (default 45)")
    ap.add_argument("--brown-sat", type=float, default=0.25, help="minimum colour strength for brown (default 0.25)")
    ap.add_argument("--bare-sat", type=float, default=0.25, help="maximum colour strength for bare (default 0.25)")
    ap.add_argument("--bare-v", type=float, default=0.5, help="minimum brightness for bare (default 0.5)")
    ap.add_argument("--shadow-v", type=float, default=0.22, help="below this brightness a pixel is shadow (default 0.22)")
    a = ap.parse_args(argv)
    t0 = time.time()
    import geopandas as gpd
    import pandas as pd
    if not a.photo and not a.points:
        raise SystemExit("Give a photo, --points <the run's _info.laz>, or both")
    crowns_path = Path(a.crowns)
    photo = Path(a.photo) if a.photo else None
    info_laz = Path(a.points) if a.points else None
    colour_laz = None
    if info_laz is not None:
        stem = info_laz.stem[:-len("_info")] if info_laz.stem.endswith("_info") else info_laz.stem
        colour_laz = next((info_laz.with_name(stem + e) for e in (".laz", ".las")
                           if info_laz.with_name(stem + e).exists()), None)
        if colour_laz is None or colour_laz == info_laz:
            raise SystemExit(f"--points: no coloured point cloud {stem}.laz next to {info_laz.name}")
    for p in (crowns_path, photo, info_laz):
        if p is not None and not p.exists():
            raise SystemExit(f"Not found: {p}")
    crowns = gpd.read_file(crowns_path)
    if "tree_id" not in crowns.columns:
        raise SystemExit(f"{crowns_path.name} has no tree_id column")
    base_name = crowns_path.stem
    for tail in ("_foliage_crowns", "_crowns"):
        if base_name.endswith(tail):
            base_name = base_name[: -len(tail)]
            break
    base = crowns_path.with_name(base_name)
    print(f"Crown photo colour: {len(crowns)} crowns, photo {photo.name if photo else '(none)'}"
          + (f", laser-point colours from {colour_laz.name}" if colour_laz else ""))
    shares = ["photo_cover", "green_frac", "brown_frac", "bare_frac", "other_frac", "shadow_frac", "n_pixels"]
    if photo is not None:
        rows, step = measure(crowns, photo, a, a.res)
        table = pd.DataFrame(rows)
    else:
        table, step = pd.DataFrame({"tree_id": crowns.tree_id.astype(int), "photo_cover": 0.0, "n_pixels": 0}), 1
    for col in shares:
        if col not in table:
            table[col] = np.nan
    table["colour_source"] = np.where(table.photo_cover >= 0.5, "photo", "none")
    if colour_laz is not None:
        pts = pd.DataFrame(measure_points(crowns, info_laz, colour_laz, a))
        for col in ["pts_" + c.replace("photo_", "") if c == "photo_cover" else "pts_" + c for c in shares]:
            if col not in pts:
                pts[col] = np.nan
        table = table.merge(pts, on="tree_id", how="left")
        use = (table.photo_cover.fillna(0) < 0.5) & (table.pts_cover.fillna(0) >= a.points_cover)
        for col in shares:                                 # outside the photo: the laser-point colours instead
            src = "pts_cover" if col == "photo_cover" else "pts_" + col
            table.loc[use, col] = table.loc[use, src]
        table.loc[use, "colour_source"] = "points"
        both = table[(table.colour_source == "photo") & (table.pts_cover >= a.points_cover)]
        if len(both) >= 5:                                 # how far the laser-point colours can be trusted here
            gp, gl = both.green_frac.fillna(0).to_numpy(), both.pts_green_frac.fillna(0).to_numpy()
            r = np.corrcoef(gp, gl)[0, 1] if gp.std() > 0 and gl.std() > 0 else float("nan")
            same_dead = np.mean((gp < 0.10) == (gl < 0.10))
            same_green = np.mean((gp >= 0.60) == (gl >= 0.60))
            print(f"  photo vs laser points on {len(both)} crowns with both: median green {np.median(gp):.0%} vs "
                  f"{np.median(gl):.0%}, typical difference {np.median(np.abs(gp - gl)):.0%}, r = {r:.2f}; "
                  f"same side of 10% green {same_dead:.0%}, of 60% green {same_green:.0%}")
    keep = ["tree_id"] + shares + ["colour_source"] + [c for c in table.columns if c.startswith("pts_")]
    table = table[keep]
    out_csv = base.with_name(base.name + "_photo.csv")
    table.to_csv(out_csv, index=False)
    files = [out_csv]
    trees_csv = base.with_name(base.name + "_trees.csv")
    if trees_csv.exists():
        merged = pd.read_csv(trees_csv).merge(table, on="tree_id", how="left")
        out2 = base.with_name(base.name + "_trees_photo.csv")
        merged.to_csv(out2, index=False)
        files.append(out2)
    out_png = base.with_name(base.name + "_photo_check.png")
    if photo is not None:
        check_picture(out_png, crowns, photo, table[table.colour_source == "photo"], a, step)
    if out_png.exists():
        files.append(out_png)
    inphoto = table[table.colour_source != "none"]
    n_photo, n_pts = int((table.colour_source == "photo").sum()), int((table.colour_source == "points").sum())
    print(f"  colours for {len(inphoto)} of {len(table)} crowns: {n_photo} from the photo, {n_pts} from laser points")
    if len(inphoto):
        print(f"  median shares over those crowns: green {inphoto.green_frac.median():.0%}, "
              f"brown {inphoto.brown_frac.median():.0%}, bare {inphoto.bare_frac.median():.0%}")
    print("  -> " + ", ".join(p.name for p in files) + f"  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()