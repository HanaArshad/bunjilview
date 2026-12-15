"""Foliage condition of every tree, version 2: fixed rules on the leaf colours seen in the aerial photo.

Version 1 compared each tree with the typical tree of the same site. That cannot tell a healthy site from one
where most trees are browning (Mudgegonga: "97% healthy" while most crowns were brown), and it always flagged
about one tree in ten. Version 2 uses fixed limits instead, set on two reference sites flown with the same kind
of drone: Byron Bay (green, healthy) and Mudgegonga (brown). Their crowns do not overlap:
  green leaves   Byron Bay lowest 65%      Mudgegonga 95% of trees under 35%
  brown leaves   Byron Bay highest 3%      Mudgegonga 95% of trees over 52%

Inputs: crown_photo_colour.py must have run first (it writes <name>_trees_photo.csv with the share of green
leaves, brown leaves and bare branches in each crown, from the photo). Crown density comes from the laser scan
(canopy_density_pct, tree_info.py).

Classes (definitions: SA river red gum visual assessment manual; ACT eucalypt dieback guidance):
  dead           almost no green leaves: green < --dead-green (10%). The rest is brown leaves or bare branches.
                 (Checked by eye on 15 Dec 2026: the 5 Mudgegonga trees labelled dead had 1-9% green; the old rule
                 also needed a near-empty crown and called them all dieback. Crown density is not used for dead:
                 dead crowns can still hold dead leaves and twigs that the laser sees.)
  dieback        many brown leaves (brown >= --brown, 25%) or many bare branches (bare >= --bare, 20%)
  thinning       leaves mostly green (green >= --green, 60%) but a see-through crown: density under --thin x the usual
                 density for a tree of its height (0.6). Taller trees have naturally lower crown density (Byron Bay,
                 Mudgegonga and Collins all show it), so one fixed limit called healthy 30 m trees "thinning".
                 Usual density = 79 - 1.26 x height (m), never below 42% (median by height over the three sites).
  healthy        leaves mostly green (green >= 60%) and a normal crown
  uncertain      none of the above (e.g. a mix of green and grey, or much of the crown in shade)
  not assessed   no photo over the crown (photo_cover < 50%), under 5 m, or under --min-lit sunlit photo pixels
                 (default 1500). A crown that is mostly in shade but has enough sunlit pixels is assessed, with lower
                 confidence.
The limits come from two sites only. Check them against trees looked at by eye before trusting them. Written for
eucalypts: grey-leaved species (silvery foliage) can be counted as bare branches.

Confidence (0 to 1, high / medium / low) is lowered for: crown near the data edge, part of the crown outside the
photo, colours from laser points instead of the photo (crown_photo_colour.py --points), much shade, small crown,
or a crown very wide for its height (two trees found as one?).

Usage (from the processes folder), after tree_info.py and crown_photo_colour.py:
  python ..\\dev_new_features\\foliage_condition.py C:\\TreeProfiling\\runs\\<run>\\sat_result_merged_info.laz --site Mudgegonga
Writes next to it:
  <name>_foliage.csv           every tree with foliage_condition, foliage_reason, confidence and the photo shares
  <name>_foliage_crowns.gpkg   crown outlines with the same columns (QGIS: colour by foliage_condition)
  <name>_foliage_summary.png   map of crowns by class, green vs brown chart, counts and rules
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["healthy", "thinning", "dieback", "dead", "uncertain", "not assessed"]
COLOURS = {"healthy": "#2e9e44", "thinning": "#f0c419", "dieback": "#f07f02", "dead": "#d7301f",
           "uncertain": "#7b5ea7", "not assessed": "#9e9e9e"}


def usual_density(height):
    """Median crown density (%) of trees of this height over Byron Bay, Mudgegonga and Collins."""
    return np.maximum(79.0 - 1.26 * np.asarray(height, dtype=float), 42.0)


def classify(d: pd.DataFrame, lim) -> pd.DataFrame:
    d = d.copy()
    g, b, bare = d.green_frac, d.brown_frac, d.bare_frac
    den, shade = d.canopy_density_pct, d.shadow_frac
    lit = d.n_pixels.fillna(0) * (1 - shade.fillna(1))
    if "colour_source" in d:                              # crown_photo_colour.py: photo, laser points or none
        src = d.colour_source.fillna("none")
    else:
        src = pd.Series(np.where(d.photo_cover.fillna(0) >= 0.5, "photo", "none"), index=d.index)
    covered = src.isin(["photo", "points"])
    ok = covered & (d.height_m >= 5) & (lit >= lim.min_lit) & g.notna()
    d["usual_density_pct"] = usual_density(d.height_m).round(1)
    rel = den / d.usual_density_pct                       # crown density compared with trees of the same height
    dead = g < lim.dead_green
    dieback = (b >= lim.brown) | (bare >= lim.bare)
    green = g >= lim.green
    d["foliage_condition"] = np.select(
        [~ok, dead, dieback, green & (rel < lim.thin), green],
        ["not assessed", "dead", "dieback", "thinning", "healthy"], "uncertain")
    why = []
    for k, gi, bi, bai, di, pc, h, cs in zip(d.foliage_condition, g, b, bare, den, d.photo_cover, d.height_m, src):
        if k == "not assessed":
            if pd.isna(pc):                               # no crown outline: tree_info.py found it under another crown
                why.append("hidden under another crown")
            else:
                why.append("outside the photo" if cs == "none" else ("under 5 m" if h < 5 else "too few sunlit pixels"))
        else:
            why.append(f"green {gi:.0%}, brown {bi:.0%}, bare {bai:.0%}"
                       + (" (from laser-point colours)" if cs == "points" else "")
                       + f", crown density {di:.0f}% (usual for its height {usual_density(h):.0f}%)")
    d["foliage_reason"] = why
    conf = np.ones(len(d))
    notes = [[] for _ in range(len(d))]
    rules = [
        (d.qc_flag.astype(str).str.contains("edge"), 0.3, "near data edge"),
        ((src == "photo") & (d.photo_cover.fillna(0) < 0.8), 0.2, "part of the crown outside the photo"),
        (src == "points", 0.2, "colours from laser points (coarser than the photo)"),
        (shade.fillna(0) >= 0.4, 0.2, "much of the crown in shade"),
        (shade.fillna(0) >= 0.7, 0.2, "most of the crown in shade"),
        (d.crown_area_m2 < 8, 0.2, "small crown"),
        (d.crown_diam_m > 1.2 * d.height_m, 0.2, "very wide for its height (two trees?)"),
    ]
    for mask, cost, text in rules:
        m = mask.fillna(False).to_numpy()
        conf[m] -= cost
        for i in np.flatnonzero(m):
            notes[i].append(text)
    conf = np.clip(conf, 0, 1)
    conf[(d.foliage_condition == "not assessed").to_numpy()] = 0
    d["confidence"] = conf.round(2)
    d["confidence_level"] = np.where(conf >= 0.8, "high", np.where(conf >= 0.5, "medium", "low"))
    d["confidence_notes"] = ["; ".join(n) for n in notes]
    return d


def true_colour_view(colour_laz: Path, bounds, res=0.12, max_points=6_000_000):
    """Top view of the point colours (highest point per cell), gently stretched for display only."""
    import laspy
    L = laspy.read(str(colour_laz))
    x, y, z = np.asarray(L.x), np.asarray(L.y), np.asarray(L.z)
    rgb = np.c_[np.asarray(L.red), np.asarray(L.green), np.asarray(L.blue)].astype(float)
    if len(x) > max_points:
        sel = np.random.default_rng(0).choice(len(x), max_points, replace=False)
        x, y, z, rgb = x[sel], y[sel], z[sel], rgb[sel]
    x0, y0, x1, y1 = bounds
    nx, ny = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    ix = np.clip(((x - x0) / res).astype(int), 0, nx - 1)
    iy = np.clip(((y1 - y) / res).astype(int), 0, ny - 1)
    coloured = rgb.sum(1) > 0.03 * rgb.max()             # points the camera did not colour are black: skip
    x, y, z, rgb, ix, iy = x[coloured], y[coloured], z[coloured], rgb[coloured], ix[coloured], iy[coloured]
    o = np.argsort(z)
    img = np.full((ny * nx, 3), np.nan)
    img[(iy * nx + ix)[o]] = rgb[o]
    img = img.reshape(ny, nx, 3)
    ok = np.isfinite(img[..., 0])
    from scipy import ndimage as ndi                     # fill small gaps from the nearest cell (display only)
    dist, (ri, ci) = ndi.distance_transform_edt(~ok, return_indices=True)
    fill = ~ok & (dist <= 3)
    img[fill] = img[ri[fill], ci[fill]]
    ok = ok | fill
    lo, hi = np.nanpercentile(img[ok], 1, axis=0), np.nanpercentile(img[ok], 99, axis=0)
    img = np.clip((img - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    img[~ok] = 0.15
    return img, [x0, x1, y0, y1]




def summary_figure(path: Path, crowns, d: pd.DataFrame, colour_laz, site: str, source: str, lim) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], height_ratios=[1, 1.05], wspace=0.08, hspace=0.3)
    ax = fig.add_subplot(gs[:, 0])
    b = crowns.total_bounds
    pad = 2
    if colour_laz is not None and Path(colour_laz).exists():
        img, ext = true_colour_view(Path(colour_laz), (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad))
        ax.imshow(img, extent=ext, interpolation="nearest")
    for k in CLASSES:
        part = crowns[crowns.foliage_condition == k]
        if len(part):
            part.boundary.plot(ax=ax, color=COLOURS[k], linewidth=0.5 if k == "not assessed" else 1.3)
    ax.set_xlim(b[0] - pad, b[2] + pad)
    ax.set_ylim(b[1] - pad, b[3] + pad)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(""), ax.set_ylabel("")
    ax.set_title(f"{site}: crown outlines coloured by foliage condition", fontsize=14, loc="left")
    w = b[2] - b[0]
    sb = 50 if w > 300 else (20 if w > 60 else 10)
    ax.plot([b[0] + 3, b[0] + 3 + sb], [b[1] + 3] * 2, color="white", lw=4)
    ax.text(b[0] + 3 + sb / 2, b[1] + 0.015 * (b[3] - b[1]) + 4, f"{sb} m", color="white", ha="center",
            fontsize=11, weight="bold")
    counts = d.foliage_condition.value_counts()
    ax.legend(handles=[Patch(edgecolor=COLOURS[k], facecolor="none", lw=2, label=f"{k} ({counts.get(k, 0)})")
                       for k in CLASSES], loc="upper right", fontsize=10.5, framealpha=0.85)

    a2 = fig.add_subplot(gs[0, 1])
    assessed = d[d.foliage_condition != "not assessed"]
    for k in CLASSES[:5]:
        p = assessed[assessed.foliage_condition == k]
        if len(p):
            a2.scatter(p.green_frac * 100, p.brown_frac * 100, s=14, color=COLOURS[k], label=k, alpha=0.85,
                       edgecolors="none")
    a2.axvline(lim.green * 100, color="#2e9e44", lw=0.8, ls="--")
    a2.axhline(lim.brown * 100, color="#f07f02", lw=0.8, ls="--")
    a2.set_xlim(0, 100), a2.set_ylim(0, 100)
    a2.set_xlabel("green leaves in the crown (%)")
    a2.set_ylabel("brown leaves in the crown (%)")
    a2.set_title("Each dot is a tree (from the aerial photo)", fontsize=11, loc="left")
    a2.legend(fontsize=9, loc="upper right")

    a3 = fig.add_subplot(gs[1, 1])
    a3.axis("off")
    n_ass = len(assessed)
    reasons = d[d.foliage_condition == "not assessed"].foliage_reason.value_counts()
    lines = [f"Trees found: {len(d)}   assessed: {n_ass}",
             *(f"   {k}: {counts.get(k, 0)} ({100 * counts.get(k, 0) / max(n_ass, 1):.0f}% of assessed)"
               for k in CLASSES[:5]),
             f"   not assessed: {counts.get('not assessed', 0)}  ("
             + ", ".join(f"{v} {k}" for k, v in reasons.items()) + ")",
             "Confidence of assessed trees: " + ", ".join(
                 f"{lvl} {int((assessed.confidence_level == lvl).sum())}" for lvl in ("high", "medium", "low")),
             "",
             "Rules (fixed, from the aerial photo + laser scan)",
             f"  dead: green < {lim.dead_green:.0%}",
             f"  dieback: brown >= {lim.brown:.0%} or bare branches >= {lim.bare:.0%}",
             f"  thinning: green >= {lim.green:.0%} but density < {lim.thin:.0%} of usual for its height",
             f"  healthy: green >= {lim.green:.0%} and a normal crown",
             "",
             "Limits set on Byron Bay, Mudgegonga and Collins;",
             "not yet checked tree by tree. Tree outlines: " + source + "."]
    a3.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=10.5, family="DejaVu Sans")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("info_laz", help="the _info.laz written by tree_info.py (crown_photo_colour.py must have run)")
    ap.add_argument("--site", help="site name for the summary (default: from tree_uid)")
    ap.add_argument("--source", default="", help="what found the trees, shown on the summary")
    ap.add_argument("--green", type=float, default=0.60, help="green share for healthy / thinning (default 0.60)")
    ap.add_argument("--brown", type=float, default=0.25, help="brown share for dieback (default 0.25)")
    ap.add_argument("--bare", type=float, default=0.20, help="bare-branch share for dieback (default 0.20)")
    ap.add_argument("--thin", type=float, default=0.6,
                    help="thinning when density is under this share of the usual density for the height (default 0.6)")
    ap.add_argument("--dead-green", type=float, default=0.10, help="green share below which a tree is dead (default 0.10)")
    ap.add_argument("--min-lit", type=float, default=1500, help="sunlit photo pixels needed to judge a crown (default 1500)")
    a = ap.parse_args(argv)
    t0 = time.time()
    info = Path(a.info_laz).resolve()
    if not info.stem.endswith("_info"):
        raise SystemExit("Give the _info.laz written by tree_info.py")
    base = info.with_name(info.stem[:-len("_info")])
    trees_photo = base.with_name(base.name + "_trees_photo.csv")
    crowns_shp = base.with_name(base.name + "_crowns.shp")
    for p in (trees_photo, crowns_shp):
        if not p.exists():
            raise SystemExit(f"Not found: {p}" + ("  (run crown_photo_colour.py first)" if p == trees_photo else ""))
    colour_laz = next((p for p in (base.with_suffix(".laz"), base.with_suffix(".las")) if p.exists()), None)

    d = classify(pd.read_csv(trees_photo), a)
    site = a.site or str(d.tree_uid.iloc[0]).split("_TREE")[0]
    source = a.source or ("SegmentAnyTree (app)" if base.name.startswith("sat_result") else base.parent.name)
    out_csv = base.with_name(base.name + "_foliage.csv")
    d.to_csv(out_csv, index=False, float_format="%.4f")

    import geopandas as gpd
    crowns = gpd.read_file(crowns_shp)
    keep = ["tree_id", "foliage_condition", "foliage_reason", "confidence", "confidence_level", "confidence_notes",
            "green_frac", "brown_frac", "bare_frac", "canopy_density_pct", "usual_density_pct", "height_m"]
    crowns = crowns[["tree_uid", "tree_id", "geometry"]].merge(d[keep], on="tree_id", how="left")
    out_gpkg = base.with_name(base.name + "_foliage_crowns.gpkg")
    crowns.to_file(out_gpkg, driver="GPKG")
    out_png = base.with_name(base.name + "_foliage_summary.png")
    summary_figure(out_png, crowns, d, colour_laz, site, source, a)

    counts = d.foliage_condition.value_counts()
    n_ass = int((d.foliage_condition != "not assessed").sum())
    print(f"Foliage condition (fixed rules): {len(d)} trees, {n_ass} assessed")
    for k in CLASSES:
        print(f"  {k:14s} {counts.get(k, 0):5d}")
    why = d[d.foliage_condition == "not assessed"].foliage_reason.value_counts()
    if len(why):
        print("  not assessed because: " + ", ".join(f"{k} {v}" for k, v in why.items()))
    print("  -> " + ", ".join(p.name for p in (out_csv, out_gpkg, out_png)) + f"  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()