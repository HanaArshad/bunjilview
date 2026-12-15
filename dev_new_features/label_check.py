"""Check the foliage rules against your own eye, fast.

Step 1  sheet  makes one picture per site: a numbered close-up of each tree to check, from the photo.
               The script's answer is NOT shown, so it does not sway you.
Step 2  you    open the checklist .csv in Excel and type a letter in "your_label" for each tree:
                 H = healthy   T = thinning   D = dieback   X = dead   ? = can't tell
Step 3  score  compares your letters with the script's classes: % agreement and where they differ.

Usage (from the processes folder):
  python ..\\dev_new_features\\label_check.py sheet <checklist.csv> --site "Byron Bay" --crowns <..._crowns.shp> --photo <dom.tif>
  python ..\\dev_new_features\\label_check.py score <checklist.csv>
     optional for score: --foliage "Byron Bay=<run>\\sat_result_merged_foliage.csv" (repeat per site)
     to compare with the latest rules (and their confidence) instead of the classes saved in the checklist.

Nothing is written next to the original data: the sheet goes next to the checklist.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

LETTERS = {"H": "healthy", "T": "thinning", "D": "dieback", "X": "dead", "?": "can't tell"}


def cmd_sheet(a) -> None:
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import rasterio
    from crown_photo_colour import pixel_size_m, read_crown

    check = pd.read_csv(a.checklist)
    rows = check[check.site.str.lower() == a.site.lower()].reset_index()
    if rows.empty:
        raise SystemExit(f"No trees for site '{a.site}' in {Path(a.checklist).name}. Sites: "
                         + ", ".join(sorted(check.site.unique())))
    crowns = gpd.read_file(a.crowns)
    n = len(rows)
    cols = min(5, n)
    rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(3.6 * cols, 3.9 * rws), squeeze=False)
    with rasterio.open(a.photo) as src:
        px = pixel_size_m(src)
        step = max(1, int(round(a.res / px)))
        c = crowns.to_crs(src.crs) if src.crs and crowns.crs and crowns.crs != src.crs else crowns
        geoms = dict(zip(c.tree_id.astype(int), c.geometry))
        pad = int(round(a.pad / px))
        for i, r in rows.iterrows():
            ax = axs[i // cols, i % cols]
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"tree {int(r.tree_id)}   ({r.height_m:.0f} m tall)", fontsize=11)
            g = geoms.get(int(r.tree_id))
            got = read_crown(src, g, step, pad_px=pad) if g is not None and not g.is_empty else None
            if got is None:
                ax.text(0.5, 0.5, "not in photo", ha="center", va="center", transform=ax.transAxes)
                continue
            rgb, inside, valid = got
            ax.imshow(np.clip(rgb, 0, 1))
            ax.contour(inside, levels=[0.5], colors="yellow", linewidths=1.2)
        for j in range(n, rws * cols):
            axs[j // cols, j % cols].axis("off")
    fig.suptitle(f"{rows.site.iloc[0]}: what do you see inside the yellow outline?   "
                 "H healthy  T thinning  D dieback  X dead  ? can't tell", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(a.checklist).with_name(f"label_sheet_{a.site.replace(' ', '_')}.png")
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"  {n} trees -> {out}")
    print("  In the checklist, find each tree_id and type your letter in your_label.")


def cmd_score(a) -> None:
    import pandas as pd
    check = pd.read_csv(a.checklist, dtype={"your_label": str})
    lab = check.your_label.fillna("").str.strip().str.upper().str[:1]
    bad = sorted(set(lab[(lab != "") & ~lab.isin(LETTERS)]))
    if bad:
        raise SystemExit(f"Unknown letters in your_label: {bad}. Use H, T, D, X or ?")
    check["you"] = lab.map(LETTERS)
    check["script"] = check.foliage_condition
    check["confidence_level"] = pd.Series([None] * len(check), dtype=object)
    for spec in a.foliage or []:
        site, _, path = spec.partition("=")
        f = pd.read_csv(path)[["tree_id", "foliage_condition", "confidence_level"]]
        m = check.site.str.lower() == site.strip().lower()
        if not m.any():
            raise SystemExit(f"--foliage: no site '{site}' in the checklist")
        new = check.loc[m, ["tree_id"]].merge(f, on="tree_id", how="left")
        check.loc[m, "script"] = new.foliage_condition.astype(object).values
        check.loc[m, "confidence_level"] = new.confidence_level.astype(object).values
    done = check[check.you.notna()]
    sure = done[done.you != "can't tell"]
    print(f"Labelled {len(done)} of {len(check)} trees; {len(done) - len(sure)} 'can't tell' left out.")
    if sure.empty:
        return
    sure = sure.assign(agree=sure.you == sure.script)
    print(f"\nAgreement: {sure.agree.sum()} of {len(sure)} = {sure.agree.mean():.0%}\n")
    print("By site:")
    for s, g in sure.groupby("site"):
        print(f"  {s:<14} {g.agree.sum()} of {len(g)} ({g.agree.mean():.0%})")
    if sure.confidence_level.notna().any():
        print("\nBy the script's confidence (high should agree more often than low):")
        for lvl in ["high", "medium", "low"]:
            g = sure[sure.confidence_level == lvl]
            if len(g):
                print(f"  {lvl:<7} {g.agree.sum()} of {len(g)} ({g.agree.mean():.0%})")
    print("\nYou (rows) vs script (columns):")
    print(pd.crosstab(sure.you, sure.script.fillna("missing")).to_string())
    diff = sure[~sure.agree]
    if len(diff):
        print("\nWhere you differ:")
        for _, r in diff.iterrows():
            print(f"  {r.site:<12} tree {int(r.tree_id):>5}: you {r.you:<9} script {r.script}")
    out = Path(a.checklist).with_name(Path(a.checklist).stem + "_scored.csv")
    check.drop(columns=["you"]).assign(script_now=check.script).drop(columns=["script"]).to_csv(out, index=False)
    print(f"\n-> {out.name}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet", help="picture of the trees to check for one site")
    s.add_argument("checklist")
    s.add_argument("--site", required=True)
    s.add_argument("--crowns", required=True, help="the run's sat_result_merged_crowns.shp")
    s.add_argument("--photo", required=True, help="the site's photo .tif")
    s.add_argument("--res", type=float, default=0.02, help="pixel size to read, metres (default 0.02)")
    s.add_argument("--pad", type=float, default=3.0, help="metres of ground shown around the crown (default 3)")
    c = sub.add_parser("score", help="compare your_label with the script")
    c.add_argument("checklist")
    c.add_argument("--foliage", action="append", help='"Site=path to _foliage.csv" (repeatable)')
    a = ap.parse_args(argv)
    for p in [a.checklist] + ([a.crowns, a.photo] if a.cmd == "sheet" else []):
        if not Path(p).exists():
            raise SystemExit(f"Not found: {p}")
    cmd_sheet(a) if a.cmd == "sheet" else cmd_score(a)


if __name__ == "__main__":
    main()