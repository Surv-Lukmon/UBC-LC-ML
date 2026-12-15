#!/usr/bin/env python3
"""
Step 1: Spatial QA Audit & Block-Stratified Balancing
Point Grey / UBC Land Cover Classification (CPSC 540)

Reads Samples_Master.gpkg (leaving it completely untouched), runs full spatial
and attribute QA checks, and generates:
  1. Samples_Balanced_1400.gpkg & .csv  (exact 140 Train / 30 Val / 30 Test per class)
  2. Samples_Valid_All.gpkg & .csv      (all non-excluded valid points, for Phase 1 imbalance analysis)
  3. qa_audit_report.txt                (full audit log for reproducibility)

Usage (Windows or macOS, inside the `ubc-landcover-ml` conda env):
    python 01_audit_and_balance_samples.py --input "PATH/TO/Samples_Master.gpkg"

Optional flags:
    --grid "PATH/TO/Point_Grey_Grid_500m_500m.gpkg"   (extra polygon containment check)
    --output-dir "PATH/TO/OUTPUT_FOLDER"              (defaults to input file's folder)
    --seed 42
    --min-dist 10.0                                   (threshold in meters for close-pair audit)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree


CANONICAL_CLASSES = {
    1: "Road",
    2: "Built / Paved",
    3: "Open Marine Water",
    4: "Deciduous",
    5: "Coniferous",
    6: "Managed Turf / Cropland",
    7: "Coastal Bluff / Sandy Shoreline",
}

SPLIT_TARGETS = {
    "train": 140,
    "val": 30,
    "test": 30,
}

EXPECTED_EPSG = 32610
MIN_GUARD_BAND_M = 50.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Samples_Master.gpkg and generate balanced 1,400-point dataset."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to Samples_Master.gpkg",
    )
    parser.add_argument(
        "--grid",
        default=None,
        help="Optional path to buffered Point_Grey_Grid_500m_500m.gpkg for containment verification",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder (defaults to the same folder as --input)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible block-stratified downsampling (default: 42)",
    )
    parser.add_argument(
        "--min-dist",
        type=float,
        default=10.0,
        help="Distance threshold in meters to flag close pairs / double-clicks (default: 10.0)",
    )
    return parser.parse_args()


def block_stratified_downsample(
    df: pd.DataFrame,
    target_n: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Select exactly `target_n` rows via round-robin sampling across distinct blocks
    (maximizing spatial coverage across the AOI while remaining strictly reproducible).
    """
    if len(df) < target_n:
        raise ValueError(
            f"Not enough samples to reach target {target_n}: only {len(df)} available."
        )
    if len(df) == target_n:
        return df.copy()

    # Group indices by block_id (sorted first for determinism, then shuffled)
    block_groups: dict[int, list[int]] = {}
    for bid in sorted(df["block_id"].unique()):
        sub = df.index[df["block_id"] == bid].to_numpy().copy()
        rng.shuffle(sub)
        block_groups[int(bid)] = sub.tolist()

    block_ids = list(block_groups.keys())
    rng.shuffle(block_ids)

    selected: list[int] = []
    while len(selected) < target_n:
        progressed = False
        for bid in block_ids:
            if block_groups[bid]:
                selected.append(block_groups[bid].pop())
                progressed = True
                if len(selected) == target_n:
                    break
        if not progressed:
            break

    assert len(selected) == target_n
    return df.loc[selected].copy()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input).expanduser().resolve()
    if not in_path.exists():
        sys.exit(f"ERROR: Input file not found: {in_path}")

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else in_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("=" * 78)
    log("POINT GREY / UBC LAND COVER ML — STEP 1: SPATIAL QA AUDIT & BALANCING")
    log("=" * 78)
    log(f"Input file : {in_path}")
    log(f"Output dir : {out_dir}")
    log(f"Random seed: {args.seed}")
    log()

    gdf = gpd.read_file(in_path)
    log(f"Total rows loaded: {len(gdf)}")
    log(f"CRS              : {gdf.crs}")

    if gdf.crs is None or gdf.crs.to_epsg() != EXPECTED_EPSG:
        log(f"WARNING: Expected EPSG:{EXPECTED_EPSG}, found {gdf.crs}. Reprojecting to EPSG:{EXPECTED_EPSG}...")
        gdf = gdf.to_crs(epsg=EXPECTED_EPSG)

    
    # 1. Schema & Attribute Sanity Check
    required_cols = {"block_id", "split", "class_id", "phase"}
    missing = required_cols - set(gdf.columns)
    if missing:
        sys.exit(f"ERROR: Missing required columns in input file: {sorted(missing)}")

    # Standardize types & clean strings
    gdf["split"] = gdf["split"].astype(str).str.strip().str.lower()
    gdf["phase"] = gdf["phase"].astype(str).str.strip().str.lower()
    gdf["class_id"] = pd.to_numeric(gdf["class_id"], errors="coerce")
    gdf["block_id"] = pd.to_numeric(gdf["block_id"], errors="coerce")

    null_cid = int(gdf["class_id"].isna().sum())
    null_bid = int(gdf["block_id"].isna().sum())
    invalid_split = int((~gdf["split"].isin(["train", "val", "test"])).sum())
    empty_geom = int((gdf.geometry.isna() | gdf.geometry.is_empty).sum())

    log("\n--- CHECK 1: SCHEMA & COMPLETENESS ---")
    log(f"Missing class_id    : {null_cid}")
    log(f"Missing block_id    : {null_bid}")
    log(f"Invalid split values: {invalid_split}")
    log(f"Empty geometries    : {empty_geom}")
    assert null_cid == 0 and null_bid == 0 and invalid_split == 0 and empty_geom == 0, (
        "Schema check failed! Fix NULL/invalid values in QGIS before proceeding."
    )

    gdf["class_id"] = gdf["class_id"].astype(int)
    gdf["block_id"] = gdf["block_id"].astype(int)

    # Canonical class_name mapping
    all_names = {0: "Excluded", **CANONICAL_CLASSES}
    gdf["class_name"] = gdf["class_id"].map(all_names)

    # Add metric UTM coordinates and WGS84 lon/lat
    gdf["x_utm"] = gdf.geometry.x.round(3)
    gdf["y_utm"] = gdf.geometry.y.round(3)
    gdf_wgs84 = gdf.to_crs(epsg=4326)
    gdf["lon"] = gdf_wgs84.geometry.x.round(7)
    gdf["lat"] = gdf_wgs84.geometry.y.round(7)

    excluded = gdf[gdf["class_id"] == 0].copy()
    valid = gdf[gdf["class_id"].isin(CANONICAL_CLASSES.keys())].copy().reset_index(drop=True)
    valid["sample_uid"] = np.arange(1, len(valid) + 1)

    log(f"Excluded (class 0)  : {len(excluded)}")
    log(f"Valid (classes 1-7) : {len(valid)}")

    
    # 2. Optional Polygon Containment Check
    
    if args.grid:
        grid_path = Path(args.grid).expanduser().resolve()
        log(f"\n--- CHECK 2: BUFFERED GRID CONTAINMENT ({grid_path.name}) ---")
        grid = gpd.read_file(grid_path)
        if grid.crs.to_epsg() != EXPECTED_EPSG:
            grid = grid.to_crs(epsg=EXPECTED_EPSG)
        joined = gpd.sjoin(
            valid[["sample_uid", "block_id", "split", "geometry"]],
            grid[["block_id", "split", "geometry"]],
            how="left",
            predicate="within",
            lsuffix="pt",
            rsuffix="grid",
        )
        outside = int(joined["block_id_grid"].isna().sum())
        mismatch_bid = int((joined["block_id_pt"] != joined["block_id_grid"]).sum())
        mismatch_sp = int((joined["split_pt"] != joined["split_grid"].astype(str).str.strip().str.lower()).sum())
        log(f"Points outside buffered blocks : {outside}")
        log(f"block_id mismatches vs grid    : {mismatch_bid}")
        log(f"split mismatches vs grid       : {mismatch_sp}")
        assert outside == 0 and mismatch_bid == 0 and mismatch_sp == 0, "Grid containment check failed!"
        log("PASSED: 100% of valid points lie strictly inside their matching buffered blocks.")

    
    # 3. Spatial Block Independence (Zero Leakage Check)

    log("\n--- CHECK 3: ZERO CROSS-SPLIT BLOCK OVERLAP ---")
    split_blocks = {
        sp: set(valid.loc[valid["split"] == sp, "block_id"].unique())
        for sp in ["train", "val", "test"]
    }
    ov_tv = split_blocks["train"] & split_blocks["val"]
    ov_tt = split_blocks["train"] & split_blocks["test"]
    ov_vt = split_blocks["val"] & split_blocks["test"]
    log(f"Unique blocks used -> train: {len(split_blocks['train'])}, val: {len(split_blocks['val'])}, test: {len(split_blocks['test'])}")
    log(f"Overlap train ∩ val  : {len(ov_tv)}")
    log(f"Overlap train ∩ test : {len(ov_tt)}")
    log(f"Overlap val   ∩ test : {len(ov_vt)}")
    assert len(ov_tv) == 0 and len(ov_tt) == 0 and len(ov_vt) == 0, "Spatial leakage detected: shared block_id!"
    log("PASSED: Zero block overlap across train / val / test.")

    
    # 4. Minimum Cross-Split Euclidean Distance (>= 50 m Guard Band)
    
    log("\n--- CHECK 4: MINIMUM CROSS-SPLIT DISTANCE (50 m GUARD BAND) ---")
    coords_by_split = {
        sp: valid.loc[valid["split"] == sp, ["x_utm", "y_utm"]].to_numpy()
        for sp in ["train", "val", "test"]
    }
    min_cross_overall = np.inf
    for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        tree = cKDTree(coords_by_split[s2])
        dists, _ = tree.query(coords_by_split[s1], k=1)
        dmin = float(np.min(dists))
        min_cross_overall = min(min_cross_overall, dmin)
        status = "PASS" if dmin >= MIN_GUARD_BAND_M - 1e-3 else "WARNING (< 50 m!)"
        log(f"Min distance {s1:<5} <-> {s2:<4} : {dmin:7.2f} m  [{status}]")
    assert min_cross_overall >= MIN_GUARD_BAND_M - 0.1, (
        f"Cross-split guard band violated: {min_cross_overall:.2f} m < {MIN_GUARD_BAND_M} m"
    )
    log("PASSED: >= 50 m physical separation verified between all splits.")

    
    # 5. Within-Split Close-Pair / Double-Click Audit
    
    log(f"\n--- CHECK 5: WITHIN-SPLIT SPACING & DOUBLE-CLICK AUDIT (< {args.min_dist:.1f} m) ---")
    all_coords = valid[["x_utm", "y_utm"]].to_numpy()
    tree_all = cKDTree(all_coords)
    pairs = sorted(tree_all.query_pairs(r=args.min_dist))
    log(f"Total valid pairs closer than {args.min_dist:.1f} m: {len(pairs)}")
    if pairs:
        log("Close pairs detected (review if any are accidental double-clicks):")
        for i, j in pairs[:30]:
            d = float(np.linalg.norm(all_coords[i] - all_coords[j]))
            r1, r2 = valid.iloc[i], valid.iloc[j]
            log(
                f"  dist={d:5.2f} m | blk={r1['block_id']} ({r1['split']}) | "
                f"pt1(id={r1.get('id', r1['sample_uid'])}, {r1['class_name']}, {r1['phase']}) <-> "
                f"pt2(id={r2.get('id', r2['sample_uid'])}, {r2['class_name']}, {r2['phase']})"
            )
        if len(pairs) > 30:
            log(f"  ... ({len(pairs) - 30} more pairs omitted)")
    else:
        log(f"PASSED: Zero accidental double-clicks (< {args.min_dist:.1f} m)!")

    # Per-class nearest-neighbor summary (within same class)
    log("\nPer-class within-class nearest-neighbor distance (all valid points):")
    log(f"{'ID':<3} {'Class':<24} {'N':>5} {'Min(m)':>8} {'P10(m)':>8} {'Median(m)':>10}")
    log("-" * 64)
    for cid, cname in CANONICAL_CLASSES.items():
        sub_xy = valid.loc[valid["class_id"] == cid, ["x_utm", "y_utm"]].to_numpy()
        t = cKDTree(sub_xy)
        d2, _ = t.query(sub_xy, k=2)
        nn = d2[:, 1]
        log(f"{cid:<3} {cname:<24} {len(sub_xy):>5} {np.min(nn):>8.1f} {np.percentile(nn, 10):>8.1f} {np.median(nn):>10.1f}")

    
    # 6. Phase 1 Unbiased Landscape Proportions (Audit Summary)
    
    log("\n--- PHASE 1 UNBIASED LANDSCAPE COMPOSITION (NATURAL IMBALANCE) ---")
    p1_valid = valid[valid["phase"] == "phase1"]
    log(f"Total valid Phase 1 points: {len(p1_valid)}")
    for cid, cname in CANONICAL_CLASSES.items():
        n_p1 = int((p1_valid["class_id"] == cid).sum())
        pct = 100.0 * n_p1 / len(p1_valid) if len(p1_valid) else 0.0
        log(f"  {cid}. {cname:<24}: {n_p1:>4} ({pct:5.2f}%)")

    
    # 7. Block-Stratified Downsampling to Exact 140 / 30 / 30 (N = 1,400)
    
    log("\n--- STEP 7: BLOCK-STRATIFIED BALANCING (140 / 30 / 30 = 1,400) ---")
    rng = np.random.default_rng(args.seed)
    balanced_parts = []

    log(f"{'ID':<3} {'Class':<24} {'Avail (Tr/Va/Te)':>18} | {'Final (Tr/Va/Te)':>16} | {'Blocks Used':>11}")
    log("-" * 82)
    for cid, cname in CANONICAL_CLASSES.items():
        av_counts = []
        fn_counts = []
        cls_blocks = set()
        for sp in ["train", "val", "test"]:
            sub = valid[(valid["class_id"] == cid) & (valid["split"] == sp)]
            av_counts.append(len(sub))
            sampled = block_stratified_downsample(sub, SPLIT_TARGETS[sp], rng)
            fn_counts.append(len(sampled))
            cls_blocks.update(sampled["block_id"].unique().tolist())
            balanced_parts.append(sampled)
        log(
            f"{cid:<3} {cname:<24} "
            f"{av_counts[0]:>4}/{av_counts[1]:>3}/{av_counts[2]:>3}        | "
            f"{fn_counts[0]:>4}/{fn_counts[1]:>3}/{fn_counts[2]:>3}      | "
            f"{len(cls_blocks):>11}"
        )

    balanced = pd.concat(balanced_parts, ignore_index=True)
    balanced = gpd.GeoDataFrame(balanced, geometry="geometry", crs=valid.crs)
    balanced = balanced.sort_values(["split", "class_id", "block_id", "sample_uid"]).reset_index(drop=True)

    # Final verification on balanced dataset
    assert len(balanced) == 1400, f"Expected 1400 rows, got {len(balanced)}"
    ct = pd.crosstab(balanced["class_id"], balanced["split"])
    assert (ct["train"] == 140).all() and (ct["val"] == 30).all() and (ct["test"] == 30).all()

    # Cross-split min distance on balanced set
    b_coords = {
        sp: balanced.loc[balanced["split"] == sp, ["x_utm", "y_utm"]].to_numpy()
        for sp in ["train", "val", "test"]
    }
    b_min_cross = min(
        float(np.min(cKDTree(b_coords[s2]).query(b_coords[s1], k=1)[0]))
        for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]
    )
    log("-" * 82)
    log(f"Balanced dataset size        : {len(balanced)} (Train=980, Val=210, Test=210)")
    log(f"Balanced min cross-split dist: {b_min_cross:.2f} m (>= 50 m verified)")

    
    # 8. Save Outputs
    
    export_cols = [
        "sample_uid",
        "block_id",
        "split",
        "class_id",
        "class_name",
        "phase",
        "x_utm",
        "y_utm",
        "lon",
        "lat",
    ]
    if "id" in balanced.columns:
        export_cols.insert(1, "id")

    bal_gpkg = out_dir / "Samples_Balanced_1400.gpkg"
    bal_csv = out_dir / "Samples_Balanced_1400.csv"
    all_gpkg = out_dir / "Samples_Valid_All.gpkg"
    all_csv = out_dir / "Samples_Valid_All.csv"
    rep_txt = out_dir / "qa_audit_report.txt"

    balanced[export_cols + ["geometry"]].to_file(bal_gpkg, driver="GPKG")
    balanced[export_cols].to_csv(bal_csv, index=False)

    valid[export_cols + ["geometry"]].to_file(all_gpkg, driver="GPKG")
    valid[export_cols].to_csv(all_csv, index=False)

    log("\n--- SAVED OUTPUTS ---")
    log(f"1. {bal_gpkg}")
    log(f"2. {bal_csv}")
    log(f"3. {all_gpkg}")
    log(f"4. {all_csv}")
    log(f"5. {rep_txt}")
    log("=" * 78)

    rep_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
