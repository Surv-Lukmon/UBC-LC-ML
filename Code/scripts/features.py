"""
features.py
GLCM texture computation and point feature extraction for Sentinel-2 and PlanetScope.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter


# Four symmetric neighbor offsets (0, 45, 90, 135 deg)
_GLCM_OFFSETS = [(0, 1), (1, 1), (1, 0), (1, -1)]


def quantize_band(band_2d: np.ndarray, levels: int = 32) -> np.ndarray:
    """Stretch a reflectance band (2nd-98th pct) into discrete gray levels."""
    valid = band_2d[np.isfinite(band_2d)]
    if valid.size == 0:
        return np.zeros_like(band_2d, dtype=np.float32)
    p2, p98 = np.percentile(valid, [2.0, 98.0])
    denom = max(float(p98 - p2), 1e-6)
    scaled = np.clip((band_2d - p2) / denom, 0.0, 1.0)
    q = np.floor(scaled * (levels - 1) + 0.5)
    return np.where(np.isfinite(band_2d), q, 0.0).astype(np.float32)


def compute_glcm_textures(
    band_2d: np.ndarray,
    window_size: int = 3,
    levels: int = 32,
    prefix: str = "GLCM",
) -> dict[str, np.ndarray]:
    """Compute 4-direction Haralick GLCM textures (contrast, dissimilarity, homogeneity, std, correlation)."""
    q = quantize_band(band_2d, levels=levels)
    h, w = q.shape

    acc_con = np.zeros((h, w), dtype=np.float32)
    acc_dis = np.zeros((h, w), dtype=np.float32)
    acc_hom = np.zeros((h, w), dtype=np.float32)
    acc_cor = np.zeros((h, w), dtype=np.float32)

    mu = uniform_filter(q, size=window_size, mode="nearest")
    mu2 = uniform_filter(q * q, size=window_size, mode="nearest")
    var = np.maximum(mu2 - mu * mu, 0.0)
    std = np.sqrt(var)

    for dr, dc in _GLCM_OFFSETS:
        pad_r = (max(dr, 0), max(-dr, 0))
        pad_c = (max(dc, 0), max(-dc, 0))
        padded = np.pad(q, (pad_r, pad_c), mode="edge")
        r0, c0 = max(-dr, 0), max(-dc, 0)
        q_shift = padded[r0 : r0 + h, c0 : c0 + w]

        diff = q - q_shift
        diff2 = diff * diff

        acc_con += uniform_filter(diff2, size=window_size, mode="nearest")
        acc_dis += uniform_filter(np.abs(diff), size=window_size, mode="nearest")
        acc_hom += uniform_filter(1.0 / (1.0 + diff2), size=window_size, mode="nearest")

        mu_s = uniform_filter(q_shift, size=window_size, mode="nearest")
        var_s = np.maximum(
            uniform_filter(q_shift * q_shift, size=window_size, mode="nearest") - mu_s * mu_s,
            0.0,
        )
        cov = uniform_filter(q * q_shift, size=window_size, mode="nearest") - mu * mu_s
        acc_cor += np.clip(cov / (np.sqrt(var * var_s) + 1e-6), -1.0, 1.0)

    n_dir = float(len(_GLCM_OFFSETS))
    return {
        f"{prefix}_Contrast":      (acc_con / n_dir).astype(np.float32),
        f"{prefix}_Dissimilarity": (acc_dis / n_dir).astype(np.float32),
        f"{prefix}_Homogeneity":   (acc_hom / n_dir).astype(np.float32),
        f"{prefix}_Std":           std.astype(np.float32),
        f"{prefix}_Correlation":   (acc_cor / n_dir).astype(np.float32),
    }


def build_s2_feature_stack(
    s2_tif_path: str | Path,
    glcm_window: int = 3,
    glcm_levels: int = 32,
) -> tuple[np.ndarray, list[str], dict]:
    """Load the 17-band Sentinel-2 GeoTIFF and append 10 GLCM texture bands."""
    s2_tif_path = Path(s2_tif_path)
    default_names = [
        "B2", "B3", "B4", "B8",
        "B5", "B6", "B7", "B8A", "B11", "B12",
        "NDVI", "NDWI", "MNDWI", "NDBI", "NDRE1", "BSI", "EVI",
    ]

    with rasterio.open(s2_tif_path) as src:
        data = src.read().astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata
        descs = [d for d in src.descriptions if d]
        band_names = descs if len(descs) == data.shape[0] else default_names[: data.shape[0]]

    # Normalize -inf / nodata values to NaN so they never corrupt stats or models
    if nodata is not None and np.isfinite(nodata):
        data = np.where(data == nodata, np.nan, data)
    data = np.where(np.isfinite(data), data, np.nan)

    band_map = {name: data[i] for i, name in enumerate(band_names)}
    lum = (0.299 * band_map["B4"] + 0.587 * band_map["B3"] + 0.114 * band_map["B2"]).astype(np.float32)
    nir = band_map["B8"]

    tex_nir = compute_glcm_textures(nir, window_size=glcm_window, levels=glcm_levels, prefix=f"NIR_GLCM{glcm_window}")
    tex_lum = compute_glcm_textures(lum, window_size=glcm_window, levels=glcm_levels, prefix=f"LUM_GLCM{glcm_window}")

    all_names = list(band_names) + list(tex_nir.keys()) + list(tex_lum.keys())
    stack = np.concatenate(
        [data, np.stack(list(tex_nir.values())), np.stack(list(tex_lum.values()))],
        axis=0,
    ).astype(np.float32)
    return stack, all_names, profile


def extract_features_at_points(
    stack_3d: np.ndarray,
    feature_names: list[str],
    transform: rasterio.Affine,
    samples_df: pd.DataFrame,
    x_col: str = "x_utm",
    y_col: str = "y_utm",
) -> pd.DataFrame:
    """Sample raster stack values at UTM point coordinates from a DataFrame or GeoDataFrame."""
    df = samples_df.copy()
    if x_col in df.columns and y_col in df.columns:
        xs = df[x_col].to_numpy(dtype=float)
        ys = df[y_col].to_numpy(dtype=float)
    elif "geometry" in df.columns:
        xs = df.geometry.x.to_numpy(dtype=float)
        ys = df.geometry.y.to_numpy(dtype=float)
    else:
        raise ValueError(f"Expected ({x_col}, {y_col}) columns or a geometry column.")

    _, h, w = stack_3d.shape
    rows, cols = rasterio.transform.rowcol(transform, xs, ys)
    rows, cols = np.asarray(rows), np.asarray(cols)

    in_bounds = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    if not np.all(in_bounds):
        raise ValueError(f"{int(np.sum(~in_bounds))} sample point(s) fell outside raster bounds.")

    feat_df = pd.DataFrame(stack_3d[:, rows, cols].T, columns=feature_names)
    meta_cols = [c for c in df.columns if c != "geometry"]
    out_df = pd.concat([df[meta_cols].reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)

    n_bad = int((~np.isfinite(out_df[feature_names].to_numpy(dtype=float))).any(axis=1).sum())
    if n_bad:
        print(f"Warning: {n_bad} row(s) contain NaN/non-finite values.")
    else:
        print(f"Extracted {len(feature_names)} features for {len(out_df)} points (0 NaNs).")
    return out_df


def export_glcm_geotiff(
    stack_3d: np.ndarray,
    feature_names: list[str],
    profile: dict,
    out_tif: str | Path,
) -> list[str]:
    """Save all GLCM bands from a feature stack to a multi-band float32 GeoTIFF."""
    glcm_idx = [i for i, name in enumerate(feature_names) if "GLCM" in name]
    glcm_names = [feature_names[i] for i in glcm_idx]
    glcm_arr = stack_3d[glcm_idx].astype(np.float32)

    out_tif = Path(out_tif)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    out_prof = profile.copy()
    out_prof.update(count=len(glcm_idx), dtype="float32", nodata=np.nan, compress="deflate")

    with rasterio.open(out_tif, "w", **out_prof) as dst:
        dst.write(glcm_arr)
        for band_i, bname in enumerate(glcm_names, start=1):
            dst.set_band_description(band_i, bname)

    size_mb = out_tif.stat().st_size / 1e6
    print(f"Exported {len(glcm_names)}-band GLCM GeoTIFF ({size_mb:.2f} MB): {out_tif}")
    print("Bands:", glcm_names)
    return glcm_names



def export_glcm_individual_tifs(
    stack_3d: np.ndarray,
    feature_names: list[str],
    profile: dict,
    out_dir: str | Path,
    bands: list[str] | None = None,
    prefix: str = "S2",
) -> list[Path]:
    """Export each GLCM texture band as its own single-band float32 GeoTIFF for QGIS."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export all 10 GLCM bands by default, or only a chosen subset
    target_bands = bands or [name for name in feature_names if "GLCM" in name]
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    out_prof = profile.copy()
    out_prof.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")

    saved_paths = []
    for bname in target_bands:
        if bname not in name_to_idx:
            raise ValueError(f"Band '{bname}' not found in feature_names.")
        arr = stack_3d[name_to_idx[bname]].astype(np.float32)
        tif_path = out_dir / f"{prefix}_{bname}.tif"

        with rasterio.open(tif_path, "w", **out_prof) as dst:
            dst.write(arr, 1)
            dst.set_band_description(1, bname)

        saved_paths.append(tif_path)

    print(f"Exported {len(saved_paths)} individual GLCM GeoTIFFs to: {out_dir}")
    return saved_paths


def plot_glcm_rasters(
    stack_3d: np.ndarray,
    feature_names: list[str],
    profile: dict,
    glcm_bands: list[str] | None = None,
    zoom_extent: tuple[float, float, float, float] = (481200, 484200, 5455200, 5458200),
    grayscale: bool = False,
    save_fig: str | Path | None = None,
) -> None:
    """Plot RGB + 3 GLCM texture rasters (top: full AOI, bottom: zoomed road/campus inset)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    glcm_bands = glcm_bands or ["LUM_GLCM3_Homogeneity", "LUM_GLCM3_Std", "NIR_GLCM3_Std"]
    bmap = {name: stack_3d[i] for i, name in enumerate(feature_names)}

    tr = profile["transform"]
    _, h, w = stack_3d.shape
    full_ext = [tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f]

    # Build stretched True Color RGB for reference
    rgb = np.stack([bmap["B4"], bmap["B3"], bmap["B2"]], axis=-1)
    rgb_disp = np.clip(rgb / 0.25, 0.0, 1.0) ** (1.0 / 1.1)

    # Compute row/col slice for the zoomed inset
    zx0, zx1, zy0, zy1 = zoom_extent
    r_top, c_left = rasterio.transform.rowcol(tr, zx0, zy1)
    r_bot, c_right = rasterio.transform.rowcol(tr, zx1, zy0)
    r0, r1 = max(0, min(r_top, r_bot)), min(h, max(r_top, r_bot))
    c0, c1 = max(0, min(c_left, c_right)), min(w, max(c_left, c_right))
    zoom_ext = [tr.c + c0 * tr.a, tr.c + c1 * tr.a, tr.f + r1 * tr.e, tr.f + r0 * tr.e]

    cmaps = {"Homogeneity": "viridis", "Std": "magma", "Contrast": "inferno", "Correlation": "coolwarm"}
    ncols = 1 + len(glcm_bands)
    fig, axes = plt.subplots(2, ncols, figsize=(4.5 * ncols, 8.6))

    # Column 0: RGB reference (full + zoom)
    axes[0, 0].imshow(rgb_disp, extent=full_ext)
    axes[0, 0].add_patch(
        Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="yellow", linewidth=1.8)
    )
    axes[0, 0].set_title("True Color RGB (Full AOI)", fontsize=10.5, fontweight="bold")
    axes[1, 0].imshow(rgb_disp[r0:r1, c0:c1], extent=zoom_ext)
    axes[1, 0].set_title("RGB Zoom (UBC / W 16th Roads)", fontsize=10.5, fontweight="bold")

    # Columns 1..3: GLCM bands (full + zoom)
    box_color = "#ff3b30" if grayscale else "cyan"
    for col_i, bname in enumerate(glcm_bands, start=1):
        arr = bmap[bname]
        finite = arr[np.isfinite(arr)]
        vmin, vmax = np.percentile(finite, [2, 98])
        cmap = "gray" if grayscale else next((cm for k, cm in cmaps.items() if k in bname), "magma")

        im0 = axes[0, col_i].imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=full_ext)
        axes[0, col_i].add_patch(
            Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor=box_color, linewidth=1.4, linestyle="--")
        )
        axes[0, col_i].set_title(f"{bname} (Full)", fontsize=10.5, fontweight="bold")
        fig.colorbar(im0, ax=axes[0, col_i], fraction=0.044, pad=0.02)

        im1 = axes[1, col_i].imshow(arr[r0:r1, c0:c1], cmap=cmap, vmin=vmin, vmax=vmax, extent=zoom_ext)
        axes[1, col_i].set_title(f"{bname} (Zoom)", fontsize=10.5, fontweight="bold")
        fig.colorbar(im1, ax=axes[1, col_i], fraction=0.044, pad=0.02)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Sentinel-2 GLCM Texture Rasters (3×3 = 30 m Window) — Full AOI & UBC Road Network Zoom",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved GLCM figure: {save_fig}")
    plt.show()
