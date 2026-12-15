"""
classify_map.py
Wall-to-wall raster classification, static land cover maps, area comparison,
and synchronized interactive geemap viewers for Point Grey / UBC.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from PIL import Image

import rasterio
from rasterio.warp import calculate_default_transform, reproject, transform_bounds, Resampling
import geemap
import ipyleaflet
import ipywidgets
import traitlets


# 7-class color palette (class_id 1..7)
CLASS_COLORS = {
    1: ("Road",                            "#4d4d4d"),
    2: ("Built / Paved",                   "#e31a1c"),
    3: ("Open Marine Water",               "#1f78b4"),
    4: ("Deciduous",                       "#a6d96a"),
    5: ("Coniferous",                      "#1b7837"),
    6: ("Managed Turf / Cropland",         "#fdae61"),
    7: ("Coastal Bluff / Sandy Shoreline", "#d9c382"),
}


def _hex_to_rgba(hex_str: str, alpha: int = 230) -> tuple[int, int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def predict_raster(
    model,
    stack_3d: np.ndarray,
    profile: dict,
    out_tif: str | Path | None = None,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Predict class IDs (1..7, 0=nodata) across a full (C, H, W) feature stack."""
    n_bands, h, w = stack_3d.shape
    flat = stack_3d.reshape(n_bands, -1).T  # (H*W, C)
    valid = np.all(np.isfinite(flat), axis=1)

    pred_flat = np.zeros(h * w, dtype=np.uint8)
    valid_idx = np.where(valid)[0]

    for start in range(0, len(valid_idx), chunk_size):
        batch_idx = valid_idx[start : start + chunk_size]
        pred_flat[batch_idx] = model.predict(flat[batch_idx]).astype(np.uint8)

    pred_2d = pred_flat.reshape(h, w)

    if out_tif is not None:
        out_tif = Path(out_tif)
        out_tif.parent.mkdir(parents=True, exist_ok=True)
        out_prof = profile.copy()
        out_prof.update(count=1, dtype="uint8", nodata=0, compress="deflate")
        with rasterio.open(out_tif, "w", **out_prof) as dst:
            dst.write(pred_2d, 1)
            dst.set_band_description(1, "land_cover_class")
        print(f"Saved classified raster: {out_tif.name}")

    return pred_2d


def class_area_summary(pred_2d: np.ndarray, pixel_size_m: float = 10.0) -> pd.DataFrame:
    """Compute area (km^2) and percentage for each predicted class."""
    valid_total = int(np.sum(pred_2d > 0))
    px_km2 = (pixel_size_m * pixel_size_m) / 1e6
    rows = []
    for cid, (cname, _) in CLASS_COLORS.items():
        cnt = int(np.sum(pred_2d == cid))
        rows.append({
            "class_id": cid,
            "class_name": cname,
            "pixels": cnt,
            "area_km2": round(cnt * px_km2, 3),
            "area_pct": round(100.0 * cnt / valid_total, 2) if valid_total else 0.0,
        })
    return pd.DataFrame(rows)


def _cmap_and_norm():
    colors = ["#00000000"] + [CLASS_COLORS[i][1] for i in range(1, 8)]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 8.5, 1.0), cmap.N)
    return cmap, norm


def plot_single_classified_map(
    pred_2d: np.ndarray,
    profile: dict,
    title: str = "Sentinel-2 Classified Land Cover Map (Random Forest)",
    save_fig: str | Path | None = None,
) -> None:
    """Plot a publication-ready single-panel classified map with UTM axes and legend."""
    tr = profile["transform"]
    h, w = pred_2d.shape
    extent = [tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f]

    cmap, norm = _cmap_and_norm()
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    ax.imshow(pred_2d, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")

    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("UTM Easting (m, EPSG:32610)")
    ax.set_ylabel("UTM Northing (m, EPSG:32610)")
    ax.ticklabel_format(style="plain", useOffset=False)

    # Compact scale bar (1 km) in lower-left corner
    sb_x0 = extent[0] + 350
    sb_y0 = extent[2] + 350
    ax.plot([sb_x0, sb_x0 + 1000], [sb_y0, sb_y0], color="white", linewidth=4, solid_capstyle="butt")
    ax.plot([sb_x0, sb_x0 + 1000], [sb_y0, sb_y0], color="black", linewidth=2, solid_capstyle="butt")
    ax.text(sb_x0 + 500, sb_y0 + 130, "1 km", color="white", ha="center", va="bottom",
            fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=1.5, edgecolor="none"))

    handles = [Patch(facecolor=col, edgecolor="#333333", label=f"{cid}. {name}") for cid, (name, col) in CLASS_COLORS.items()]
    ax.legend(handles=handles, title="Land Cover Class", loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, fontsize=9)

    plt.tight_layout()
    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved map: {save_fig}")
    plt.show()


def plot_four_model_maps(
    preds_2d: dict[str, np.ndarray],
    profile: dict,
    scores: dict[str, tuple[float, float]] | None = None,
    save_fig: str | Path | None = None,
) -> None:
    """Static 2x2 comparison figure of all 4 classified land cover maps."""
    tr = profile["transform"]
    first = next(iter(preds_2d.values()))
    h, w = first.shape
    extent = [tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f]
    cmap, norm = _cmap_and_norm()

    fig, axes = plt.subplots(2, 2, figsize=(13, 12), sharex=True, sharey=True)
    for ax, (mname, arr) in zip(axes.ravel(), preds_2d.items()):
        ax.imshow(arr, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
        if scores and mname in scores:
            f1m, oa = scores[mname]
            ax.set_title(f"{mname}  (Macro-F1 = {f1m:.3f}, OA = {oa:.3f})", fontsize=11.5, fontweight="bold")
        else:
            ax.set_title(mname, fontsize=11.5, fontweight="bold")
        ax.ticklabel_format(style="plain", useOffset=False)

    handles = [Patch(facecolor=col, edgecolor="#333333", label=f"{cid}. {name}") for cid, (name, col) in CLASS_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9.5)
    fig.suptitle("Sentinel-2 (10 m, Full + GLCM) — Wall-to-Wall Land Cover Classification", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])

    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved 4-panel figure: {save_fig}")
    plt.show()


def _pred_to_mercator_overlay(pred_2d: np.ndarray, profile: dict) -> tuple[str, list[list[float]]]:
    """Reproject classified uint8 map to Web Mercator (EPSG:3857) and encode as base64 RGBA PNG."""
    src_crs = profile["crs"]
    src_transform = profile["transform"]
    h, w = pred_2d.shape
    left, bottom, right, top = rasterio.transform.array_bounds(h, w, src_transform)

    dst_crs = "EPSG:3857"
    dst_transform, dst_w, dst_h = calculate_default_transform(src_crs, dst_crs, w, h, left, bottom, right, top)
    dst_arr = np.zeros((dst_h, dst_w), dtype=np.uint8)
    reproject(
        source=pred_2d,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest,
        src_nodata=0,
        dst_nodata=0,
    )

    # Color lookup table (0 = transparent, 1..7 = class RGB)
    lut = np.zeros((8, 4), dtype=np.uint8)
    for cid, (_, hx) in CLASS_COLORS.items():
        lut[cid] = _hex_to_rgba(hx, alpha=235)
    rgba = lut[np.clip(dst_arr, 0, 7)]

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # ImageOverlay expects [[south, west], [north, east]] in WGS84
    d_left, d_bottom, d_right, d_top = rasterio.transform.array_bounds(dst_h, dst_w, dst_transform)
    west, south, east, north = transform_bounds(dst_crs, "EPSG:4326", d_left, d_bottom, d_right, d_top)
    bounds = [[south, west], [north, east]]
    return data_url, bounds


def synced_model_geemap(
    preds_2d: dict[str, np.ndarray],
    profile: dict,
    centre_coord: list[float],
    scores: dict[str, tuple[float, float]] | None = None,
    zoom: int = 12,
    height: str | None = None,
) -> ipywidgets.VBox:
    """Display synchronized geemap panels (1x2 for 2 models, 2x2 for 4) with linked pan/zoom and opacity slider."""
    n_models = len(preds_2d)
    nrows, ncols = (1, n_models) if n_models <= 2 else (2, 2)
    panel_h = height or ("460px" if nrows == 1 else "340px")
    grid = ipywidgets.GridspecLayout(nrows, ncols, grid_gap="6px")
    maps = []
    overlays = []

    for idx, (mname, arr) in enumerate(preds_2d.items()):
        r, c = divmod(idx, ncols)
        m = geemap.Map(center=centre_coord, zoom=zoom, ee_initialize=False)
        m.layout.height = panel_h
        m.add_basemap("SATELLITE")

        data_url, bounds = _pred_to_mercator_overlay(arr, profile)
        overlay = ipyleaflet.ImageOverlay(url=data_url, bounds=bounds, name=mname, opacity=0.85)
        m.add_layer(overlay)

        label = f"<b>{mname}</b>"
        if scores and mname in scores:
            f1m, oa = scores[mname]
            label += f" &nbsp;|&nbsp; F1={f1m:.3f}, OA={oa:.3f}"
        badge = ipywidgets.HTML(
            value=(
                '<div style="background:rgba(255,255,255,0.92); color:#111; '
                'padding:3px 8px; border-radius:4px; font-size:12px; '
                f'box-shadow:0 1px 3px rgba(0,0,0,0.3);">{label}</div>'
            )
        )
        m.add(ipyleaflet.WidgetControl(widget=badge, position="topright", transparent_bg=True))

        grid[r, c] = m
        maps.append(m)
        overlays.append(overlay)

    # Link pan & zoom across panels
    for m in maps[1:]:
        traitlets.link((maps[0], "center"), (m, "center"))
        traitlets.link((maps[0], "zoom"), (m, "zoom"))

    # Shared opacity slider for comparing against satellite basemap
    slider = ipywidgets.FloatSlider(
        value=0.85, min=0.0, max=1.0, step=0.05,
        description="Overlay Opacity:", style={"description_width": "initial"},
        layout=ipywidgets.Layout(width="360px"),
    )
    for ov in overlays:
        traitlets.link((slider, "value"), (ov, "opacity"))

    # Shared horizontal 7-class legend
    items = "".join(
        f'<span style="display:inline-flex; align-items:center; margin-right:12px; font-size:12px;">'
        f'<span style="width:12px; height:12px; background:{col}; border:1px solid #333; '
        f'display:inline-block; margin-right:4px;"></span>{cid}. {name}</span>'
        for cid, (name, col) in CLASS_COLORS.items()
    )
    legend = ipywidgets.HTML(
        value=f'<div style="padding:6px 10px; background:#f8f9fa; border:1px solid #ddd; border-radius:4px;">{items}</div>'
    )

    return ipywidgets.VBox([slider, grid, legend])


# Backward-compatible aliases
synced_two_panel_geemap = synced_model_geemap
synced_four_panel_geemap = synced_model_geemap


def compare_model_areas(
    preds_2d: dict[str, np.ndarray],
    pixel_size_m: float = 10.0,
    out_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Compare predicted land cover area (km^2 and %) per class across all models."""
    rows = []
    px_km2 = (pixel_size_m * pixel_size_m) / 1e6

    for cid, (cname, _) in CLASS_COLORS.items():
        row = {"class_id": cid, "class_name": cname}
        for mname, arr in preds_2d.items():
            valid_tot = int(np.sum(arr > 0))
            cnt = int(np.sum(arr == cid))
            row[f"{mname}_km2"] = round(cnt * px_km2, 3)
            row[f"{mname}_pct"] = round(100.0 * cnt / valid_tot, 2) if valid_tot else 0.0
        rows.append(row)

    area_df = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        area_df.to_csv(out_csv, index=False)
        print(f"Saved area comparison CSV: {out_csv.name}")
    return area_df


def plot_area_comparison_bars(
    area_df: pd.DataFrame,
    models: list[str] | None = None,
    title: str = "Predicted Land Cover Area (km²) Across Classifiers — Sentinel-2 (10 m)",
    save_fig: str | Path | None = None,
) -> None:
    """Grouped bar chart of classified area (km^2) per class across models (style of Fig. 4)."""
    km2_cols = [c for c in area_df.columns if c.endswith("_km2")]
    if models is not None:
        km2_cols = [f"{m}_km2" for m in models if f"{m}_km2" in area_df.columns]

    plot_df = area_df.set_index("class_name")[km2_cols].copy()
    plot_df.columns = [c.replace("_km2", "") for c in plot_df.columns]

    colors = ["#1f78b4", "#33a02c"] if len(plot_df.columns) == 2 else ["#4472c4", "#ed7d31", "#a5a5a5", "#ffc000"]
    ax = plot_df.plot(kind="bar", figsize=(10.2 if len(plot_df.columns) == 2 else 11.0, 5.0), width=0.65 if len(plot_df.columns) == 2 else 0.72, color=colors[: len(plot_df.columns)], edgecolor="white")
    ax.set_ylabel("Area (km²)")
    ax.set_xlabel("")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(axis="x", rotation=20, labelsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Classifier", ncol=len(plot_df.columns), loc="upper right", frameon=True)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7.5, padding=2)

    plt.tight_layout()
    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_fig}")
    plt.show()


def plot_two_model_maps(
    preds_2d: dict[str, np.ndarray],
    profile: dict,
    models: tuple[str, str] = ("RF", "SVM"),
    scores: dict[str, tuple[float, float]] | None = None,
    title: str = "Sentinel-2 (10 m, Selected 11 Features) — Land Cover Classification: RF vs. SVM",
    save_fig: str | Path | None = None,
) -> None:
    """Clean 1x2 side-by-side classified land cover map optimized for a 6-page paper."""
    tr = profile["transform"]
    first = preds_2d[models[0]]
    h, w = first.shape
    extent = [tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f]
    cmap, norm = _cmap_and_norm()

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), sharex=True, sharey=True)
    for idx, (ax, mname) in enumerate(zip(axes, models)):
        ax.imshow(preds_2d[mname], cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
        if scores and mname in scores:
            f1m, oa = scores[mname]
            ax.set_title(f"({chr(97 + idx)}) {mname}  (Macro-F1 = {f1m:.3f}, OA = {oa:.3f})", fontsize=11.5, fontweight="bold")
        else:
            ax.set_title(f"({chr(97 + idx)}) {mname}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("UTM Easting (m, EPSG:32610)")
        if idx == 0:
            ax.set_ylabel("UTM Northing (m, EPSG:32610)")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.ticklabel_format(style="plain", useOffset=False)

        # Compact 1 km scale bar in lower-left corner
        sb_x0 = extent[0] + 350
        sb_y0 = extent[2] + 350
        ax.plot([sb_x0, sb_x0 + 1000], [sb_y0, sb_y0], color="white", linewidth=3.8, solid_capstyle="butt")
        ax.plot([sb_x0, sb_x0 + 1000], [sb_y0, sb_y0], color="black", linewidth=1.8, solid_capstyle="butt")
        ax.text(sb_x0 + 500, sb_y0 + 130, "1 km", color="white", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=1.2, edgecolor="none"))

    handles = [Patch(facecolor=col, edgecolor="#333333", label=f"{cid}. {name}") for cid, (name, col) in CLASS_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), frameon=True, fontsize=9.5)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])

    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved 1x2 map figure: {save_fig}")
    plt.show()
