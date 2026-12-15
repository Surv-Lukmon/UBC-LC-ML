"""
map_viz.py
Geemap-based interactive map visualisation functions.

Note:
    The calling script must initialise Earth Engine before importing:
        import ee
        ee.Initialize(project="your-project-id")
"""

import ee
import geemap
from dataclasses import dataclass
from typing import Literal


@dataclass
class LayerParams:
    """Parameters for a single map layer used in :func:`slider_map`."""
    ee_object:  ee.Image | ee.FeatureCollection
    vis_params: dict
    name:       str


def feature_map(
    centre_coord: list[float],
    feature: ee.FeatureCollection,
    vis_params: dict,
    name: str,
    zoom: int = 9,
) -> geemap.Map:
    """Display a styled FeatureCollection on a satellite basemap.

    Args:
        centre_coord: ``[lat, lon]`` map centre.
        feature: FeatureCollection to display.
        vis_params: Style parameters passed to ``feature.style()``.
        name: Layer name shown in the map legend.
        zoom: Initial zoom level (default: 9).

    Returns:
        Configured geemap.Map object.
    """
    m = geemap.Map(center=centre_coord, zoom=zoom, ee_initialize=False)
    m.add_basemap("SATELLITE")
    m.add_layer(feature.style(**vis_params), {}, name)
    return m


def geodata_map(
    centre_coord: list[float],
    gdf: "gpd.GeoDataFrame",
    style: dict,
    name: str,
    zoom: int = 8,
) -> geemap.Map:
    """Display a GeoDataFrame on a satellite basemap.

    Args:
        centre_coord: ``[lat, lon]`` map centre.
        gdf: GeoDataFrame to display.
        style: Style dictionary passed to ``map.add_gdf()``.
        name: Layer name shown in the map legend.
        zoom: Initial zoom level (default: 8).

    Returns:
        Configured geemap.Map object.
    """
    m = geemap.Map(center=centre_coord, zoom=zoom, ee_initialize=False)
    m.add_basemap("SATELLITE")
    m.add_gdf(gdf, layer_name=name, style=style)
    return m


def raster_map(
    centre_coord: list[float],
    raster: ee.Image,
    viz_params: dict,
    name: str,
    zoom: int = 8,
) -> geemap.Map:
    """Display a single EE Image on a satellite basemap.

    Args:
        centre_coord: ``[lat, lon]`` map centre.
        raster: Image to display.
        viz_params: Visualisation parameters (min, max, palette, etc.).
        name: Layer name shown in the map legend.
        zoom: Initial zoom level (default: 8).

    Returns:
        Configured geemap.Map object.
    """
    m = geemap.Map(center=centre_coord, zoom=zoom, ee_initialize=False)
    m.add_basemap("SATELLITE")
    m.add_layer(raster, viz_params, name)
    return m


def raster_col_map(
    img_col: ee.ImageCollection,
    date_fld: str,
    centre_coord: list[float],
    viz_params: dict,
    label_prefix: str,
    zoom: int = 8,
) -> geemap.Map:
    """Display an ImageCollection as individually timestamped layers.

    Args:
        img_col: ImageCollection to display.
        date_fld: Image property containing the timestamp (e.g. ``"system:time_start"``).
        centre_coord: ``[lat, lon]`` map centre.
        viz_params: Visualisation parameters applied to every layer.
        label_prefix: Prefix for layer names; date is appended as ``<prefix>_YYYY-MM-dd``.
        zoom: Initial zoom level (default: 8).

    Returns:
        Configured geemap.Map object with one layer per image.
    """
    num_img  = img_col.size().getInfo()
    img_list = img_col.toList(num_img)

    m = geemap.Map(center=centre_coord, zoom=zoom, ee_initialize=False)
    m.add_basemap("SATELLITE")

    for i in range(num_img):
        img      = ee.Image(img_list.get(i))
        date_str = ee.Date(img.get(date_fld)).format("yyyy-MM-dd").getInfo()
        m.add_layer(img, viz_params, f"{label_prefix}_{date_str}")

    return m


def raster_col_map_slider(
    img_col: ee.ImageCollection,
    centre_coord: list[float],
    viz_params: dict,
    label_prefix: str,
    zoom: int = 8,
) -> geemap.Map:
    """Display an ImageCollection using a time-slider control.

    Requires images to have a ``system:time_start`` property.

    Args:
        img_col: ImageCollection to display.
        centre_coord: ``[lat, lon]`` map centre.
        viz_params: Visualisation parameters.
        label_prefix: Layer name prefix passed to the time slider.
        zoom: Initial zoom level (default: 8).

    Returns:
        Configured geemap.Map object with time slider.
    """
    m = geemap.Map(center=centre_coord, zoom=zoom, ee_initialize=False)
    m.add_basemap("SATELLITE")
    m.add_time_slider(img_col, vis_params=viz_params, name=label_prefix, time_interval=1)
    return m


def slider_map(
    centre_coord: list[float],
    layer1: LayerParams,
    layer2: LayerParams,
    zoom: int = 8,
) -> geemap.Map:
    """Display two layers side-by-side using a split/slider map.

    Args:
        centre_coord: ``[lat, lon]`` map centre.
        layer1: :class:`LayerParams` for the left panel.
        layer2: :class:`LayerParams` for the right panel.
        zoom: Initial zoom level (default: 8).

    Returns:
        Configured geemap.Map object with split slider.
    """
    left  = geemap.ee_tile_layer(layer1.ee_object, layer1.vis_params, name=layer1.name)
    right = geemap.ee_tile_layer(layer2.ee_object, layer2.vis_params, name=layer2.name)

    m = geemap.Map(center=centre_coord, zoom=zoom, ee_initialize=False)
    m.add_basemap("SATELLITE")
    m.split_map(left, right)
    return m


def compare_image_and_mask_slider(
    sat_data: dict | ee.ImageCollection | ee.Image,
    flood_data: dict | ee.ImageCollection | ee.Image,
    index: int | str = 0,
    roi_coords: list[float] | None = None,
    vis_params_img: dict | None = None,
    vis_params_mask: dict | None = None,
    img_label: str | None = None,
    mask_label: str | None = None,
    use_combined: bool = False,
    overlay_on_image: bool = True,
    zoom: int = 10,
) -> geemap.Map:
    """Display a satellite image and its corresponding flood mask on a geemap split slider
    with the flood mask rendered on top of the satellite image when sliding.

    Args:
        sat_data: Dict returned by ``prepare_satellite_data()`` (e.g. ``s1_post``),
            an ``ee.ImageCollection``, or a single ``ee.Image``.
        flood_data: Dict returned by ``run_pipeline()`` (e.g. ``s1_otsu``),
            an ``ee.ImageCollection`` of flood masks, or a single flood mask ``ee.Image``.
        index: 0-based integer index (e.g. ``0``, ``1``, ``-1``) or date string
            (e.g. ``"2021-11-16"``) selecting the image/mask pair.
        roi_coords: ``[lat, lon]`` map centre (inferred from *sat_data* if omitted).
        vis_params_img: Visualisation dict for the satellite image (auto-detected if omitted).
        vis_params_mask: Visualisation dict for the flood mask (defaults to blue binary palette).
        img_label: Optional label prefix for the image layer.
        mask_label: Optional label prefix for the flood mask layer.
        use_combined: If ``True``, display ``flood_data["combined_mask"]`` on top.
        overlay_on_image: If ``True`` (default), keep the satellite image as the base and
            slide the flood mask directly on top of the satellite image.
        zoom: Initial map zoom level (default: 10).

    Returns:
        Interactive ``geemap.Map`` with split slider where the flood mask slides on top of the image.
    """
    from flood_mapper.core import config as cfg

    meta = sat_data.get("_meta", {}) if isinstance(sat_data, dict) else {}
    roi_coords = roi_coords or meta.get("roi_coords")

    img_col = sat_data["collection"] if isinstance(sat_data, dict) else sat_data
    if isinstance(flood_data, dict):
        if use_combined or flood_data.get("masks_col") is None:
            mask_col = flood_data.get("combined_mask") or flood_data.get("mask")
        else:
            mask_col = flood_data["masks_col"]
        thresholds = flood_data.get("thresholds")
        default_mask_prefix = (
            flood_data.get("export_name", "Flood_Mask")
            .replace("_IMPACT_Masks", "")
            .replace("_DL_Masks", "")
            .replace("_", " ")
        )
    else:
        mask_col = flood_data
        thresholds = None
        default_mask_prefix = "Flood Mask"

    default_img_prefix = img_label or meta.get("label_prefix") or meta.get("layer_name") or "Image"
    default_mask_prefix = mask_label or default_mask_prefix

    # Resolve image from img_col
    date_str = ""
    resolved_idx = 0
    if isinstance(img_col, ee.ImageCollection):
        n_imgs = img_col.size().getInfo()
        if n_imgs == 0:
            raise ValueError("The satellite ImageCollection is empty.")
        img_list = img_col.toList(n_imgs)
        dates = [
            ee.Date(ee.Image(img_list.get(i)).get("system:time_start")).format("YYYY-MM-dd").getInfo()
            for i in range(n_imgs)
        ]
        if isinstance(index, str):
            if index not in dates:
                raise ValueError(f"Date '{index}' not found in collection. Available dates: {dates}")
            resolved_idx = dates.index(index)
        else:
            resolved_idx = index if index >= 0 else n_imgs + index
            if resolved_idx < 0 or resolved_idx >= n_imgs:
                raise IndexError(f"Index {index} out of range for collection with {n_imgs} images (0 to {n_imgs - 1}).")
        selected_img = ee.Image(img_list.get(resolved_idx))
        date_str = dates[resolved_idx]
    else:
        selected_img = ee.Image(img_col)

    # Resolve mask from mask_col
    if isinstance(mask_col, ee.ImageCollection):
        n_masks = mask_col.size().getInfo()
        mask_list = mask_col.toList(n_masks)
        mask_idx = min(resolved_idx, n_masks - 1)
        selected_mask = ee.Image(mask_list.get(mask_idx))
    else:
        selected_mask = ee.Image(mask_col)

    # Auto-detect image vis_params if not supplied
    if vis_params_img is None:
        if meta.get("vis_params"):
            vis_params_img = meta["vis_params"]
        else:
            bands = selected_img.bandNames().getInfo()
            if "VV" in bands or "VH" in bands:
                vis_params_img = cfg.VIS_PARAMS.get("s1_vv", {"min": -25, "max": 0})
            elif "B8" in bands:
                vis_params_img = cfg.VIS_PARAMS.get("s2_fcc", {"min": 0, "max": 0.3, "bands": ["B8", "B4", "B3"]})
            else:
                vis_params_img = {"min": 0, "max": 0.3}

    if vis_params_mask is None:
        vis_params_mask = cfg.VIS_PARAMS.get("flood_binary_blue", {"min": 0, "max": 1, "palette": ["0000FF"]})

    if roi_coords is None:
        lon, lat = selected_img.geometry().centroid(maxError=1).coordinates().getInfo()
        roi_coords = [lat, lon]

    img_name = f"{default_img_prefix} ({date_str})" if date_str else default_img_prefix
    mask_name = (
        f"{default_mask_prefix} Combined"
        if use_combined
        else (f"{default_mask_prefix} ({date_str})" if date_str else default_mask_prefix)
    )

    thresh_info = ""
    if thresholds and not use_combined and resolved_idx < len(thresholds) and thresholds[resolved_idx] is not None:
        thresh_info = f" | Threshold: {thresholds[resolved_idx]:.4f}"
    elif isinstance(flood_data, dict) and flood_data.get("threshold") is not None:
        thresh_info = f" | Threshold: {flood_data['threshold']:.4f}"

    if date_str:
        print(f"Slider [{resolved_idx}]: {date_str} | Base: '{img_name}' <-> Top Mask: '{mask_name}'{thresh_info}")

    m = geemap.Map(center=roi_coords, zoom=zoom, ee_initialize=False)
    m.add_basemap("SATELLITE")

    if overlay_on_image:
        # Render satellite image as base layer and blend the flood mask on top for the slider
        m.add_layer(selected_img, vis_params_img, img_name)
        img_rgb = selected_img.visualize(**vis_params_img)
        mask_rgb = selected_mask.selfMask().visualize(**vis_params_mask)
        blended_top = img_rgb.blend(mask_rgb)

        left_tile = geemap.ee_tile_layer(blended_top, {}, name=f"{mask_name} (On Top)")
        right_tile = geemap.ee_tile_layer(selected_img, vis_params_img, name=img_name)
    else:
        left_tile = geemap.ee_tile_layer(selected_mask.selfMask(), vis_params_mask, name=mask_name)
        right_tile = geemap.ee_tile_layer(selected_img, vis_params_img, name=img_name)

    m.split_map(left_tile, right_tile)
    return m


def visualise_flood_frequency(
    centre_coord: list[float],
    flood_freq_image: ee.Image,
    num_img: int | None = None,
    map_object: geemap.Map | None = None,
    layer_name: str = "Flood Frequency",
) -> geemap.Map:
    """Add a flood frequency layer with a colourbar to a map.

    Args:
        centre_coord: ``[lat, lon]`` map centre (used only if *map_object* is ``None``).
        flood_freq_image: Flood frequency image (pixel values = times flooded).
        num_img: Total number of images used; if ``None``, read from the
            image's ``total_images`` property.
        map_object: Existing map to add the layer to. A new map is created if ``None``.
        layer_name: Layer name shown in the map legend (default: ``"Flood Frequency"``).

    Returns:
        geemap.Map with the flood frequency layer and colourbar added.
    """
    m = map_object or geemap.Map(center=centre_coord, zoom=10, ee_initialize=False)
    if map_object is None:
        m.add_basemap("SATELLITE")

    # Determine the colorbar upper bound.
    # Priority: explicit num_img â†’ total_images property â†’ pixel max (raw count)
    # â†’ 1.0 (normalised image fallback).
    if num_img is not None:
        max_value = num_img
    else:
        max_value = flood_freq_image.get("total_images").getInfo()

    if max_value is None:
        # Normalised images (0-1) have no total_images property
        band = flood_freq_image.bandNames().getInfo()[0]
        is_normalised = "normalised" in band or "norm" in band
        if is_normalised:
            max_value = 1.0
        else:
            # Raw count image but property missing - compute actual pixel max
            max_value = (
                flood_freq_image
                .reduceRegion(
                    reducer=ee.Reducer.max(),
                    geometry=flood_freq_image.geometry(),
                    scale=100,
                    bestEffort=True,
                    maxPixels=1e9,
                )
                .values()
                .get(0)
                .getInfo()
            ) or 1

    freq_vis = {
        "min": 0,
        "max": max_value,
        "palette": ["#f4edec", "#6abc58", "#b3de76", "#e6f4a7", "#fee8a5", "#fdba6f", "#ed6e43", "#d7191c"],
    }

    cbar_label = (
        "Normalised Flood Frequency (0 - 1)"
        if max_value == 1.0 and num_img is None
        else "Flood Frequency (times flooded)"
    )
    import base64
    import io
    import ipyleaflet
    import ipywidgets
    import matplotlib.colorbar
    import matplotlib.colors
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    m.addLayer(flood_freq_image, freq_vis, layer_name)

    if hasattr(m, "ee_layers") and layer_name in m.ee_layers:
        old_cb = m.ee_layers[layer_name].pop("colorbar", None)
        if old_cb is not None:
            m.remove(old_cb)
    if getattr(m, "_colorbar", None) is not None:
        try:
            m.remove(m._colorbar)
        except Exception:
            pass

    fig = Figure(figsize=(2.8, 0.42), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.05, 0.52, 0.90, 0.32])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "flood_freq", freq_vis["palette"], N=256
    )
    norm = matplotlib.colors.Normalize(vmin=freq_vis["min"], vmax=freq_vis["max"])
    cb = matplotlib.colorbar.ColorbarBase(
        ax, norm=norm, cmap=cmap, orientation="horizontal"
    )
    cb.set_label(cbar_label, fontsize=8)
    ax.tick_params(labelsize=8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    cbar_html = ipywidgets.HTML(
        value=(
            '<div style="background:white; padding:4px 8px; border-radius:4px; '
            'box-shadow:0 1px 4px rgba(0,0,0,0.25); display:inline-block;">'
            f'<img src="data:image/png;base64,{b64_png}" '
            'style="display:block; width:250px; height:auto;"/>'
            "</div>"
        )
    )
    cbar_control = ipyleaflet.WidgetControl(
        widget=cbar_html, position="bottomright", transparent_bg=True
    )
    m.add(cbar_control)
    m._colorbar = cbar_control
    if hasattr(m, "ee_layers") and layer_name in m.ee_layers:
        m.ee_layers[layer_name]["colorbar"] = cbar_control

    return m


visualize_flood_frequency = visualise_flood_frequency

