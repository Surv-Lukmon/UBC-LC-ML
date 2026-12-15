"""
chart_viz.py
Chart and plot functions for time series, bar charts, histograms, and image distributions.

Note:
    The calling script must initialise Earth Engine before importing:
        import ee
        ee.Initialize(project="your-project-id")
"""

import ee
import geemap.chart as chart
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px


def plot_line_chart(
    data_frame: pd.DataFrame,
    x_column: str,
    y_columns: list[str],
    chart_title: str,
    label_x: str,
    label_y: str,
    color_column: str | None = None,
) -> None:
    """Plot a line chart for one or multiple locations/series.

    Args:
        data_frame: Source DataFrame.
        x_column: Column to use as the x-axis.
        y_columns: Column(s) to plot on the y-axis.
        chart_title: Chart title text.
        label_x: X-axis label.
        label_y: Y-axis label.
        color_column: Column used to colour separate series (multiple locations).
            Pass ``None`` for a single series (default).
    """
    fig = px.line(
        data_frame,
        x=x_column,
        y=y_columns,
        markers=True,
        color=color_column,
        labels={"value": label_y, x_column: label_x},
        title=chart_title,
    )
    fig.update_layout(
        title={
            "text":    chart_title,
            "x":       0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        title_font=dict(size=18, family="Arial", color="black", weight="bold"),
        xaxis_title=label_x,
        yaxis_title=label_y,
        legend_title="Location",
    )
    fig.show()


def plot_group_bar(
    data_frame: pd.DataFrame,
    x_column: str,
    y_columns: list[str],
    chart_title: str,
    label_x: str,
    label_y: str,
    color_map: dict | None = None,
    height: int = 700,
) -> None:
    """Plot a grouped bar chart using Plotly.

    Args:
        data_frame: Source DataFrame.
        x_column: Column to use as the x-axis (e.g. dates or categories).
        y_columns: Columns to plot as grouped bars.
        chart_title: Chart title text.
        label_x: X-axis label.
        label_y: Y-axis label.
        color_map: Optional dict mapping y-column names to colour strings.
            Defaults to Plotly's colour sequence if ``None``.
        height: Chart height in pixels (default: 700).
    """
    fig = px.bar(
        data_frame,
        x=x_column,
        y=y_columns,
        barmode="group",
        title=chart_title,
        color_discrete_map=color_map,
    )
    fig.update_layout(
        title={
            "text":    chart_title,
            "x":       0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        title_font=dict(size=22, family="Arial", color="black", weight="bold"),
        xaxis_title=label_x,
        yaxis_title=label_y,
        xaxis=dict(tickangle=-45),
        yaxis=dict(title_font=dict(size=14)),
        legend={"title": "Category"},
        height=height,
    )
    fig.show()


def plot_group_bar_matplotlib(
    data_frame: pd.DataFrame,
    x_column: str,
    y_columns: list[str],
    chart_title: str,
    label_x: str,
    label_y: str,
) -> None:
    """Plot a grouped bar chart using Matplotlib.

    Args:
        data_frame: Source DataFrame.
        x_column: Column to use as the x-axis index.
        y_columns: Columns to plot as grouped bars.
        chart_title: Chart title text.
        label_x: X-axis label.
        label_y: Y-axis label.
    """
    fig, ax = plt.subplots(figsize=(15, 10))
    data_frame.set_index(x_column)[y_columns].plot(kind="bar", stacked=False, ax=ax)

    ax.set_xlabel(label_x, fontsize=18, fontweight="bold")
    ax.set_ylabel(label_y, fontsize=18, fontweight="bold")
    ax.set_title(chart_title, fontsize=20, fontweight="bold")
    plt.xticks(fontsize=12, fontweight="bold", rotation=45)
    plt.yticks(fontsize=12, fontweight="bold")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


def plot_time_series(
    collection: ee.ImageCollection,
    band: str,
    extent: ee.Geometry,
    resolution: int,
    title: str,
    label_y: str,
    label_x: str = "Date",
) -> object:
    """Plot a mean time series chart from an ImageCollection band.

    Args:
        collection: ImageCollection to chart.
        band: Band name to select and plot.
        extent: Region over which to compute the mean.
        resolution: Pixel scale (metres) for the mean reduction.
        title: Chart title text.
        label_y: Y-axis label.
        label_x: X-axis label (default: ``"Date"``).

    Returns:
        geemap chart figure object.
    """
    return chart.image_series(
        collection.select(band),
        region=extent,
        reducer=ee.Reducer.mean(),
        scale=resolution,
        x_property="system:time_start",
        chart_type="LineChart",
        x_cols="date",
        y_cols=[band],
        colors=["#f5bd12"],
        title=title,
        x_label=label_x,
        y_label=label_y,
        legend_location="right",
    )


def plot_nighttime_lights(
    collection: ee.ImageCollection,
    band: str,
    extent: ee.Geometry,
    title: str = "Daily Average Nighttime Lights",
) -> object:
    """Plot a VIIRS nighttime lights time series chart.

    Args:
        collection: VIIRS nighttime lights ImageCollection.
        band: Band name to select and plot.
        extent: Region over which to compute the mean.
        title: Chart title text.

    Returns:
        geemap chart figure object.
    """
    return chart.image_series(
        collection.select(band),
        region=extent,
        reducer=ee.Reducer.mean(),
        scale=500,
        x_property="system:time_start",
        chart_type="LineChart",
        x_cols="date",
        y_cols=[band],
        colors=["#f5bd12"],
        title=title,
        x_label="Date",
        y_label="Nighttime Lights (nW/cmÂ²/sr)",
        legend_location="right",
    )


def plot_image_histogram(
    img: ee.Image,
    band_name: str,
    extent: ee.Geometry,
    scale: int,
) -> object:
    """Plot a pixel value histogram for an image band using geemap.chart.

    Args:
        img: Image to sample.
        band_name: Band to histogram.
        extent: Region to sample pixels from.
        scale: Pixel scale (metres) for sampling.

    Returns:
        geemap chart figure object.
    """
    sampled = img.sample(region=extent, scale=scale, numPixels=10000)

    return chart.feature_histogram(
        features=sampled,
        property=band_name,
        maxBuckets=50,
        title="Image Distribution",
        xlabel="Values",
        ylabel="Pixel Count",
        colors=["#1d6b99"],
    )


def plot_image_histogram_otsu(
    img: ee.Image,
    band_name: str,
    study_extent: ee.Geometry,
    scale: int,
) -> None:
    """Plot a pixel frequency histogram for Otsu threshold inspection.

    Uses a full-region histogram reduction rather than random sampling,
    giving a more precise distribution for threshold analysis.

    Args:
        img: Image to histogram.
        band_name: Band to evaluate.
        study_extent: Region for histogram computation.
        scale: Pixel scale (metres).
    """
    hist_stats = (
        img.select(band_name)
        .reduceRegion(
            reducer=ee.Reducer.histogram(),
            geometry=study_extent,
            scale=scale,
            maxPixels=1e13,
            bestEffort=True,
        )
        .getInfo()
    )

    x_values = hist_stats[band_name]["bucketMeans"]
    y_values = hist_stats[band_name]["histogram"]

    plt.figure(figsize=(10, 5))
    plt.bar(x_values, y_values, color="#1d6b99")
    plt.xlabel(band_name)
    plt.ylabel("Pixel Count")
    plt.title(f"Pixel Distribution - {band_name}")
    plt.tight_layout()
    plt.show()
