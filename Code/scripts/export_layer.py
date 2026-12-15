"""
export_layer.py
Export helpers for Earth Engine images and feature collections (Drive or Asset).

Note: Initialize Earth Engine before importing this module.
"""

import ee


def export_fc_to_asset(
    feature_collection: ee.FeatureCollection,
    export_desc: str,
    export_asset: str,
) -> ee.batch.Task:
    """Export a FeatureCollection to an Earth Engine Asset."""
    task = ee.batch.Export.table.toAsset(
        collection=feature_collection,
        description=export_desc,
        assetId=export_asset + export_desc,
    )
    task.start()
    print(f"Exporting table '{export_desc}' to Asset [{export_asset}]...")
    return task


def export_fc_to_drive(
    feature_collection: ee.FeatureCollection,
    export_desc: str,
    export_folder: str = "UBC_LandCover_ML",
    file_format: str = "GeoJSON",
) -> ee.batch.Task:
    """Export a FeatureCollection to Google Drive."""
    task = ee.batch.Export.table.toDrive(
        collection=feature_collection,
        description=export_desc,
        folder=export_folder,
        fileFormat=file_format,
    )
    task.start()
    print(f"Exporting vector '{export_desc}' ({file_format}) to Drive [{export_folder}]...")
    return task


def export_image_to_asset(
    image: ee.Image,
    asset_path: str,
    desc: str,
    extent: ee.Geometry,
    epsg: str,
    scale: int,
) -> ee.batch.Task:
    """Export an Image to an Earth Engine Asset."""
    task = ee.batch.Export.image.toAsset(
        image=image,
        description=desc,
        assetId=asset_path + desc,
        region=extent,
        crs=epsg,
        scale=scale,
        maxPixels=1e13,
    )
    task.start()
    print(f"Exporting image '{desc}' to Asset [{asset_path}]...")
    return task


def export_image_to_drive(
    image: ee.Image,
    export_desc: str,
    extent: ee.Geometry,
    epsg: str,
    scale: int,
    export_folder: str = "UBC_LandCover_ML",
) -> ee.batch.Task:
    """Export a single Image to Google Drive as a GeoTIFF."""
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=export_desc,
        folder=export_folder,
        scale=scale,
        region=extent,
        crs=epsg,
        maxPixels=1e13,
    )
    task.start()
    print(f"Exporting '{export_desc}' to Drive [{export_folder}]...")
    return task


def export_imagecollection_to_drive(
    img_col: ee.ImageCollection,
    bands: list[str],
    desc: str,
    extent: ee.FeatureCollection | ee.Geometry,
    epsg: str,
    scale: int,
    folder: str = "UBC_LandCover_ML",
) -> list[ee.batch.Task]:
    """Export each image in an ImageCollection to Google Drive."""
    if isinstance(extent, ee.FeatureCollection):
        extent_geom = extent.geometry()
    elif isinstance(extent, ee.Geometry):
        extent_geom = extent
    else:
        raise ValueError("extent must be an ee.FeatureCollection or ee.Geometry.")

    num_imgs = img_col.size().getInfo()
    img_list = img_col.toList(num_imgs)
    tasks = []

    for i in range(num_imgs):
        img = ee.Image(img_list.get(i)).select(bands).toFloat()
        img_date = ee.Date(img.get("system:time_start")).format("YYYY_MM_dd").getInfo()
        img_desc = f"{desc}_{img_date}"

        task = ee.batch.Export.image.toDrive(
            image=img.clip(extent_geom),
            description=img_desc,
            folder=folder,
            scale=scale,
            region=extent_geom,
            crs=epsg,
            maxPixels=1e13,
        )
        task.start()
        print(f"Exporting '{img_desc}' to Drive [{folder}]...")
        tasks.append(task)

    return tasks
