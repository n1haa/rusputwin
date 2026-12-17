"""Build parks.qgz and reproducible, native-B04-grid alignment review images.

Run with the repository Python environment. --download-basemap fetches only the
OSM tiles needed for the six review extents, caching them for subsequent runs.
No input rasters or supplied park boundaries are modified.
"""

import argparse
import copy
import io
import json
import math
import os
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds, transform_geom
from rasterio.windows import Window
from rasterio.windows import from_bounds as bounds_window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/qgis"
FIGURES = ROOT / "results/figures/qgis"
NAMES = {
    "kr_chistyakov": "Чистяковская роща",
    "kr_krasnodar": "Парк Краснодар",
    "kr_sun": "Солнечный остров",
    "ros_druzhba": "Парк Дружба",
    "ros_ostrovsky": "Парк Островского",
    "ros_revolution": "Парк Революции",
}


def elem(parent, tag, text=None, **attrs):
    node = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        node.text = str(text)
    return node


def srs(parent, crs, tag="srs"):
    crs = CRS.from_user_input(crs)
    ref = elem(elem(parent, tag), "spatialrefsys", nativeFormat="Wkt")
    for key, value in {
        "wkt": crs.to_wkt(),
        "proj4": crs.to_proj4(),
        "srsid": 0,
        "srid": crs.to_epsg(),
        "authid": crs.to_string(),
        "description": crs.to_string(),
        "projectionacronym": "longlat"
        if crs.is_geographic
        else "utm"
        if crs.to_epsg() == 32637
        else "merc",
        "ellipsoidacronym": "WGS84",
        "geographicflag": str(crs.is_geographic).lower(),
    }.items():
        elem(ref, key, value)


def extent(parent, bounds):
    node = elem(parent, "extent")
    for key, value in zip(("xmin", "ymin", "xmax", "ymax"), bounds, strict=True):
        elem(node, key, value)


def rel(path):
    return "./" + path.relative_to(ROOT).as_posix()


def write_rgb_vrt(path, reference, window):
    """Stack three source bands without scaling, interpolation or raster copies."""
    with rasterio.open(reference) as ref:
        width, height = int(window.width), int(window.height)
        transform = ref.window_transform(window)
        vrt = ET.Element("VRTDataset", rasterXSize=str(width), rasterYSize=str(height))
        elem(vrt, "SRS", ref.crs.to_wkt(), dataAxisToSRSAxisMapping="1,2")
        elem(vrt, "GeoTransform", ", ".join(map(str, transform.to_gdal())))
        arrays = []
        for index, (band, color) in enumerate(
            zip(("B04", "B03", "B02"), ("Red", "Green", "Blue"), strict=True), 1
        ):
            source_path = reference.with_name(reference.name.replace("B04_10m", band + "_10m"))
            with rasterio.open(source_path) as source:
                if (source.crs, source.transform, source.shape) != (
                    ref.crs,
                    ref.transform,
                    ref.shape,
                ) or source.dtypes != ("uint16",):
                    raise ValueError(f"Source grid/type mismatch: {source_path}")
                arrays.append(source.read(1, window=window))
            output_band = elem(vrt, "VRTRasterBand", dataType="UInt16", band=index)
            elem(output_band, "Description", band)
            elem(output_band, "ColorInterp", color)
            elem(output_band, "NoDataValue", 0)
            source = elem(output_band, "SimpleSource")
            elem(
                source,
                "SourceFilename",
                Path(os.path.relpath(source_path, path.parent)).as_posix(),
                relativeToVRT="1",
            )
            elem(source, "SourceBand", 1)
            elem(
                source,
                "SrcRect",
                xOff=int(window.col_off),
                yOff=int(window.row_off),
                xSize=width,
                ySize=height,
            )
            elem(source, "DstRect", xOff=0, yOff=0, xSize=width, ySize=height)
        ET.indent(vrt)
        ET.ElementTree(vrt).write(path, encoding="utf-8", xml_declaration=True)
        expected = np.stack(arrays)
        with rasterio.open(path) as check:
            if (
                check.crs != ref.crs
                or check.transform != transform
                or check.descriptions != ("B04", "B03", "B02")
                or not np.array_equal(check.read(), expected)
            ):
                raise ValueError(f"VRT does not reproduce original pixels: {path}")
        return expected


def save_rgb_style(layer, rgb_dn, path):
    """Store exact per-band 2/98 percentiles in the renderer and an external QML."""
    renderer = layer.find("pipe/rasterrenderer")
    renderer.attrib.update(type="multibandcolor", redBand="1", greenBand="2", blueBand="3")
    limits = []
    for data, color in zip(rgb_dn, ("red", "green", "blue"), strict=True):
        valid = data[data != 0]
        if valid.size == 0:
            raise ValueError("Cannot stretch a band containing only NoData")
        low, high = map(float, np.percentile(valid, [2, 98], method="linear"))
        if high <= low:
            raise ValueError("Cannot stretch a constant percentile range")
        contrast = renderer.find(color + "ContrastEnhancement")
        if contrast is None:
            contrast = elem(renderer, color + "ContrastEnhancement")
        contrast.clear()
        elem(contrast, "minValue", low)
        elem(contrast, "maxValue", high)
        elem(contrast, "algorithm", 1)
        limits.append((low, high))
    previous = renderer.find("minMaxOrigin")
    if previous is not None:
        renderer.remove(previous)
    origin = elem(renderer, "minMaxOrigin")
    for key, value in {
        "limits": "CumulativeCut",
        "extent": "WholeRaster",
        "statAccuracy": "Exact",
        "cumulativeCutLower": "0.02",
        "cumulativeCutUpper": "0.98",
        "stdDevFactor": "2",
    }.items():
        elem(origin, key, value)
    qml = ET.Element("qgis", version="3.40.0-Bratislava", styleCategories="Symbology")
    qml.append(copy.deepcopy(layer.find("pipe")))
    elem(qml, "blendMode", 0)
    ET.indent(qml)
    ET.ElementTree(qml).write(path, encoding="utf-8", xml_declaration=True)
    return np.asarray(limits)


def update_rgb_only():
    """Update RGB sources/styles while preserving the other project contents."""
    project_path = ROOT / "parks.qgz"
    with zipfile.ZipFile(project_path) as archive:
        members = {
            info.filename: (info, archive.read(info.filename)) for info in archive.infolist()
        }
    project_name = next(name for name in members if name.endswith(".qgs"))
    project = ET.fromstring(members[project_name][1])
    report = {
        "band_order": ["B04", "B03", "B02"],
        "percentiles": [2, 98],
        "statistics_extent": "entire park review window including 250 m context",
        "statistics_method": "exact per-band numpy linear percentiles; zero DN excluded",
        "source_values": "unchanged; all VRT pixels compared with source windows",
        "qgis_runtime_test": "not_run_qgis_not_installed",
        "parks": [],
    }
    for park in NAMES:
        layer = next(
            layer
            for layer in project.findall("projectlayers/maplayer")
            if Path(layer.findtext("datasource")).stem == park + "_rgb_native"
        )
        reference = next(p for p in (ROOT / "data/raw").glob("S2*/*B04_10m.jp2") if park in p.name)
        bounds = [
            float(layer.findtext("extent/" + key)) for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        with rasterio.open(reference) as ref:
            window = bounds_window(*bounds, ref.transform).round_offsets().round_lengths()
        vrt_path = OUT / f"{park}_rgb_native.vrt"
        data = write_rgb_vrt(vrt_path, reference, window)
        qml_path = vrt_path.with_suffix(".qml")
        limits = save_rgb_style(layer, data, qml_path)
        layer.find("datasource").text = rel(vrt_path)
        layer.find("layername").text = NAMES[park] + " — RGB VRT B04/B03/B02 · 2–98%"
        for node in project.findall(".//layer-tree-layer"):
            if node.get("id") == layer.findtext("id"):
                node.set("source", rel(vrt_path))
                node.set("name", layer.findtext("layername"))
        report["parks"].append(
            {
                "park_id": park,
                "vrt": rel(vrt_path),
                "qml": rel(qml_path),
                "per_band_min_max": limits.tolist(),
                "pixel_equality": "pass",
            }
        )
        print(f"{park}: VRT pixels verified, independent 2/98 limits {limits.tolist()}", flush=True)
    ET.indent(project)
    # Write atomically, retaining auxiliary files if present in the QGZ.
    temporary = project_path.with_suffix(".qgz.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, (info, content) in members.items():
            if name == project_name:
                content = ET.tostring(project, encoding="utf-8", xml_declaration=True)
            archive.writestr(info, content)
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid updated QGZ archive")
    temporary.replace(project_path)
    (ROOT / "results/tables/parks_rgb_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def add_layer(
    project,
    tree,
    name,
    source,
    crs,
    bounds,
    *,
    vector=False,
    rgb=False,
    checked=False,
    stretch=(0, 5000),
    xyz=False,
):
    layer_id = "layer_" + uuid.uuid5(uuid.NAMESPACE_URL, name + source).hex
    provider = "ogr" if vector else "wms" if xyz else "gdal"
    layer = elem(
        project.find("projectlayers"),
        "maplayer",
        type="vector" if vector else "raster",
        geometry="Polygon" if vector else "",
        hasScaleBasedVisibilityFlag="0",
        minScale="0",
        maxScale="0",
        autoRefreshEnabled="0",
        styleCategories="AllStyleCategories",
    )
    extent(layer, bounds)
    for key, value in {
        "id": layer_id,
        "datasource": source,
        "layername": name,
        "provider": provider,
    }.items():
        elem(layer, key, value)
    srs(layer, crs)
    elem(layer, "layerOpacity", 1)
    elem(layer, "blendMode", 0)
    if vector:
        renderer = elem(
            layer, "renderer-v2", type="singleSymbol", symbollevels="0", forceraster="0"
        )
        symbol = elem(
            elem(renderer, "symbols"),
            "symbol",
            name="0",
            type="fill",
            alpha="1",
            clip_to_extent="1",
        )
        style = elem(
            symbol, "layer", **{"class": "SimpleFill", "enabled": "1", "locked": "0", "pass": "0"}
        )
        for key, value in {
            "color": "255,220,0,0",
            "style": "no",
            "outline_color": "255,210,0,255",
            "outline_style": "solid",
            "outline_width": "0.65",
            "outline_width_unit": "MM",
            "joinstyle": "round",
        }.items():
            elem(style, "prop", k=key, v=value)
    else:
        pipe = elem(layer, "pipe")
        attrs = {
            "type": "singlebandcolordata" if xyz else "multibandcolor" if rgb else "singlebandgray",
            "opacity": "1",
            "alphaBand": "-1",
            "nodataColor": "",
        }
        if xyz:
            attrs["band"] = "1"
        elif rgb:
            attrs.update(redBand="1", greenBand="2", blueBand="3")
        else:
            attrs.update(grayBand="1", gradient="BlackToWhite")
        renderer = elem(pipe, "rasterrenderer", **attrs)
        elem(renderer, "rasterTransparency")
        if not xyz:
            for tag in (
                ["redContrastEnhancement", "greenContrastEnhancement", "blueContrastEnhancement"]
                if rgb
                else ["contrastEnhancement"]
            ):
                contrast = elem(renderer, tag)
                elem(contrast, "minValue", stretch[0])
                elem(contrast, "maxValue", stretch[1])
                elem(contrast, "algorithm", 1)
        elem(pipe, "brightnesscontrast", brightness="0", contrast="0", gamma="1")
        elem(pipe, "huesaturation", saturation="0", grayscaleMode="0", colorizeOn="0")
        elem(pipe, "rasterresampler", maxOversampling="2")
        elem(layer, "resamplingStage", "resamplingFilter")
    elem(
        tree,
        "layer-tree-layer",
        id=layer_id,
        name=name,
        source=source,
        providerKey=provider,
        checked="Qt::Checked" if checked else "Qt::Unchecked",
        expanded="0",
    )
    return layer


def osm_basemap(bounds, dst_crs, dst_transform, shape, download):
    """Cache a small OSM tile mosaic and warp it to the native metric review grid."""
    zoom = 16
    radius = 20037508.342789244
    size = 2 * radius / 2**zoom
    left, bottom, right, top = transform_bounds(dst_crs, "EPSG:3857", *bounds)
    x0, x1 = math.floor((left + radius) / size), math.floor((right + radius) / size)
    y0, y1 = math.floor((radius - top) / size), math.floor((radius - bottom) / size)
    mosaic = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3), dtype=np.uint8)
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            cached = OUT / "osm_tiles" / f"{zoom}_{x}_{y}.png"
            if not cached.exists():
                if not download:
                    raise RuntimeError("Basemap cache missing; run with --download-basemap")
                cached.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://tile.openstreetmap.org/{zoom}/{x}/{y}.png"
                request = Request(url, headers={"User-Agent": "rusputwin-parks-review/1.0"})
                with urlopen(request, timeout=30) as response:
                    data = response.read()
                Image.open(io.BytesIO(data)).verify()
                cached.write_bytes(data)
            mosaic[(y - y0) * 256 : (y - y0 + 1) * 256, (x - x0) * 256 : (x - x0 + 1) * 256] = (
                np.asarray(Image.open(cached).convert("RGB"))
            )
    src_transform = from_bounds(
        x0 * size - radius,
        radius - (y1 + 1) * size,
        (x1 + 1) * size - radius,
        radius - y0 * size,
        mosaic.shape[1],
        mosaic.shape[0],
    )
    destination = np.zeros((3, *shape), dtype=np.uint8)
    reproject(
        np.moveaxis(mosaic, 2, 0),
        destination,
        src_transform=src_transform,
        src_crs="EPSG:3857",
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
    )
    return destination


def main(download=False):
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    project = ET.Element(
        "qgis", version="3.40.0-Bratislava", projectname="Парки — проверка геопривязки"
    )
    elem(project, "homePath", path="")
    elem(project, "title", "Парки — исходные данные и проверка совмещения")
    tree = elem(project, "layer-tree-group", name="", checked="Qt::Checked", expanded="1")
    elem(project, "projectlayers")
    properties = elem(project, "properties")
    elem(elem(properties, "Paths"), "Absolute", "false", type="bool")
    elem(elem(properties, "SpatialRefSys"), "ProjectionsEnabled", 1, type="int")
    elem(elem(properties, "Measurement"), "DistanceUnits", "meters", type="QString")
    elem(properties.find("Measurement"), "AreaUnits", "m2", type="QString")
    report = {
        "project": "parks.qgz",
        "parks": [],
        "basemap_attribution": "© OpenStreetMap contributors; ODbL; https://www.openstreetmap.org/copyright",
        "qgis_runtime_test": "not_run_qgis_not_installed",
        "visual_review": "pending",
    }
    raw_sources = {}
    first_bounds = None
    crs_set = set()
    for park, name in NAMES.items():
        print(f"Preparing {park}", flush=True)
        raw_b04 = next(p for p in (ROOT / "data/raw").glob("S2*/*B04_10m.jp2") if park in p.name)
        boundary_path = ROOT / f"data/boundaries/{park}.geojson"
        boundary = json.loads(boundary_path.read_text(encoding="utf-8"))
        with rasterio.open(raw_b04) as ref:
            crs = ref.crs
            assert crs.is_projected and crs.linear_units_factor[1] == 1, (park, crs)
            assert ref.res == (10, 10), (park, ref.res)
            geometry = transform_geom("EPSG:4326", crs, boundary["features"][0]["geometry"])
            points = np.asarray(geometry["coordinates"][0])
            xmin, ymin = points.min(axis=0)
            xmax, ymax = points.max(axis=0)
            win = bounds_window(xmin - 250, ymin - 250, xmax + 250, ymax + 250, ref.transform)
            col, row = math.floor(win.col_off), math.floor(win.row_off)
            win = Window(
                col,
                row,
                math.ceil(win.col_off + win.width) - col,
                math.ceil(win.row_off + win.height) - row,
            )
            transform = ref.window_transform(win)
            shape = (int(win.height), int(win.width))
            bounds = rasterio.windows.bounds(win, ref.transform)
            raw_sources[raw_b04.parent] = (crs, tuple(ref.bounds))
            crs_set.add(crs.to_string())
            if first_bounds is None:
                first_bounds = bounds
            rgb_path = OUT / f"{park}_rgb_native.vrt"
            rgb_dn = write_rgb_vrt(rgb_path, raw_b04, win)
            aligned = []
            for path in sorted((ROOT / "data/native_dn" / park).rglob("*.tif")) + sorted(
                (ROOT / "data/processed" / park).rglob("*.tif")
            ):
                with rasterio.open(path) as ds:
                    offset = (~ref.transform) * (ds.transform.c, ds.transform.f)
                    ok = (
                        ds.crs == crs
                        and ds.res == ref.res
                        and ds.transform.b == 0
                        and ds.transform.d == 0
                        and ds.transform.e == ref.transform.e
                        and all(abs(v - round(v)) < 1e-7 for v in offset)
                    )
                    assert ok, f"Grid mismatch: {path}"
                    aligned.append(rel(path))
            native_boundary = OUT / f"{park}_boundary_utm.geojson"
            native_boundary.write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "crs": {"type": "name", "properties": {"name": crs.to_string()}},
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"park_id": park, "name": name},
                                "geometry": geometry,
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            # Use a finer display-only grid for the cached map; processing retains B04's grid.
            map_shape = (shape[0] * 2, shape[1] * 2)
            map_transform = transform * rasterio.Affine.scale(0.5, 0.5)
            basemap = osm_basemap(bounds, crs, map_transform, map_shape, download)
            map_path = OUT / f"{park}_osm.tif"
            with rasterio.open(
                map_path,
                "w",
                driver="GTiff",
                width=map_shape[1],
                height=map_shape[0],
                count=3,
                dtype="uint8",
                crs=crs,
                transform=map_transform,
                compress="deflate",
            ) as dst:
                dst.write(basemap)
                dst.update_tags(
                    attribution=report["basemap_attribution"],
                    purpose="Display only; not an analysis grid",
                )
            group = elem(
                tree,
                "layer-tree-group",
                name=f"{name} · {park} · {crs.to_string()}",
                checked="Qt::Checked",
                expanded="0",
            )
            add_layer(
                project,
                group,
                name + " — граница (метры)",
                rel(native_boundary),
                crs,
                (xmin, ymin, xmax, ymax),
                vector=True,
                checked=True,
            )
            geo_coords = np.asarray(boundary["features"][0]["geometry"]["coordinates"][0])
            add_layer(
                project,
                group,
                name + " — исходная граница WGS 84",
                rel(boundary_path),
                "EPSG:4326",
                (*geo_coords.min(axis=0), *geo_coords.max(axis=0)),
                vector=True,
            )
            rgb_layer = add_layer(
                project,
                group,
                name + " — RGB VRT B04/B03/B02 · 2–98%",
                rel(rgb_path),
                crs,
                bounds,
                rgb=True,
                checked=True,
            )
            limits = save_rgb_style(rgb_layer, rgb_dn, rgb_path.with_suffix(".qml"))
            for path in sorted((ROOT / "data/native_dn" / park).rglob("*.tif")):
                with rasterio.open(path) as ds:
                    add_layer(project, group, path.stem, rel(path), ds.crs, tuple(ds.bounds))
            add_layer(
                project,
                group,
                name + " — OpenStreetMap (локальная подложка)",
                rel(map_path),
                crs,
                bounds,
                rgb=True,
                checked=True,
                stretch=(0, 255),
            )
            low, high = limits[:, 0], limits[:, 1]
            display = np.clip((np.moveaxis(rgb_dn, 0, 2).astype(float) - low) / (high - low), 0, 1)
            fig, axes = plt.subplots(1, 3, figsize=(18, 7), constrained_layout=True)
            im_extent = (bounds[0], bounds[2], bounds[1], bounds[3])
            for ax in axes:
                ax.set_aspect("equal")
                ax.ticklabel_format(useOffset=False, style="plain")
                ax.tick_params(labelsize=7)
            axes[0].imshow(display, extent=im_extent, interpolation="nearest")
            axes[1].imshow(np.moveaxis(basemap, 0, 2), extent=im_extent)
            axes[2].imshow(display, extent=im_extent, interpolation="nearest")
            axes[2].imshow(np.moveaxis(basemap, 0, 2), extent=im_extent, alpha=0.4)
            for ax, title in zip(
                axes,
                ["Sentinel-2 · 24.08.2026 · 10 м", "OpenStreetMap", "Наложение: карта 40%"],
                strict=True,
            ):
                ax.plot(points[:, 0], points[:, 1], color="#ffce00", lw=1.2)
                ax.set_title(title)
                ax.set_xlabel("E, м")
            axes[0].set_ylabel("N, м")
            fig.suptitle(
                f"{name} — {crs.to_string()}\n"
                "© OpenStreetMap contributors · карта для проверки, не для обработки",
                fontsize=13,
            )
            preview = FIGURES / f"{park}_alignment.png"
            fig.savefig(preview, dpi=130)
            plt.close(fig)
            report["parks"].append(
                {
                    "park_id": park,
                    "name": name,
                    "reference_b04": rel(raw_b04),
                    "processing_crs": crs.to_string(),
                    "resolution_m": list(ref.res),
                    "source_transform": list(ref.transform)[:6],
                    "review_transform": list(transform)[:6],
                    "aligned_raster_count": len(aligned),
                    "aligned_rasters": aligned,
                    "preview": rel(preview),
                    "review_bounds": list(bounds),
                    "native_grid_check": "pass",
                    "rgb_source_grids": "identical",
                    "visual_review": "pending",
                }
            )
    originals = elem(
        tree,
        "layer-tree-group",
        name="Исходные сцены Sentinel-2 · полные гранулы",
        checked="Qt::Unchecked",
        expanded="0",
    )
    for directory in raw_sources:
        group = elem(
            originals,
            "layer-tree-group",
            name=directory.name,
            checked="Qt::Unchecked",
            expanded="0",
        )
        for path in sorted(directory.glob("*.jp2")):
            with rasterio.open(path) as ds:
                add_layer(
                    project,
                    group,
                    path.stem,
                    rel(path),
                    ds.crs,
                    tuple(ds.bounds),
                    stretch=(0, 11) if "SCL" in path.name else (0, 5000),
                )
    background = elem(
        tree,
        "layer-tree-group",
        name="Онлайн-подложка · © OpenStreetMap contributors",
        checked="Qt::Checked",
        expanded="0",
    )
    add_layer(
        project,
        background,
        "OpenStreetMap · онлайн",
        "type=xyz&url=https://tile.openstreetmap.org/%7Bz%7D/%7Bx%7D/%7By%7D.png&zmin=0&zmax=19",
        "EPSG:3857",
        (-20037508, -20037508, 20037508, 20037508),
        xyz=True,
        checked=True,
    )
    # All current parks use the same CRS, verified from each original B04.
    assert len(crs_set) == 1, "Different native CRSs: choose a display CRS explicitly"
    project_crs = next(iter(crs_set))
    srs(project, project_crs, "projectCrs")
    canvas = elem(project, "mapcanvas", name="theMapCanvas", annotationsVisible="1")
    elem(canvas, "units", "meters")
    extent(canvas, first_bounds)
    elem(canvas, "rotation", 0)
    elem(canvas, "projections", 1)
    srs(canvas, project_crs, "destinationsrs")
    elem(tree, "custom-order", enabled="0")
    elem(project, "layerorder")
    ET.indent(project)
    payload = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<!DOCTYPE qgis PUBLIC "http://mrcc.com/qgis.dtd" "SYSTEM">\n'
        + ET.tostring(project, encoding="utf-8")
    )
    with zipfile.ZipFile(ROOT / "parks.qgz", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("parks.qgs", payload)
    # Check every local layer reference from the actual serialized project.
    with zipfile.ZipFile(ROOT / "parks.qgz") as archive:
        loaded = ET.fromstring(archive.read("parks.qgs"))
    for layer in loaded.findall("projectlayers/maplayer"):
        source = layer.findtext("datasource")
        if layer.findtext("provider") != "wms":
            assert source.startswith("./") and (ROOT / source).is_file(), source
    report["layer_count"] = len(loaded.findall("projectlayers/maplayer"))
    report["relative_paths_check"] = "pass"
    (ROOT / "results/tables/parks_project_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Created parks.qgz: {report['layer_count']} layers; "
        "all local sources relative and present",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-basemap", action="store_true")
    parser.add_argument("--rgb-only", action="store_true", help="Update existing RGB layers only")
    args = parser.parse_args()
    if args.rgb_only:
        update_rgb_only()
    else:
        main(args.download_basemap)
