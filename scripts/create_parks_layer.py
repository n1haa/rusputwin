"""Create parks.gpkg from the CSV registry and supplied park boundaries.

Existing GeoPackages are never overwritten, preserving manual edits. Use
--configure-only to reconnect an existing parks layer after rebuilding parks.qgz.
"""

import argparse
import csv
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pyogrio
import pyogrio.raw
import rasterio
import shapely
from create_parks_project import add_layer, elem
from pyproj import CRS, Transformer
from shapely.geometry import MultiPolygon, shape
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("id", "city", "name")
GPKG = ROOT / "data/parks.gpkg"
CSV = ROOT / "data/parks.csv"


def restore_csv():
    """Explicitly requested recovery from consistent per-park source metadata."""
    if CSV.exists():
        raise FileExistsError(f"Will not replace existing registry: {CSV}")
    records, sources = {}, []
    for path in sorted((ROOT / "data/processed").glob("*/*/*_metadata.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        row = dict(
            zip(FIELDS, (metadata["park_id"], metadata["city"], metadata["park_name"]), strict=True)
        )
        if row["id"] in records and row != records[row["id"]]:
            raise ValueError(f"Conflicting metadata for {row['id']}")
        records[row["id"]] = row
        sources.append(path.relative_to(ROOT).as_posix())
    if not records:
        raise ValueError("No metadata found for CSV recovery")
    with CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records.values())
    return sources


def combine_parts(geometries):
    """Return one valid MultiPolygon, retaining disconnected parts and holes."""
    if not geometries or any(
        g.is_empty or not g.is_valid or g.geom_type not in ("Polygon", "MultiPolygon")
        for g in geometries
    ):
        raise ValueError("Boundary must contain valid, nonempty Polygon/MultiPolygon geometries")
    combined = shapely.union_all(geometries)
    if combined.geom_type == "Polygon":
        combined = MultiPolygon([combined])
    if combined.geom_type != "MultiPolygon" or not combined.is_valid:
        raise ValueError("Could not combine park parts into a valid MultiPolygon")
    return combined


def create_layer():
    if GPKG.exists():
        raise FileExistsError("parks.gpkg already exists; preserve edits or use --configure-only")
    with CSV.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain id, city, name")
        rows = [{field: row[field] for field in FIELDS} for row in reader]
    if not rows or any(not value or not value.strip() for row in rows for value in row.values()):
        raise ValueError("CSV registry must contain nonempty id, city and name")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("CSV must have one row per unique park id")
    crs_set, geometries = set(), []
    for row in rows:
        park = row["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", park):
            raise ValueError(f"Unsupported boundary filename key: {park}")
        reference = next(p for p in (ROOT / "data/raw").glob("S2*/*B04_10m.jp2") if park in p.name)
        with rasterio.open(reference) as raster:
            crs = CRS.from_wkt(raster.crs.to_wkt())
        if not crs.is_projected or any(axis.unit_conversion_factor != 1 for axis in crs.axis_info):
            raise ValueError(f"B04 CRS must use metres: {park}")
        crs_set.add(crs.to_string())
        boundary = json.loads(
            (ROOT / f"data/boundaries/{park}.geojson").read_text(encoding="utf-8")
        )
        original = combine_parts([shape(feature["geometry"]) for feature in boundary["features"]])
        source_crs = boundary.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
        project = Transformer.from_crs(source_crs, crs, always_xy=True).transform
        geometry = transform(project, original)
        if not geometry.is_valid:
            raise ValueError(f"Invalid reprojected geometry: {park}")
        geometries.append(geometry)
    if len(crs_set) != 1:
        raise ValueError("A single GeoPackage layer needs one CRS; native B04 CRSs differ")
    crs = CRS.from_user_input(next(iter(crs_set)))
    pyogrio.raw.write(
        GPKG,
        geometry=shapely.to_wkb(geometries),
        field_data=[np.asarray([row[field] for row in rows], dtype=object) for field in FIELDS],
        fields=list(FIELDS),
        layer="parks",
        driver="GPKG",
        geometry_type="MultiPolygon",
        crs=crs.to_wkt(),
        layer_options={"FID": "fid", "GEOMETRY_NAME": "geom", "SPATIAL_INDEX": "YES"},
    )
    with sqlite3.connect(GPKG) as connection:
        connection.execute("CREATE UNIQUE INDEX parks_unique_id ON parks(id)")
        for event in ("INSERT", "UPDATE OF id"):
            suffix = "insert" if event == "INSERT" else "update"
            connection.execute(f"""
                CREATE TRIGGER parks_id_required_{suffix} BEFORE {event} ON parks
                WHEN NEW.id IS NULL OR trim(NEW.id) = ''
                BEGIN SELECT RAISE(ABORT, 'parks.id is required'); END
            """)
    meta, _, wkb, values = pyogrio.raw.read(GPKG, layer="parks")
    stored = shapely.from_wkb(wkb)
    if meta["geometry_type"] != "MultiPolygon" or len(stored) != len(rows):
        raise ValueError("GeoPackage type or feature count failed verification")
    for index, field in enumerate(FIELDS):
        if values[index].tolist() != [row[field] for row in rows]:
            raise ValueError(f"GeoPackage field mismatch: {field}")
    if not all(a.equals_exact(b, 0) for a, b in zip(geometries, stored, strict=True)):
        raise ValueError("GeoPackage geometry round trip failed")
    return {
        "crs": crs.to_string(),
        "feature_count": len(rows),
        "geometry_type": "MultiPolygon",
        "fields": list(FIELDS),
        "attribute_and_geometry_roundtrip": "pass",
        "parks": [
            {**row, "parts": len(geometry.geoms)}
            for row, geometry in zip(rows, stored, strict=True)
        ],
    }


def configure_project():
    info = pyogrio.read_info(GPKG, layer="parks")
    project_path = ROOT / "parks.qgz"
    with zipfile.ZipFile(project_path) as archive:
        members = {
            item.filename: (item, archive.read(item.filename)) for item in archive.infolist()
        }
    project_name = next(name for name in members if name.endswith(".qgs"))
    project = ET.fromstring(members[project_name][1])
    source = "./data/parks.gpkg|layername=parks"
    tree = project.find("layer-tree-group")
    existing = [
        layer
        for layer in project.findall("projectlayers/maplayer")
        if layer.findtext("datasource") == source
    ]
    if existing:
        layer = existing[0]
    else:
        layer = add_layer(
            project,
            tree,
            "parks",
            source,
            info["crs"],
            info["total_bounds"],
            vector=True,
            checked=True,
        )
        node = tree[-1]
        tree.remove(node)
        tree.insert(0, node)
    layer.set("readOnly", "0")
    layer.set("geometry", "Polygon")  # QGIS family; OGR provider reports MultiPolygon.
    layer_id = layer.findtext("id")
    for key in ("editable", "constraints", "previewExpression", "layerGeometryType"):
        old = layer.find(key)
        if old is not None:
            layer.remove(old)
    editable = elem(layer, "editable")
    for field in FIELDS:
        elem(editable, "field", name=field, editable="1")
    constraints = elem(layer, "constraints")
    elem(
        constraints,
        "constraint",
        field="id",
        constraints="3",
        notnull_strength="1",
        unique_strength="1",
        exp_strength="0",
    )
    elem(layer, "previewExpression", '"name"')
    elem(layer, "layerGeometryType", 2)
    old = project.find("snapping-settings")
    if old is not None:
        project.remove(old)
    snapping = elem(
        project,
        "snapping-settings",
        enabled="1",
        mode="3",
        type="1",
        tolerance="12",
        unit="1",
        **{
            "intersection-snapping": "0",
            "self-snapping": "1",
            "scaleDependencyMode": "0",
            "minScale": "0",
            "maxScale": "0",
        },
    )
    settings = elem(snapping, "individual-layer-settings")
    elem(
        settings,
        "layer-setting",
        id=layer_id,
        enabled="1",
        type="1",
        tolerance="12",
        units="1",
        minScale="0",
        maxScale="0",
    )
    for node in tree.findall(".//layer-tree-layer"):
        if node.get("id") == layer_id:
            node.set("checked", "Qt::Checked")
        elif node.get("source", "").endswith("_boundary_utm.geojson"):
            node.set("checked", "Qt::Unchecked")
    ET.indent(project)
    temporary = project_path.with_suffix(".qgz.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, (entry, content) in members.items():
            if name == project_name:
                content = ET.tostring(project, encoding="utf-8", xml_declaration=True)
            archive.writestr(entry, content)
    temporary.replace(project_path)
    return layer_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore-csv", action="store_true")
    parser.add_argument("--configure-only", action="store_true")
    args = parser.parse_args()
    provenance = restore_csv() if args.restore_csv else []
    report = {} if args.configure_only else create_layer()
    report["project_layer_id"] = configure_project()
    report.update(
        csv="data/parks.csv",
        geopackage="data/parks.gpkg",
        layer="parks",
        snapping="vertices of parks only, 12 screen pixels; self-snapping enabled",
        editing_session="requires running QGIS; scripts/start_parks_editing.py provided",
    )
    if provenance:
        report["csv_restored_from"] = provenance
    if not args.configure_only:
        (ROOT / "results/tables/parks_gpkg_validation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
