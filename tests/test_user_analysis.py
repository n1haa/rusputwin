"""Проверки реальных GeoTIFF в пользовательском NDVI-анализе и HTTP API."""

import json
from dataclasses import asdict
from io import BytesIO
from uuid import UUID, uuid4

import numpy as np
import pytest
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_origin

from rusputwin.backend import analysis, recalculations

TRANSFORM = from_origin(400_000, 5_200_000, 10, 10)


def tiff(
    values,
    *,
    dtype="float32",
    crs="EPSG:32637",
    transform=TRANSFORM,
    nodata=None,
    tags=None,
    description=None,
    scales=None,
    count=1,
):
    array = np.asarray(values, dtype=dtype)
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=array.shape[1],
            height=array.shape[0],
            count=count,
            dtype=array.dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
        ) as dst:
            for index in range(1, count + 1):
                dst.write(array, index)
            if tags:
                dst.update_tags(**tags)
            if description:
                dst.set_band_description(1, description)
            if scales:
                dst.scales = (scales,)
        return memory.read()


def bands(**kwargs):
    return {
        "B04": tiff([[0.2, 0.3], [0.2, 0]], **kwargs),
        "B08": tiff([[0.6, 0.3], [0.8, 0]], **kwargs),
    }


def run(store, files, threshold=0.3):
    return analysis.analyze_uploads(
        store, {field: BytesIO(data) for field, data in files.items()}, threshold
    )


def test_whole_image_without_scl(tmp_path):
    result = run(tmp_path, bands())
    assert result.threshold == 0.3
    assert (result.total_pixels, result.valid_pixels, result.green_pixels) == (4, 3, 2)
    assert (result.other_pixels, result.missing_pixels) == (1, 1)
    assert result.green_pct == pytest.approx(200 / 3)
    assert result.mean_ndvi == pytest.approx((0.5 + 0.6) / 3)
    assert result.coverage_pct == 75
    assert result.area_ha == pytest.approx(0.04)
    assert result.green_ha == pytest.approx(0.02)
    assert result.other_ha == pytest.approx(0.01)
    assert result.missing_ha == pytest.approx(0.01)
    assert result.pixel_area_m2 == 100
    assert not result.scl_used and not result.boundary_used
    assert any("облака" in warning for warning in result.warnings)
    assert set(result.images) == {"ndvi", "mask"}
    UUID(result.id)
    folder = tmp_path / result.id
    assert {p.name for p in folder.iterdir()} == {"result.json", "ndvi.png", "mask.png", "ndvi.npz"}
    assert json.loads((folder / "result.json").read_text(encoding="utf-8")) == asdict(result)
    with Image.open(folder / "mask.png") as image:
        assert image.mode == "RGBA" and image.size == (2, 2)
        assert image.getpixel((0, 0)) == (39, 131, 79, 255)
        assert image.getpixel((1, 0)) == (213, 213, 213, 255)
        assert image.getpixel((1, 1)) == (85, 85, 85, 255)


def test_scl_boundary_and_rgb(tmp_path):
    files = bands() | {
        "B02": tiff([[0.1, 0.2], [0.1, 0.2]]),
        "B03": tiff([[0.1, 0.2], [0.1, 0.2]]),
        "SCL": tiff([[4, 9], [6, 7]], dtype="uint8"),
        "boundary": tiff([[1, 1], [1, 0]], dtype="uint8"),
    }
    result = run(tmp_path, files, threshold=0.55)
    assert result.boundary_used and result.scl_used
    assert (result.total_pixels, result.valid_pixels, result.green_pixels) == (3, 2, 1)
    assert result.green_pct == 50
    assert result.mean_ndvi == pytest.approx(0.55)
    assert result.coverage_pct == pytest.approx(200 / 3)
    assert result.area_ha == pytest.approx(0.03)
    assert result.missing_ha == pytest.approx(0.01)
    assert not result.warnings
    assert set(result.images) == {"rgb", "ndvi", "mask"}
    for name in result.images:
        with Image.open(tmp_path / result.id / f"{name}.png") as image:
            assert image.size == (2, 2)
            assert image.getpixel((1, 1))[3] == 0


def test_nodata_and_empty_quality_result(tmp_path):
    files = {
        "B04": tiff([[0.2, -9999], [0.2, 0]], nodata=-9999),
        "B08": tiff([[0.6, 0.5], [0.8, 0]]),
        "SCL": tiff([[9, 4], [255, 4]], dtype="uint8", nodata=255),
    }
    result = run(tmp_path, files)
    assert result.valid_pixels == 0
    assert result.green_pct is result.mean_ndvi is result.green_ha is result.other_ha is None
    assert result.coverage_pct == 0
    assert result.missing_ha == result.area_ha
    assert len(result.warnings) == 1


@pytest.mark.parametrize(
    ("crs", "transform"),
    [
        ("EPSG:4326", from_origin(39, 47, 0.0001, 0.0001)),
        ("EPSG:3857", TRANSFORM),
        ("EPSG:2263", TRANSFORM),
    ],
)
def test_area_not_inferred_from_unsupported_crs(tmp_path, crs, transform):
    result = run(tmp_path, bands(crs=crs, transform=transform))
    assert result.green_pct == pytest.approx(200 / 3)
    assert result.pixel_area_m2 is result.area_ha is result.green_ha is result.missing_ha is None
    assert any("Площадь" in warning for warning in result.warnings)


def test_missing_rgb_partner_does_not_change_ndvi(tmp_path):
    result = run(tmp_path, bands() | {"B02": tiff([[0.1, 0.1], [0.1, 0.1]])})
    assert "rgb" not in result.images
    assert result.valid_pixels == 3
    assert any("RGB" in warning for warning in result.warnings)


@pytest.mark.parametrize(
    ("field", "payload", "message"),
    [
        ("B04", b"", "пустой файл"),
        ("B08", b"not a raster", "GeoTIFF"),
        ("B08", tiff([[0.1, 0.2]], count=2), "одноканальный"),
        ("B08", tiff([[0.2, 0.3]], crs=None), "CRS"),
        ("B08", tiff([[0.2, 0.3]], transform=Affine.identity()), "привязка"),
        ("B08", tiff([[0.2, 0.3]], dtype="uint16"), "DN"),
        ("B08", tiff([[4000, 3000], [1, 2]]), "DN"),
        ("B08", tiff([[0.2, 0.3]], tags={"REPRESENTATION": "original_L2A_DN"}), "DN"),
        ("B08", tiff([[0.2, 0.3]], scales=0.0001), "scale/offset"),
        ("B08", tiff([[0.2, 0.3]], description="B04"), "другой канал"),
        ("B08", tiff([[0.2, 0.3], [0.4, 0.5]], tags={"BAND": "B04"}), "тег BAND"),
        ("B08", tiff([[0.2, 0.3]]), "сетк"),
        ("B08", tiff([[0.2, 0.3], [0.4, 0.5]], crs="EPSG:32638"), "сетк"),
        (
            "B08",
            tiff([[0.2, 0.3], [0.4, 0.5]], transform=from_origin(400_005, 5_200_000, 10, 10)),
            "сетк",
        ),
        ("SCL", tiff([[4, 99], [4, 5]], dtype="uint8"), "коды"),
        ("SCL", tiff([[4, 4.5], [4, 5]]), "коды"),
        ("SCL", tiff([[4, 4]], dtype="uint8"), "сетк"),
        ("boundary", tiff([[0, 0], [0, 0]], dtype="uint8"), "пустая"),
        ("boundary", tiff([[1, 2], [1, 0]], dtype="uint8"), "коды"),
        ("boundary", tiff([[1, 0], [1, 0]], dtype="uint8", nodata=1), "NoData"),
    ],
)
def test_invalid_rasters_cleaned(tmp_path, field, payload, message):
    with pytest.raises(analysis.InvalidInput, match=message):
        run(tmp_path, bands() | {field: payload})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_bad_threshold(tmp_path, threshold):
    with pytest.raises(analysis.InvalidInput, match="threshold"):
        run(tmp_path, bands(), threshold)
    assert not list(tmp_path.iterdir())


def test_limits_and_missing_channels(tmp_path, monkeypatch):
    with pytest.raises(analysis.InvalidInput, match="Требуются"):
        run(tmp_path, {"B04": bands()["B04"]})
    monkeypatch.setattr(analysis, "MAX_FILE_BYTES", 10)
    with pytest.raises(analysis.UploadTooLarge):
        run(tmp_path, bands())
    monkeypatch.setattr(analysis, "MAX_FILE_BYTES", 32 * 1024**2)
    monkeypatch.setattr(analysis, "MAX_PIXELS", 3)
    with pytest.raises(analysis.InvalidInput, match="размер растра"):
        run(tmp_path, bands())
    assert not list(tmp_path.iterdir())


def test_unique_results_and_no_overwrite(tmp_path):
    first = run(tmp_path, bands())
    snapshot = (tmp_path / first.id / "result.json").read_bytes()
    second = run(tmp_path, bands(), 0.9)
    assert first.id != second.id
    assert first.green_pixels == 2 and second.green_pixels == 0
    assert (tmp_path / first.id / "result.json").read_bytes() == snapshot
    assert {p.name for p in tmp_path.iterdir()} == {first.id, second.id}


@pytest.fixture
def api_client(tmp_path):
    from shutil import copy2

    from fastapi.testclient import TestClient

    from rusputwin.backend.main import create_app
    from rusputwin.utils.paths import project_root

    for relative in (
        "frontend/data/parks.json",
        "data/parks.csv",
        "frontend/images/ros_druzhba/mask.png",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(project_root() / relative, target)
    with TestClient(create_app(tmp_path)) as client:
        yield client


def multipart(files):
    return {field: (f"{field}.tif", data, "image/tiff") for field, data in files.items()}


def test_api_create_get_delete_and_isolation(api_client, tmp_path):
    store = tmp_path / "data/user_analyses"
    baseline = api_client.get("/api/parks").json()
    park_image = tmp_path / "frontend/images/ros_druzhba/mask.png"
    before_image = park_image.read_bytes()
    before_json = (tmp_path / "frontend/data/parks.json").read_bytes()
    files = multipart(bands())
    files["B04"] = ("../../parks.json.tif", bands()["B04"], "application/octet-stream")
    response = api_client.post("/api/analyses", files=files, data={"threshold": "0.55"})
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["green_pixels"] == 1
    identifier = result["id"]
    assert api_client.get(f"/api/analyses/{identifier}").json() == result
    for url in result["images"].values():
        image = api_client.get(url)
        assert image.status_code == 200 and image.headers["content-type"] == "image/png"
        with Image.open(BytesIO(image.content)) as png:
            assert png.size == (2, 2)
    assert api_client.get(f"/api/analyses/{identifier}/images/rgb.png").status_code == 404
    assert api_client.get(f"/api/analyses/{identifier}/images/B04.tif").status_code in (404, 422)
    assert {p.name for p in store.iterdir()} == {identifier}
    assert api_client.get("/api/parks").json() == baseline
    assert park_image.read_bytes() == before_image
    assert (tmp_path / "frontend/data/parks.json").read_bytes() == before_json
    assert api_client.delete(f"/api/analyses/{identifier}").status_code == 204
    assert api_client.get(f"/api/analyses/{identifier}").status_code == 404
    assert api_client.delete(f"/api/analyses/{identifier}").status_code == 404
    assert api_client.get(f"/api/analyses/{uuid4()}").status_code == 404
    assert not list(store.iterdir())


def test_recalculate_uses_saved_ndvi_and_preserves_original(api_client, tmp_path, monkeypatch):
    files = bands() | {
        "SCL": tiff([[4, 9], [6, 4]], dtype="uint8"),
        "boundary": tiff([[1, 1], [1, 0]], dtype="uint8"),
    }
    upload = api_client.post("/api/analyses", files=multipart(files))
    assert upload.status_code == 201
    original = upload.json()
    base = f"/api/analyses/{original['id']}"
    folder = tmp_path / "data/user_analyses" / original["id"]
    snapshot = {path.name: path.read_bytes() for path in folder.iterdir()}

    def unexpected(*args, **kwargs):
        pytest.fail("Пересчёт не должен читать GeoTIFF или вычислять NDVI заново")

    monkeypatch.setattr(analysis, "_read_raster", unexpected)
    monkeypatch.setattr(analysis, "calculate_ndvi", unexpected)
    counts = []
    for step in range(21):
        threshold = step / 20
        response = api_client.post(f"{base}/recalculate", json={"threshold": threshold})
        assert response.status_code == 200, response.text
        variant = response.json()
        counts.append(variant["green_pixels"])
        assert variant["threshold"] == threshold
        for field in ("valid_pixels", "missing_pixels", "mean_ndvi", "coverage_pct"):
            assert variant[field] == original[field]
        assert variant["images"]["ndvi"] == original["images"]["ndvi"]
        if threshold == 0.6:
            assert variant["green_pixels"] == 0  # NDVI == 0.6 относится к классу 0.
            with Image.open(BytesIO(api_client.get(variant["images"]["mask"]).content)) as png:
                assert png.getpixel((0, 0)) == (213, 213, 213, 255)
                assert png.getpixel((1, 0)) == (85, 85, 85, 255)
                assert png.getpixel((1, 1))[3] == 0
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == 2 and counts[-1] == 0

    reset = api_client.post(f"{base}/recalculate", json={"threshold": 0.3}).json()
    assert reset["green_pixels"] == original["green_pixels"]
    assert api_client.get(reset["images"]["mask"]).content == snapshot["mask.png"]
    assert len(list((folder / "recalculations").iterdir())) == 21
    assert api_client.get(base).json() == original
    assert all((folder / name).read_bytes() == contents for name, contents in snapshot.items())
    assert api_client.get(f"{base}/images/ndvi.npz").status_code == 422
    assert api_client.delete(base).status_code == 204
    assert api_client.get(reset["images"]["mask"]).status_code == 404


def test_recalculation_errors_leave_upload_usable(api_client, tmp_path):
    upload = api_client.post("/api/analyses", files=multipart(bands())).json()
    base = f"/api/analyses/{upload['id']}"
    archive = tmp_path / "data/user_analyses" / upload["id"] / "ndvi.npz"
    for payload in ({}, {"threshold": -0.05}, {"threshold": 1.05}, {"threshold": "0.3"}):
        assert api_client.post(f"{base}/recalculate", json=payload).status_code == 422
    unknown = api_client.post(f"/api/analyses/{uuid4()}/recalculate", json={"threshold": 0})
    assert unknown.status_code == 404
    archive.unlink()
    assert api_client.post(f"{base}/recalculate", json={"threshold": 0}).status_code == 409
    archive.write_bytes(b"corrupt")
    assert api_client.post(f"{base}/recalculate", json={"threshold": 0}).status_code == 500
    assert api_client.get(base).json() == upload


def test_unsaved_recalculation_can_be_retried(api_client, tmp_path, monkeypatch):
    upload = api_client.post("/api/analyses", files=multipart(bands())).json()
    base = f"/api/analyses/{upload['id']}"
    store = tmp_path / "data/user_analyses" / upload["id"] / "recalculations"

    def failed_write(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(recalculations, "save_json", failed_write)
        assert api_client.post(f"{base}/recalculate", json={"threshold": 0.6}).status_code == 500
    assert not list(store.iterdir())
    assert api_client.get(base).json() == upload
    assert api_client.post(f"{base}/recalculate", json={"threshold": 0.6}).status_code == 200


def test_api_invalid_inputs(api_client, tmp_path):
    for files, data in (
        (multipart({"B04": bands()["B04"]}), {}),
        (multipart(bands() | {"SCL": b"broken"}), {}),
        (multipart(bands()), {"threshold": "nan"}),
        (multipart(bands()), {"threshold": "no"}),
        (multipart(bands() | {"unknown": b"bad"}), {}),
        (multipart(bands()) | {"B04": ("image.png", b"bad", "image/png")}, {}),
    ):
        response = api_client.post("/api/analyses", files=files, data=data)
        assert response.status_code == 422, response.text
    repeated = list(multipart(bands()).items()) + [("B04", ("other.tif", b"bad", "image/tiff"))]
    assert api_client.post("/api/analyses", files=repeated).status_code == 422
    assert api_client.post("/api/analyses", json={}).status_code == 415
    assert (
        api_client.post(
            "/api/analyses",
            content=b"--bad\r\n",
            headers={"content-type": "multipart/form-data; boundary=bad"},
        ).status_code
        == 400
    )
    store = tmp_path / "data/user_analyses"
    assert not store.exists() or not list(store.iterdir())


def test_api_limits_and_openapi(api_client, monkeypatch):
    monkeypatch.setattr(analysis, "MAX_FILE_BYTES", 10)
    assert api_client.post("/api/analyses", files=multipart(bands())).status_code == 413
    monkeypatch.setattr(analysis, "MAX_REQUEST_BYTES", 30)
    assert api_client.post("/api/analyses", files=multipart(bands())).status_code == 413
    # Ограничение применяется и при потоковой загрузке без Content-Length.
    response = api_client.post(
        "/api/analyses",
        content=iter([b"--test\r\n", b"a" * 50]),
        headers={"content-type": "multipart/form-data; boundary=test"},
    )
    assert response.status_code == 413
    schema = api_client.get("/openapi.json").json()["paths"]["/api/analyses"]["post"]
    assert schema["requestBody"]["content"]["multipart/form-data"]["schema"]["required"] == [
        "B04",
        "B08",
    ]
