"""Проверки FastAPI на существующем экспорте и изолированных копиях данных."""

import json
from io import BytesIO
from os import utime
from pathlib import Path
from shutil import copy2

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from rusputwin.analytics.catalog import PROJECT_PARK_COUNT, read_parks
from rusputwin.backend.main import create_app
from rusputwin.data.storage import save_json
from rusputwin.utils.paths import project_root

STATISTICS = Path("frontend/data/parks.json")
CATALOG = Path("data/parks.csv")


@pytest.fixture
def isolated_root(tmp_path: Path) -> Path:
    for relative in (STATISTICS, CATALOG):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(project_root() / relative, target)
    return tmp_path


def test_health() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_parks_matches_current_export() -> None:
    root = project_root()
    expected = json.loads((root / STATISTICS).read_text(encoding="utf-8"))
    with TestClient(create_app()) as client:
        response = client.get("/api/parks")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == expected
    assert len(expected) == PROJECT_PARK_COUNT
    assert {park["id"] for park in expected} == set(read_parks(root / CATALOG))


def test_park_details_and_unknown_id() -> None:
    with TestClient(create_app()) as client:
        for park in client.get("/api/parks").json():
            response = client.get(f"/api/parks/{park['id']}")
            assert response.status_code == 200
            assert response.json() == park
        assert client.get("/api/parks/not-a-park").status_code == 404
        assert client.get("/api/not-an-endpoint").status_code == 404


def test_frontend_and_openapi_are_served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = project_root()
    monkeypatch.chdir(tmp_path)
    with TestClient(create_app()) as client:
        for relative in (
            "index.html",
            "style.css",
            "script.js",
            "analysis.js",
            "threshold.js",
            "data/parks.json",
            "data/parks.demo.json",
            "images/ros_druzhba/rgb.png",
            "images/ros_druzhba/ndvi.png",
            "images/ros_druzhba/mask.png",
        ):
            response = client.get(f"/{relative}")
            assert response.status_code == 200, relative
            assert response.content == (root / "frontend" / relative).read_bytes()
        for path in ("/", "/?demo=1"):
            assert client.get(path).content == (root / "frontend/index.html").read_bytes()
        assert client.get("/docs").status_code == 200
        spec = client.get("/openapi.json").json()
        assert {"/api/health", "/api/parks", "/api/parks/{park_id}"} <= set(spec["paths"])
        assert client.get("/README.md").status_code == 404
        assert client.get("/data/parks.csv").status_code == 404


def test_published_png_refreshes_even_with_previous_cache_validators(isolated_root: Path) -> None:
    url = "/images/ros_druzhba/mask.png"
    path = isolated_root / "frontend" / url.lstrip("/")
    path.parent.mkdir(parents=True)
    mtime = 1_800_000_000
    with TestClient(create_app(isolated_root)) as client:
        Image.new("RGB", (4, 4), "red").save(path)
        utime(path, (mtime, mtime))
        first = client.get(url)
        assert first.status_code == 200 and first.headers["cache-control"] == "no-store"
        Image.new("RGB", (4, 4), "blue").save(path)
        utime(path, (mtime, mtime))
        second = client.get(url, headers={"If-Modified-Since": first.headers["last-modified"]})
        assert second.status_code == 200 and second.headers["cache-control"] == "no-store"
        with Image.open(BytesIO(second.content)) as updated:
            assert updated.getpixel((0, 0)) == (0, 0, 255)
        assert client.head(url).status_code == 200


def test_updated_export_is_read_without_restarting(isolated_root: Path) -> None:
    path = isolated_root / STATISTICS
    payload = json.loads(path.read_text(encoding="utf-8"))
    with TestClient(create_app(isolated_root)) as client:
        assert client.get("/api/parks").json() == payload
        payload[0].update(
            coverage_pct=0.0,
            missing_ha=payload[0]["area_ha"],
            green_ha=None,
            other_ha=None,
            green_pct=None,
            mean_ndvi=None,
        )
        # Заменяем только копию экспорта, как при публикации нового расчёта.
        save_json(path, payload)
        assert client.get("/api/parks").json() == payload
        assert client.get(f"/api/parks/{payload[0]['id']}").json() == payload[0]


def test_park_recalculation_for_all_six_parks(isolated_root: Path) -> None:
    root = project_root()
    sources = {}
    with TestClient(create_app(isolated_root)) as client:
        parks = client.get("/api/parks").json()
        for park in parks:
            park_id = park["id"]
            for path in (
                f"results/{park_id}/park.tif",
                f"results/{park_id}/ndvi.tif",
                f"frontend/images/{park_id}/mask.png",
            ):
                target = isolated_root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(root / path, target)
                sources[target] = target.read_bytes()
            counts = []
            for step in range(21):
                threshold = step / 20
                response = client.post(
                    f"/api/parks/{park_id}/recalculate", json={"threshold": threshold}
                )
                assert response.status_code == 200, (park_id, response.text)
                variant = response.json()
                counts.append(variant["green_pixels"])
                assert variant["threshold"] == threshold
                for field in ("mean_ndvi", "coverage_pct", "area_ha", "missing_ha"):
                    assert variant[field] == pytest.approx(park[field])
                assert variant["green_pixels"] + variant["other_pixels"] == variant["valid_pixels"]
                if threshold == 0.3:
                    for field in ("green_ha", "other_ha", "green_pct"):
                        assert variant[field] == pytest.approx(park[field])
                    image = client.get(variant["images"]["mask"])
                    assert image.status_code == 200
                    with (
                        Image.open(BytesIO(image.content)) as mask,
                        Image.open(root / f"frontend/images/{park_id}/mask.png") as original,
                    ):
                        assert mask.size == original.size and mask.tobytes() == original.tobytes()
            assert counts == sorted(counts, reverse=True)
            assert counts[0] > counts[-1] == 0
        assert client.get("/api/parks").json() == parks
    assert all(path.read_bytes() == contents for path, contents in sources.items())
    assert len(list((isolated_root / "data/park_recalculations").glob("*/*/result.json"))) == 6 * 21


def test_park_recalculation_reports_missing_sources_and_invalid_input(isolated_root: Path) -> None:
    with TestClient(create_app(isolated_root)) as client:
        unknown = client.post("/api/parks/unknown/recalculate", json={"threshold": 0.3})
        assert unknown.status_code == 404
        endpoint = "/api/parks/ros_druzhba/recalculate"
        assert client.post(endpoint, json={"threshold": 1.05}).status_code == 422
        assert (
            client.post(
                endpoint,
                content='{"threshold": 1e309}',
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )
        assert client.post(endpoint, json={"threshold": 0.3}).status_code == 503
        assert client.get("/api/parks/ros_druzhba").status_code == 200
    assert not (isolated_root / "data/park_recalculations").exists()


@pytest.mark.parametrize("problem", ["missing", "malformed", "incomplete", "duplicate", "catalog"])
def test_unavailable_statistics(isolated_root: Path, problem: str) -> None:
    path = isolated_root / STATISTICS
    if problem == "missing":
        path.unlink()
    elif problem == "malformed":
        path.write_text("invalid JSON", encoding="utf-8")
    elif problem == "catalog":
        (isolated_root / CATALOG).unlink()
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if problem == "incomplete":
            payload.pop()
        else:
            payload[-1] = payload[0]
        save_json(path, payload)

    with TestClient(create_app(isolated_root)) as client:
        for endpoint in ("/api/parks", "/api/parks/ros_druzhba"):
            response = client.get(endpoint)
            assert response.status_code == 503
            assert response.json() == {"detail": "Статистика парков недоступна или некорректна"}
        # Health означает, что сам сервер работает, даже при отсутствии данных.
        assert client.get("/api/health").status_code == 200
