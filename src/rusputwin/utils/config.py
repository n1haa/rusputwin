"""Загрузка и проверка конфигурации проекта."""

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from typing import TypeVar
from urllib.parse import urlsplit

import yaml

from .paths import project_root, relative_project_path

REQUIRED_PATHS = {
    "raw",
    "processed",
    "boundaries",
    "annotations",
    "datasets",
    "samples",
    "models",
    "masks",
    "figures",
    "tables",
}
BANDS = ("B02", "B03", "B04", "B08")
LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
T = TypeVar("T")


class ConfigError(ValueError):
    """Файл YAML не удовлетворяет контракту проекта."""


@dataclass(frozen=True)
class ImageryConfig:
    satellite: str
    bands: tuple[str, ...]
    classification_layer: str
    resolution: int
    scl_resolution: int
    invalid_scl_classes: tuple[int, ...]


@dataclass(frozen=True)
class CityLocation:
    region: str = ""
    country: str = ""
    osm_id: str = ""


@dataclass(frozen=True)
class CollectionConfig:
    metadata_dir: PurePosixPath = PurePosixPath("data/metadata")
    city_locations: dict[str, CityLocation] = field(default_factory=dict)
    park_tags: dict[str, tuple[str, ...]] = field(default_factory=lambda: {"leisure": ("park",)})
    min_area_ha: float = 3
    max_area_ha: float | None = None
    include_unnamed: bool = False
    min_estimated_pixels: int = 300
    nominatim_url: str = "https://nominatim.openstreetmap.org"
    overpass_url: str = "https://maps.mail.ru/osm/tools/overpass/api/interpreter"
    stac_url: str = "https://earth-search.aws.element84.com/v1"
    stac_collection: str = "sentinel-2-l2a"
    date_from: date = date(2026, 6, 1)
    date_to: date = date(2026, 7, 31)
    max_cloud_cover: float = 10
    max_park_cloud_cover: float = 10
    min_park_usable_cover: float = 90
    preferred_resolution: int = 10
    search_geometry: str = "polygon"
    buffer_meters: float = 100
    timeout_seconds: int = 45
    retries: int = 2

    def __post_init__(self) -> None:
        for key in (
            "min_area_ha",
            "max_area_ha",
            "buffer_meters",
            "max_cloud_cover",
            "max_park_cloud_cover",
            "min_park_usable_cover",
        ):
            value = getattr(self, key)
            if key == "max_area_ha" and value is None:
                continue
            maximum = 100 if "cloud" in key or key == "min_park_usable_cover" else math.inf
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= maximum
            ):
                raise ConfigError(f"collection.{key}: число от 0 до {maximum:g}")
        if self.max_area_ha is not None and self.max_area_ha < self.min_area_ha:
            raise ConfigError("collection.max_area_ha: меньше min_area_ha")
        if self.date_from > self.date_to:
            raise ConfigError("collection.date_from: позже date_to")
        for key, minimum, maximum in (
            ("min_estimated_pixels", 0, None),
            ("preferred_resolution", 1, None),
            ("timeout_seconds", 1, 120),
            ("retries", 0, 5),
        ):
            value = getattr(self, key)
            if (
                type(value) is not int
                or value < minimum
                or (maximum is not None and value > maximum)
            ):
                raise ConfigError(f"collection.{key}: недопустимое целое число")
        if self.search_geometry not in ("polygon", "bbox"):
            raise ConfigError("collection.search_geometry: укажите polygon или bbox")
        if type(self.include_unnamed) is not bool:
            raise ConfigError("collection.include_unnamed: ожидается true или false")
        for key in ("nominatim_url", "overpass_url", "stac_url"):
            value = getattr(self, key)
            url = urlsplit(value) if isinstance(value, str) else None
            if (
                not url
                or url.scheme not in ("http", "https")
                or not url.hostname
                or any((url.query, url.fragment, url.username, url.password))
            ):
                raise ConfigError(f"collection.{key}: нужен HTTP(S) URL без параметров")
        if not isinstance(self.stac_collection, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", self.stac_collection
        ):
            raise ConfigError("collection.stac_collection: неверный идентификатор коллекции")


@dataclass(frozen=True)
class RandomForestConfig:
    n_estimators: int
    max_depth: int | None
    min_samples_leaf: int
    class_weight: str | None


@dataclass(frozen=True)
class SplitConfig:
    train_size: float
    validation_size: float
    test_size: float


@dataclass(frozen=True)
class ClassCodes:
    non_vegetation: int
    vegetation: int
    no_data: int


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    format: str


@dataclass(frozen=True)
class ResamplingConfig:
    spectral: str = "bilinear"
    categorical: str = "nearest"

    def __post_init__(self) -> None:
        if self.spectral not in ("bilinear", "nearest") or self.categorical != "nearest":
            raise ConfigError("resampling: для SCL допустим только nearest")


@dataclass(frozen=True)
class CloudMaskConfig:
    excluded_classes: tuple[int, ...] = (0, 1, 2, 3, 8, 9, 10, 11)
    exclude_unclassified: bool = True
    dilation_pixels: int = 0

    def __post_init__(self) -> None:
        values = self.excluded_classes
        if (
            not isinstance(values, (tuple, list))
            or any(type(code) is not int or code not in range(12) for code in values)
            or len(values) != len(set(values))
            or set(values).intersection({4, 5, 6, 7})
        ):
            raise ConfigError("cloud_mask.excluded_classes: недопустимые или повторные коды")
        object.__setattr__(self, "excluded_classes", tuple(values))
        if type(self.exclude_unclassified) is not bool:
            raise ConfigError("cloud_mask.exclude_unclassified: ожидается true или false")
        if type(self.dilation_pixels) is not int or self.dilation_pixels < 0:
            raise ConfigError("cloud_mask.dilation_pixels: ожидается целое число от нуля")

    @property
    def effective_classes(self) -> tuple[int, ...]:
        """Вернуть все исключаемые классы с учётом обязательного NoData."""
        extra = (0, 7) if self.exclude_unclassified else (0,)
        return tuple(sorted(set(self.excluded_classes + extra)))


@dataclass(frozen=True)
class NdviConfig:
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if type(self.epsilon) not in (int, float) or not 0 < self.epsilon < 1:
            raise ConfigError("ndvi.epsilon: ожидается число строго между 0 и 1")


@dataclass(frozen=True)
class QualityConfig:
    good_threshold: float = 90
    warning_threshold: float = 70

    def __post_init__(self) -> None:
        if (
            type(self.good_threshold) not in (int, float)
            or type(self.warning_threshold) not in (int, float)
            or not 0 <= self.warning_threshold <= self.good_threshold <= 100
        ):
            raise ConfigError("quality: требуется 0 <= warning_threshold <= good_threshold <= 100")


@dataclass(frozen=True)
class OutputConfig:
    compression: str = "DEFLATE"
    save_individual_bands: bool = True
    save_previews: bool = True
    prepare_annotations: bool = True

    def __post_init__(self) -> None:
        if self.compression not in ("DEFLATE", "LZW", "ZSTD"):
            raise ConfigError("output.compression: укажите DEFLATE, LZW или ZSTD")
        if any(
            type(value) is not bool
            for value in (self.save_individual_bands, self.save_previews, self.prepare_annotations)
        ):
            raise ConfigError("output: переключатели должны быть true или false")


@dataclass(frozen=True)
class PreprocessingConfig:
    reference_band: str = "B04"
    target_resolution: float = 10
    reflectance_dtype: str = "float32"
    all_touched: bool = False
    verified_offset_cog_roots: dict[str, str] = field(default_factory=dict)
    resampling: ResamplingConfig = field(default_factory=ResamplingConfig)
    cloud_mask: CloudMaskConfig = field(default_factory=CloudMaskConfig)
    ndvi: NdviConfig = field(default_factory=NdviConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def __post_init__(self) -> None:
        if self.reference_band not in BANDS or self.reflectance_dtype != "float32":
            raise ConfigError("preprocessing: проверьте reference_band и reflectance_dtype")
        if (
            type(self.target_resolution) not in (int, float)
            or not math.isfinite(self.target_resolution)
            or self.target_resolution <= 0
        ):
            raise ConfigError("preprocessing.target_resolution: ожидается положительное число")
        if type(self.all_touched) is not bool:
            raise ConfigError("preprocessing.all_touched: ожидается true или false")
        for scene, url in _mapping(
            self.verified_offset_cog_roots, "preprocessing.verified_offset_cog_roots"
        ).items():
            parsed = urlsplit(url) if isinstance(url, str) else None
            if (
                not re.fullmatch(r"[A-Za-z0-9_-]+", scene)
                or not parsed
                or parsed.scheme != "https"
                or not parsed.hostname
                or parsed.path.rstrip("/").split("/")[-1] != scene
                or any((parsed.query, parsed.fragment, parsed.username, parsed.password))
            ):
                raise ConfigError("verified_offset_cog_roots: нужен HTTPS-каталог COG этой сцены")


@dataclass(frozen=True)
class SyntheticConfig:
    random_seed: int = 42
    width: int = 256
    height: int = 256
    resolution: float = 10

    def __post_init__(self) -> None:
        if type(self.random_seed) is not int or not 0 <= self.random_seed < 2**32:
            raise ConfigError("synthetic.random_seed: требуется целое число от 0 до 2**32 - 1")
        if any(
            type(size) is not int or size < 16 or size % 2 for size in (self.width, self.height)
        ):
            raise ConfigError("synthetic.width и height: требуются чётные целые числа от 16")
        if (
            type(self.resolution) not in (int, float)
            or not math.isfinite(self.resolution)
            or self.resolution <= 0
        ):
            raise ConfigError("synthetic.resolution: ожидается положительное число")


@dataclass(frozen=True)
class ProjectConfig:
    project_name: str
    paths: dict[str, PurePosixPath]
    cities: dict[str, str]
    imagery: ImageryConfig
    ndvi_threshold: float
    random_state: int
    random_forest: RandomForestConfig
    split: SplitConfig
    classes: ClassCodes
    logging: LoggingConfig
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


def _mapping(value: object, field: str, keys: set[str] | None = None) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ConfigError(f"{field}: ожидалось отображение со строковыми ключами")
    if keys is not None and value.keys() != keys:
        missing = ", ".join(sorted(keys - value.keys()))
        unknown = ", ".join(sorted(value.keys() - keys))
        raise ConfigError(f"{field}: отсутствуют [{missing}], неизвестные [{unknown}]")
    return value


def _required(section: dict[str, object], key: str, kind: type[T], field: str) -> T:
    value = section[key]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ConfigError(f"{field}.{key}: ожидается {kind.__name__}")
    return value


def _fraction(value: object, field: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ConfigError(f"{field}: ожидается число от 0 до 1")
    return float(value)


def _paths(value: object) -> dict[str, PurePosixPath]:
    section = _mapping(value, "paths", REQUIRED_PATHS)
    paths = {}
    for key in sorted(section):
        try:
            paths[key] = relative_project_path(_required(section, key, str, "paths"))
        except ValueError as exc:
            raise ConfigError(f"paths.{key}: {exc}") from exc
    if len({path.as_posix().casefold() for path in paths.values()}) != len(paths):
        raise ConfigError("paths: рабочие каталоги должны различаться")
    return paths


def _cities(value: object) -> dict[str, str]:
    section = _mapping(value, "cities")
    if not section:
        raise ConfigError("cities: укажите хотя бы один город")
    cities = {}
    for code in section:
        name = _required(section, code, str, "cities").strip()
        if not re.fullmatch(r"[A-Z]{3}", code) or not name:
            raise ConfigError(f"cities.{code}: нужны код из трёх латинских букв и название города")
        cities[code] = name
    return cities


def _imagery(value: object) -> ImageryConfig:
    section = _mapping(
        value,
        "imagery",
        {
            "satellite",
            "bands",
            "classification_layer",
            "resolution",
            "scl_resolution",
            "invalid_scl_classes",
        },
    )
    satellite = _required(section, "satellite", str, "imagery")
    bands = tuple(_required(section, "bands", list, "imagery"))
    layer = _required(section, "classification_layer", str, "imagery")
    resolution = _required(section, "resolution", int, "imagery")
    scl_resolution = _required(section, "scl_resolution", int, "imagery")
    if (satellite, bands, layer, resolution, scl_resolution) != (
        "Sentinel-2 L2A",
        BANDS,
        "SCL",
        10,
        20,
    ):
        raise ConfigError(
            "imagery: ожидаются Sentinel-2 L2A, B02/B03/B04/B08 на 10 м и SCL на 20 м"
        )
    invalid = _required(section, "invalid_scl_classes", list, "imagery")
    if (
        any(type(code) is not int or code not in range(12) for code in invalid)
        or len(set(invalid)) != len(invalid)
        or not {0, 1, 3, 8, 9, 10, 11}.issubset(invalid)
        or 6 in invalid
    ):
        raise ConfigError(
            "imagery.invalid_scl_classes: проверьте коды 0–11 и сохраните класс воды 6"
        )
    return ImageryConfig(satellite, bands, layer, resolution, scl_resolution, tuple(invalid))


def _random_forest(value: object) -> RandomForestConfig:
    section = _mapping(
        value,
        "random_forest",
        {
            "n_estimators",
            "max_depth",
            "min_samples_leaf",
            "class_weight",
        },
    )
    n_estimators = _required(section, "n_estimators", int, "random_forest")
    min_samples_leaf = _required(section, "min_samples_leaf", int, "random_forest")
    max_depth = section["max_depth"]
    class_weight = section["class_weight"]
    if min(n_estimators, min_samples_leaf) < 1:
        raise ConfigError("random_forest: n_estimators и min_samples_leaf должны быть больше нуля")
    if max_depth is not None and (type(max_depth) is not int or max_depth < 1):
        raise ConfigError("random_forest.max_depth: ожидается положительное целое или null")
    if class_weight not in (None, "balanced", "balanced_subsample"):
        raise ConfigError(
            "random_forest.class_weight: укажите balanced, balanced_subsample или null"
        )
    return RandomForestConfig(n_estimators, max_depth, min_samples_leaf, class_weight)


def _split_config(value: object) -> SplitConfig:
    keys = ("train_size", "validation_size", "test_size")
    section = _mapping(value, "split", set(keys))
    train, validation, test = (_fraction(section[key], f"split.{key}") for key in keys)
    if min(train, validation, test) <= 0 or not math.isclose(
        train + validation + test, 1.0, rel_tol=0, abs_tol=1e-9
    ):
        raise ConfigError("split: все доли должны быть положительными и давать в сумме 1")
    return SplitConfig(train, validation, test)


def _class_codes(value: object) -> ClassCodes:
    keys = ("non_vegetation", "vegetation", "no_data")
    section = _mapping(value, "classes", set(keys))
    codes = ClassCodes(*(_required(section, key, int, "classes") for key in keys))
    if codes != ClassCodes(0, 1, 255):
        raise ConfigError("classes: ожидаются коды 0, 1 и 255 в порядке, указанном в контракте")
    return codes


def _logging_config(value: object) -> LoggingConfig:
    section = _mapping(value, "logging", {"level", "format"})
    level = _required(section, "level", str, "logging")
    fmt = _required(section, "format", str, "logging")
    if level not in LOG_LEVELS:
        raise ConfigError(f"logging.level: ожидается один из {', '.join(sorted(LOG_LEVELS))}")
    try:
        logging.Formatter(fmt).format(logging.LogRecord("rusputwin", 20, "", 0, "", (), None))
    except (ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"logging.format: неверный шаблон логирования ({exc})") from exc
    return LoggingConfig(level, fmt)


def _collection(value: object, cities: dict[str, str]) -> CollectionConfig:
    section = _mapping(value, "collection").copy()
    unknown = section.keys() - CollectionConfig.__dataclass_fields__.keys()
    if unknown:
        raise ConfigError(f"collection: неизвестные поля {', '.join(sorted(unknown))}")
    locations = {}
    for code, raw in _mapping(
        section.pop("city_locations", {}), "collection.city_locations"
    ).items():
        location = _mapping(raw, f"collection.city_locations.{code}")
        if (
            code not in cities
            or location.keys() - CityLocation.__dataclass_fields__.keys()
            or any(not isinstance(item, str) for item in location.values())
        ):
            raise ConfigError(f"collection.city_locations.{code}: проверьте код и поля города")
        locations[code] = CityLocation(**location)
    tags = {}
    for key, raw in _mapping(section.pop("park_tags", {"leisure": "park"}), "park_tags").items():
        values = raw if isinstance(raw, list) else [raw]
        if (
            not key.strip()
            or not values
            or any(not isinstance(item, str) or not item.strip() for item in values)
        ):
            raise ConfigError(f"collection.park_tags.{key}: укажите строки тегов OSM")
        tags[key] = tuple(dict.fromkeys(values))
    if not tags:
        raise ConfigError("collection.park_tags: укажите хотя бы один тег")
    try:
        if "metadata_dir" in section:
            section["metadata_dir"] = relative_project_path(section["metadata_dir"])
        for key in ("date_from", "date_to"):
            if key in section and type(section[key]) is not date:
                section[key] = date.fromisoformat(section[key])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"collection: неверный путь или дата ({exc})") from exc
    return CollectionConfig(city_locations=locations, park_tags=tags, **section)


def _settings(value: object, name: str, kind: type[T]) -> T:
    section = _mapping(value, name)
    try:
        return kind(**section)
    except TypeError as exc:
        raise ConfigError(f"{name}: неизвестные или неверные параметры ({exc})") from exc


def _preprocessing(value: object) -> PreprocessingConfig:
    section = _mapping(value, "preprocessing").copy()
    for key, kind in (
        ("resampling", ResamplingConfig),
        ("cloud_mask", CloudMaskConfig),
        ("ndvi", NdviConfig),
        ("quality", QualityConfig),
        ("output", OutputConfig),
    ):
        section[key] = _settings(section.get(key, {}), f"preprocessing.{key}", kind)
    return _settings(section, "preprocessing", PreprocessingConfig)


def load_config(path: Path | None = None) -> ProjectConfig:
    """Вернуть проверенные настройки из path или configs/config.yaml.

    ConfigError возникает при ошибке YAML, кодировки или схемы.
    OSError возникает, если файл недоступен.
    """
    if path is None:
        path = project_root() / "configs" / "config.yaml"
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        section = _mapping(raw, "config")
        section = {"collection": {}, "preprocessing": {}, "synthetic": {}, **section}
        _mapping(section, "config", set(ProjectConfig.__dataclass_fields__))
        name = _required(section, "project_name", str, "config").strip()
        if not name:
            raise ConfigError("project_name: укажите название проекта")
        seed = _required(section, "random_state", int, "config")
        if not 0 <= seed < 2**32:
            raise ConfigError("random_state: требуется целое число от 0 до 2**32 - 1")
        cities = _cities(section["cities"])
        return ProjectConfig(
            project_name=name,
            paths=_paths(section["paths"]),
            cities=cities,
            imagery=_imagery(section["imagery"]),
            ndvi_threshold=_fraction(section["ndvi_threshold"], "ndvi_threshold"),
            random_state=seed,
            random_forest=_random_forest(section["random_forest"]),
            split=_split_config(section["split"]),
            classes=_class_codes(section["classes"]),
            logging=_logging_config(section["logging"]),
            collection=_collection(section["collection"], cities),
            preprocessing=_preprocessing(section["preprocessing"]),
            synthetic=_settings(section["synthetic"], "synthetic", SyntheticConfig),
        )
    except (ConfigError, yaml.YAMLError, UnicodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
