"""Хранение отдельных версий маски и статистики при смене порога."""

import errno
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
from fastapi import HTTPException
from fastapi import Path as PathParam
from numpy.typing import NDArray
from pydantic import BaseModel, Field, field_validator

from rusputwin.data.storage import save_json
from rusputwin.features.ndvi_preview import export_mask_png

VariantId = Annotated[str, PathParam(pattern=r"^[a-f0-9]{32}$")]


class ThresholdRequest(BaseModel):
    threshold: float = Field(ge=0, le=1, allow_inf_nan=False, strict=True)

    @field_validator("threshold", mode="before")
    @classmethod
    def reject_non_finite(cls, value: object) -> object:
        # JSONResponse не сможет включить NaN или Infinity в стандартную ошибку валидации.
        if isinstance(value, float) and not isfinite(value):
            raise HTTPException(422, "Порог NDVI должен быть конечным числом от 0 до 1")
        return value


def save_recalculation(
    store: Path,
    url: str,
    result: dict,
    mask: NDArray[np.uint8],
    inside: NDArray[np.bool_],
) -> dict:
    """Опубликовать PNG и JSON вместе. Для одинаковых результатов ссылка стабильна."""
    digest = sha256(json.dumps(result, sort_keys=True).encode())
    digest.update(str(mask.shape).encode())
    digest.update(mask.tobytes())
    digest.update(inside.tobytes())
    variant_id = digest.hexdigest()[:32]
    target = store / variant_id
    result["images"] = result.get("images", {}) | {"mask": f"{url}/{variant_id}/mask.png"}
    store.mkdir(exist_ok=True)
    if target.is_dir():
        return result
    with TemporaryDirectory(prefix=".recalculation-", dir=store) as tmp:
        output = Path(tmp) / "output"
        export_mask_png(output / "mask.png", mask, inside)
        save_json(output / "result.json", result)
        try:
            output.rename(target)
        except OSError as exc:
            # Параллельный запрос мог опубликовать тот же результат первым.
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not target.is_dir():
                raise
    return result
