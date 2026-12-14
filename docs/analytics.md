# Экспорт статистики парков для frontend

Пункт 4.9 [плана проекта](https://docs.google.com/spreadsheets/d/1JYdD-ggihtA4TEpICqbYG3tV4yOBy9ZQ_nSQtOX2Sks/edit#gid=0&range=J10:L10).

## Запуск

Из корня репозитория в активном окружении Python 3.11 установите пакет и его зависимости. `pyproject.toml` использует структуру `src/` и читает зависимости из `requirements.txt`.

```sh
python -m pip install -e .
python scripts/run_analytics.py --demo
python scripts/run_analytics.py
```

`--demo` использует [синтетический набор](analytics_samples.md) из `data/samples/analytics/`, создаёт его при отсутствии и выгружает `frontend/data/parks.demo.json`. Запуск без флага читает проектные файлы и выгружает `frontend/data/parks.json`. Оба режима проверяют, что в реестре ровно шесть парков, повторно читают записанный JSON и показывают сводку. Числа округляются только на экране терминала. При ошибке входных данных или валидации команда завершается с кодом `1` и сохраняет предыдущий экспорт.

## Входы реального запуска

| Путь | Содержимое |
| --- | --- |
| `data/parks.csv` | UTF-8, поля `id,city,name`. Одна строка на парк, `id` совпадает с именами каталогов. |
| `data/scenes.csv` | UTF-8, обязательные для аналитики поля `park_id,scene_id,date`. `date` — дата съёмки в формате `YYYY-MM-DD`. Для мозаики допустимы несколько сцен одной даты на парк с разными `scene_id`. |
| `data/processed/<id>/park.tif` | Контур с кодами `0` и `1`. |
| `results/<id>/mask.tif` | Пороговая маска с кодами `0`, `1`, `255` (NoData) и тегом GeoTIFF `threshold`. |
| `results/<id>/ndvi.tif` | NDVI для той же съёмки на общей с масками метрической сетке. |

Для входов с тегом `synthetic=true` предназначен `--demo`. Реестры сбора из `data/metadata/` имеют собственную схему и идентификаторы. При передаче результатов в этап 4 подготовьте реестры и пути из таблицы выше.

## Контракт для сайта

Загружайте `./data/parks.json` относительно страницы сайта. Для локальной проверки интерфейса явно выбирайте `./data/parks.demo.json` и показывайте пометку «Синтетические данные». Используйте `id` для выбора парка и путей `./images/<id>/`. При ошибке загрузки покажите состояние ошибки.

Каждый элемент массива содержит `id`, `city`, `name`, `date`, `threshold`, `area_ha`, `green_ha`, `other_ha`, `missing_ha`, `green_pct`, `mean_ndvi`, `coverage_pct`. Площади выражены в гектарах, доли — в процентах. Доля зелени рассчитана по пригодным пикселям, покрытие — по всему контуру. `green_ha`, `other_ha`, `green_pct` и `mean_ndvi` равны `null` при нулевом покрытии. Показывайте для `null` «Нет данных» и сохраняйте числовой ноль. Форматируйте числа при отображении, например через `Intl.NumberFormat('ru-RU')`.

## Подключение к `scripts/process.py` после этапа 3

1. После записи маски каждого парка запишите в её GeoTIFF тег `threshold` со значением `str(threshold)` из того же вызова классификации. Используйте значение после разбора `--threshold`. При записи через Rasterio это `destination.update_tags(threshold=str(threshold))`. Для одной выгрузки используйте один порог для всех парков.
2. После успешной подготовки растров всех парков вызовите пакетный расчёт и экспорт из общего скрипта. Дождитесь публикации всех растров перед вызовом.

```python
from rusputwin.analytics.export import export_parks_json
from rusputwin.analytics.statistics import summarize_parks

results = summarize_parks(project_root, expected_count=6)
export_parks_json(
    results,
    project_root / "data/parks.csv",
    project_root / "frontend/data/parks.json",
)
```

`project_root` — `Path` к корню рабочей копии. Пусть ошибка расчёта или экспорта завершает общий скрипт с ненулевым кодом.

Для реальной выгрузки от команды нужны утверждённые шесть парков и соответствие их ID каталогам, реестр выбранных дат, контуры после QGIS и результаты этапа 3 на согласованных сетках с фактическим порогом. Для показа картинок frontend отдельно нужны PNG этапа 3.
