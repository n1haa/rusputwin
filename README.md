# Доля растительности в городских парках

Команда **РоссияПутинПобеда** разрабатывает систему для оценки доли деревьев, кустарников и травы по спутниковым снимкам. Первые города проекта — Ростов-на-Дону, Краснодар и Волгоград.

## Цель и принцип работы

Находим границу парка в OpenStreetMap и подбираем снимок Sentinel-2 L2A. Совмещаем каналы с маской качества, исключаем облака и тени и обрезаем снимок по границе. Затем рассчитываем индекс NDVI, собираем признаки и ручные метки, обучаем Random Forest и классифицируем пиксели. На отложенных парках сравниваем прогноз модели с порогом по NDVI. Интерактивная карта покажет долю растительности, площади и покрытие пригодными пикселями и позволит сравнить парки и города.

```mermaid
flowchart LR
    S["Sentinel-2 L2A"] --> P["Выравнивание и маска качества"]
    O["OpenStreetMap"] --> B["Контур парка"]
    P --> C["Обрезка по парку"]
    B --> C
    C --> N["Каналы и NDVI"]
    A["Ручная разметка"] --> D["CSV с разделением по паркам"]
    N --> D
    D --> R["Обучение Random Forest"]
    R --> M["Прогноз Random Forest"]
    N --> M
    N --> T["Порог NDVI"]
    M --> E["Оценка на тестовых парках"]
    T --> E
    A --> E
    M --> V["Площади и доли"]
    T --> V
    V --> UI["Карта и сравнение парков"]
    B --> UI
```

## Стек

| Назначение | Инструменты |
| --- | --- |
| Язык и таблицы | Python 3.11, NumPy, Pandas |
| Геоданные | GeoPandas, Rasterio, Shapely, OSMnx, PyProj |
| Машинное обучение | Scikit-learn, Joblib |
| Графики, карты и интерфейс | Matplotlib, Seaborn, Plotly, Folium, Streamlit, Streamlit-Folium |
| Конфигурация и разработка | PyYAML, Python-dotenv, Jupyter, Pytest, Ruff |

## Структура репозитория

```text
.github/         тесты GitHub Actions и шаблон Pull Request
configs/         общая конфигурация
data/            raw, processed, boundaries, metadata, annotations, datasets, samples
notebooks/       пять планов исследований в Jupyter
src/rusputwin/   data, preprocessing, features, models, evaluation, analytics, utils
app/             точка входа Streamlit, components и pages
models/          локальные файлы обученных моделей
results/         masks, figures, tables
tests/           проверки инфраструктуры и сбора данных
docs/            руководства и исходные планы команды в DOCX
```

## Первый запуск

Установите Git и Python 3.11. Если рабочей копии ещё нет, клонируйте репозиторий команды.

```sh
git clone https://github.com/n1haa/rusputwin.git
cd rusputwin
```

Для создания окружения на macOS или Linux используйте терминал.

```sh
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
```

В Windows используйте PowerShell и Python Launcher.

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

После активации установите зависимости и запустите проверки. Команды одинаковы на всех платформах.

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt -e .
python -m pip check
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

Чтобы открыть стартовую страницу, запустите `python -m streamlit run app/main.py`. Для работы с планами исследований используйте `python -m jupyter lab`. Подробности, варианты запуска без активации и решение проблем описаны в [руководстве по установке](docs/setup.md).

## Сбор границ парков и снимков

После установки пакета запустите пробный сбор для одного парка.

```sh
python -m rusputwin.data.cli collect --city "Ростов-на-Дону" --limit 1
```

Границы из OpenStreetMap сохраняются в `data/boundaries`, пять слоёв Sentinel-2 L2A из Earth Search — в `data/raw`, индексы и отчёт — в `data/metadata`. Доступны отдельные команды `parks`, `search` и `download`. Источники, настройка городов, запуск и проверка результатов описаны в [руководстве по сбору данных](docs/data_collection.md).

## Предобработка Sentinel-2

После установки пакета можно проверить весь процесс на синтетических снимках.

```sh
python scripts/generate_synthetic_data.py
python -m rusputwin.preprocessing.cli run --synthetic
```

Для локальных снимков сборщика используйте `python -m rusputwin.preprocessing.cli run --park-id RND_018` или подставьте ID своего парка. Модуль совмещает каналы, маскирует облака и пропуски, рассчитывает NDVI и сохраняет пять признаков для ML вместе с комплектом для ручной разметки. Команды, выходные файлы и проверка в QGIS описаны в [руководстве по предобработке](docs/preprocessing.md). [Панель синтетического примера](results/figures/preprocessing/demo_pipeline.png)

## NDVI и маски для сайта

В экспорте QGIS лежат входные GeoTIFF для шести парков за 24 августа 2026 года. Проверьте их сетки и контуры, затем запустите расчёт. [Отчёт о приёмке](docs/qgis_project.md#приёмка-экспорта-в-ветке-alfa)

```sh
python scripts/verify_qgis_export.py
python scripts/process.py --check-inputs
python scripts/process.py --compare-thresholds
python scripts/process.py --threshold 0.3
```

Скрипт сохраняет GeoTIFF, три PNG на парк и передаёт результаты пакетной обработки в экспорт JSON. Поддерживаемые входы и правила расчёта описаны в [руководстве по NDVI](docs/ndvi.md).

## Статистика парков

Команды запуска расчёта и контракт JSON для сайта описаны в [руководстве по аналитике](docs/analytics.md).

## Сайт

Из корня репозитория запустите статический сервер.

```sh
python3 -m http.server 8000 --directory frontend
```

[Открыть демо](http://localhost:8000/?demo=1#parks) со статистикой шести парков. Демо читает `frontend/data/parks.demo.json`, который уже есть в Git. Чтобы пересчитать его, запустите `python scripts/run_analytics.py --demo`.

[Открыть сайт с реальными данными](http://localhost:8000/) для шести парков за 24 августа 2026 года. Команда `python scripts/process.py` пересчитывает `frontend/data/parks.json` и снимки `frontend/images/<id>/{rgb,ndvi,mask}.png`.

## Командная разработка

Рабочая ветка команды — `develop`, стабильная — `main`. Создавайте ветки `feature/*`, `fix/*` или `docs/*` от свежей `develop` и открывайте Pull Request обратно в `develop`. Для коммитов используйте Conventional Commits, например `feat: add NDVI calculation`. Тяжёлые данные, модели, результаты и локальные ключи хранятся вне истории Git.

- [Архитектура и зависимости модулей](docs/architecture.md)
- [Форматы данных, соглашения о сетках и формулы](docs/data_contract.md)
- [Установка на macOS, Windows и Linux](docs/setup.md)
- [Работа с Git и GitHub](docs/git_workflow.md)
- [Зоны ответственности и первые задачи команды](docs/team_roles.md)
- [Исходный план команды](docs/Plan_ML_Parks.docx) и [пошаговый сценарий](docs/ML_Parks_Step_by_Step.docx)

## Текущий статус

Готовы базовая инфраструктура, сбор границ и снимков, предобработка Sentinel-2, пороговые маски NDVI и экспорт статистики. Следующие этапы включают ручную разметку, сбор датасета, обучение, оценку и интерактивную карту. Автоматические тесты запускаются офлайн.
