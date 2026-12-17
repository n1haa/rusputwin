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
| Сайт и HTTP API | HTML, CSS, JavaScript, FastAPI, Uvicorn, Pydantic |
| Конфигурация и разработка | PyYAML, Python-dotenv, Jupyter, Pytest, Ruff |

## Структура репозитория

```text
.github/         тесты GitHub Actions и шаблон Pull Request
configs/         общая конфигурация
data/            raw, processed, boundaries, metadata, annotations, datasets, samples
notebooks/       пять планов исследований в Jupyter
src/rusputwin/   data, preprocessing, features, models, evaluation, analytics, backend, utils
app/             точка входа Streamlit, components и pages
frontend/        сайт, изображения парков и опубликованный JSON статистики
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

Чтобы открыть сайт вместе с API, запустите `python -m uvicorn rusputwin.backend.main:app --host 127.0.0.1 --port 8000`. Для прежней стартовой страницы Streamlit используйте `python -m streamlit run app/main.py`, для работы с планами исследований — `python -m jupyter lab`. Подробности, варианты запуска без активации и решение проблем описаны в [руководстве по установке](docs/setup.md).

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

В активном окружении Python 3.11 из корня репозитория установите зависимости (в том числе если окружение было создано до добавления FastAPI):

```sh
python -m pip install -r requirements-dev.txt -e .
```

Запустите сайт и backend одной командой:

```sh
python -m uvicorn rusputwin.backend.main:app --host 127.0.0.1 --port 8000
```

Эта команда запускает сайт и API на одном порту. Остановить сервер можно сочетанием `Ctrl+C`.

[Открыть сайт с реальными данными](http://localhost:8000/#parks) для шести парков за 24 августа 2026 года. Готовые RGB, NDVI и маски находятся в `frontend/images/`, а GeoTIFF с NDVI и контуром для пересчёта порога — в `results/<id>/`. После установки зависимостей этого комплекта достаточно для запуска и просмотра.

[Открыть демо](http://localhost:8000/?demo=1#parks) с синтетической статистикой шести парков. Демо читает `frontend/data/parks.demo.json`. Чтобы обновить его, запустите `python scripts/run_analytics.py --demo`.

[Инструкция по сайту и сценарий защиты](docs/site.md) · [Архитектура](docs/architecture.md) · [Контракт API](docs/api.md).

### API

| GET-маршрут | Результат |
| --- | --- |
| [`/api/health`](http://localhost:8000/api/health) | `{"status":"ok"}` — сервер отвечает независимо от наличия статистики |
| [`/api/parks`](http://localhost:8000/api/parks) | Массив из шести парков со всеми полями статистики из `parks.json` |
| [`/api/parks/ros_druzhba`](http://localhost:8000/api/parks/ros_druzhba) | Статистика конкретного парка по `id` (`404`, если парк не найден) |
| [`/docs`](http://localhost:8000/docs) | Интерактивная документация Swagger |

При каждом запросе статистики API читает `frontend/data/parks.json` и проверяет его по `data/parks.csv`. Если экспорт отсутствует или некорректен, возвращается HTTP `503`; демонстрационные данные не подставляются вместо реальных. Чтение статистики готовых парков не запускает пересчёт NDVI. Команда `python scripts/process.py` по-прежнему пересчитывает `frontend/data/parks.json` и снимки `frontend/images/<id>/{rgb,ndvi,mask}.png`. После успешного пересчёта API отдаёт новый экспорт без перезапуска сервера — достаточно обновить страницу.

**Пользовательские снимки.** `POST /api/analyses` принимает одноканальные
GeoTIFF B04/B08 с готовой отражательной способностью, опциональные B02/B03,
SCL и маску территории, а также порог NDVI. Возвращает статистику и ссылки
на PNG. Получение и удаление результатов доступны по уникальному UUID;
данные шести парков остаются неизменными. На сайте откройте
[«Анализ собственного снимка»](http://localhost:8000/#analysis), выберите
B04 и B08, при необходимости дополнительные каналы и маски, задайте
порог NDVI и нажмите «Запустить анализ». Сайт показывает ход загрузки и
расчёта, изображения, показатели и предупреждения API. Кнопка «Новый
анализ» очищает форму для следующей загрузки, не удаляя сохранённый результат.
Форма работает при запуске через FastAPI; статический режим поддерживает
только просмотр готовых парков.

**Интерактивный порог.** В карточке парка или в результатах пользовательского
снимка выберите порог от 0 до 1 с шагом 0.05 и нажмите «Пересчитать результаты».
Сайт обновит маску и показатели из сохранённого NDVI. Кнопка «Сбросить до 0,3»
сразу применяет исходный порог. Пересчёты парков сохраняются отдельно от
опубликованных результатов.

[Контракт API, пример запроса и правила подготовки файлов](docs/api.md).

Прежний статический запуск также поддерживается, но без API:

```sh
python3 -m http.server 8000 --directory frontend
```

При таком запуске сайт читает прежний статический JSON напрямую. Не запускайте два сервера на порту 8000 одновременно.

Полный набор проверок:

```sh
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m pip check
```

Для сетевого теста сбора одного парка через OpenStreetMap и Earth Search задайте переменную окружения `RUSPUTWIN_LIVE_TEST=1` и выполните `python -m pytest -m integration`.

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
