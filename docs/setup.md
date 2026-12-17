# Установка и первый запуск

Понадобятся Git, Python 3.11 и сеть для первой установки зависимостей. После установки инфраструктурные проверки выполняются локально без спутниковых снимков и ключей API.

## 1. Получите рабочую копию

Для клонирования нужен доступ к командному репозиторию на GitHub. Если рабочая копия у вас уже есть, перейдите в её корневой каталог.

```sh
git clone https://github.com/n1haa/rusputwin.git
cd rusputwin
```

Команды запуска ниже выполняются в каталоге, где лежит `pyproject.toml`.

## 2. Создайте и активируйте окружение

### macOS

Установите Python 3.11 через менеджер Python или Homebrew. На Apple Silicon используйте нативный ARM64-интерпретатор. С ним готовые пакеты для GIS и ML будут той же архитектуры.

```sh
brew install python@3.11
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
```

При уже установленном Python 3.11 начните с проверки версии. Для проверки архитектуры на Apple Silicon выполните `python -c "import platform; print(platform.machine())"`. Ожидается `arm64`.

### Linux

Установите Python 3.11 вместе с поддержкой `venv`. В дистрибутивах, где эти пакеты доступны через APT, выполните `sudo apt install python3.11 python3.11-venv`. В остальных используйте поддерживаемый вашим дистрибутивом способ установки Python 3.11.

```sh
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
```

### Windows PowerShell

Установите 64-разрядный Python 3.11 с Python Launcher и создайте окружение в PowerShell.

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Если политика PowerShell блокирует сценарий активации, запускайте команды через `.\.venv\Scripts\python.exe`. Например, `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -e .`. В cmd.exe для активации используется `.venv\Scripts\activate.bat`.

Во всех системах `python --version` после активации должен показать версию `3.11.x`. Команда `deactivate` выводит из окружения.

## 3. Установите зависимости и проверьте проект

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt -e .
python -m pip check
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

`requirements.txt` содержит зависимости пакета, `requirements-dev.txt` дополнительно подключает Jupyter, Pytest и Ruff. Ключ `-e .` делает исходники из `src` доступными через `import rusputwin` и сразу подхватывает изменения в них. Диапазоны в требованиях позволяют pip подобрать подходящие сборки для ОС и Python 3.11. Для повторения экспериментов сохраняйте сведения о фактических версиях вместе с артефактами.

Если `pip` пытается собирать Rasterio, Shapely или PyProj из исходников, проверьте версию и архитектуру Python и обновите pip. Команда `python -m pip install --only-binary=:all: -r requirements-dev.txt` покажет, для какой зависимости на этой платформе отсутствует подходящая готовая сборка. Проверки CI предусматривают Linux, Windows и macOS.

## 4. Откройте сайт или ноутбуки

Сайт и backend FastAPI запускаются вместе:

```sh
python -m uvicorn rusputwin.backend.main:app --host 127.0.0.1 --port 8000
```

Откройте [сайт](http://localhost:8000/), [проверку сервера](http://localhost:8000/api/health) или [Swagger](http://localhost:8000/docs). В Swagger можно также проверить загрузку пользовательских GeoTIFF. Для запуска без активации окружения замените `python` на `.venv/bin/python` (macOS, Linux) или `.\.venv\Scripts\python.exe` (Windows PowerShell). Если порт занят, задайте другой, например `--port 8001`, и используйте его в адресе. [Инструкция по сайту](site.md) · [Контракт API](api.md).

Ранее созданная стартовая страница Streamlit и ноутбуки остаются доступны:

```sh
python -m streamlit run app/main.py
python -m jupyter lab
```

Запускайте команды по отдельности. Streamlit напечатает локальный адрес страницы со статусом. Jupyter покажет пять планов исследований в папке `notebooks`. Выберите ядро Python текущего окружения. Если редактор запущен отдельно, укажите интерпретатор из `.venv`.

При подключении источника снимков скопируйте `.env.example` в `.env` и заполните нужные переменные согласно выбранному API. Сейчас пример содержит имена переменных, а загрузку учётных данных позже подключит модуль получения снимков. Значения `.env` остаются в рабочей копии. Рабочие пути, параметры модели и классов указаны в [config.yaml](../configs/config.yaml).
