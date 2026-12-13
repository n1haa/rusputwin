# Работа с Git и GitHub

| Ветка | Для чего нужна |
| --- | --- |
| `main` | Стабильная версия проекта. |
| `develop` | Общая ветка для интеграции работы участников. |
| `feature/*` | Новая функция или модуль. |
| `fix/*` | Исправление ошибки. |
| `docs/*` | Самостоятельные изменения документации. |

Первую публикацию и создание общей ветки координирует руководитель команды. Команды ниже рассчитаны на репозиторий с опубликованными `main` и `develop`. Все изменения функций направляем в `develop` через Pull Request, а готовую версию принимаем Pull Request из `develop` в `main`.

## Получите свежий код и создайте ветку

`switch` переключает рабочую копию, а `switch -c` создаёт ветку от текущего коммита.

```sh
git clone https://github.com/n1haa/rusputwin.git
cd rusputwin
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feature/ndvi
```

Если Git предлагает несколько источников для `develop` или ветка ещё не отслеживается, создайте её командой `git switch -c develop --track origin/develop`. Чтобы переключаться между существующими ветками, используйте `git switch develop` и `git switch feature/ndvi`. Проверьте `git status` перед переключением.

## Проверьте изменения и создайте коммит

```sh
git status
git diff
python -m pytest
python -m ruff check .
python -m ruff format --check .
git add src/rusputwin/features/ndvi.py
git diff --cached
git commit -m "feat: add NDVI calculation"
git push -u origin feature/ndvi
```

Добавляйте в коммит конкретные файлы задачи. В Conventional Commits тип изменения идёт перед кратким описанием.

- `feat: add NDVI calculation`
- `fix: correct raster alignment`
- `docs: update installation guide`
- `test: add vegetation metrics tests`
- `refactor: simplify data loading`

## Откройте Pull Request

В GitHub откройте **Pull requests → New pull request**. Выберите **base: develop** и **compare: feature/ndvi**. Заполните шаблон, укажите затронутые контракты и результаты проверок, назначьте коллегу на ревью. После проверки CI и согласования используйте принятый в команде способ слияния в GitHub. Поля конфигурации, сигнатуры и форматы межмодульных файлов обновляйте вместе с документацией в одном PR.

## Обновите свою ветку и разрешите конфликты

Начните с чистой рабочей копии. Получите свежие изменения из `develop` и объедините их в своей ветке.

```sh
git switch feature/ndvi
git fetch origin
git merge origin/develop
git status
```

Если Git сообщает о конфликте, откройте отмеченные файлы. Согласуйте нужное содержимое с автором второй части и уберите маркеры `<<<<<<<`, `=======`, `>>>>>>>`. Добавьте исправленные файлы в коммит слияния после проверок.

```sh
git add src/rusputwin/features/ndvi.py
python -m pytest
python -m ruff check .
python -m ruff format --check .
git commit
git push
```

Если нужно вернуться к состоянию перед начатым слиянием, выполните `git merge --abort` до коммита слияния. Данные и модели передаём через согласованное хранилище команды. В Git допустимы только небольшие контролируемые примеры.
