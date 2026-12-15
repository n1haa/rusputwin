# Зелёный каркас города
Запуск из этой папки: `python3 -m http.server 8000 --directory frontend`, затем http://localhost:8000

- Данные: `frontend/data/parks.json` (сейчас все значения null). Даты в формате ГГГГ-ММ-ДД.
- Карты: `frontend/images/<id>/rgb.png, ndvi.png, mask.png`, одинакового размера.
- Фото: `frontend/images/hero.jpg, park.jpg, satellite.jpg, rostov.jpg, krasnodar.jpg`.
- Цвета NDVI при экспорте: -1 #8c510a, 0 #f6e8c3, 1 #14532d. Маска: #3f7d3a, #d6d6d2, #666666, фон прозрачный.
