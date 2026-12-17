// Пользовательский анализ не использует и не изменяет каталог готовых парков.
(() => {
  const form = document.querySelector('#analysis-form');
  const fields = document.querySelector('#analysis-fields');
  const submit = document.querySelector('#analysis-submit');
  const result = document.querySelector('#analysis-result');
  const status = document.querySelector('#analysis-status');
  const progress = document.querySelector('#analysis-progress');
  const progressBar = document.querySelector('#analysis-progress-bar');
  const error = document.querySelector('#analysis-error');
  const views = document.querySelector('#analysis-views');
  const metrics = document.querySelector('#analysis-metrics');
  const warnings = document.querySelector('#analysis-warnings');
  const warningList = document.querySelector('#analysis-warning-list');
  const rgbNote = document.querySelector('#analysis-rgb-note');
  const meta = document.querySelector('#analysis-meta');
  const newAnalysis = document.querySelector('#analysis-new');
  const setUploadThreshold = bindNdviSlider(form.elements.threshold);
  const channelInputs = [...form.querySelectorAll('input[type="file"]')];
  const MiB = 1024 ** 2;
  const metricFields = [
    ['green_pct', 'Доля растительности, %', 2],
    ['mean_ndvi', 'Средний NDVI', 4],
    ['coverage_pct', 'Покрытие данными, %', 2],
    ['area_ha', 'Площадь территории, га', 4],
    ['green_ha', 'Растительность, га', 4],
    ['other_ha', 'Прочая поверхность, га', 4],
    ['missing_ha', 'Пропуски, га', 4],
  ];
  const imageTypes = [
    ['rgb', 'Исходный RGB-снимок'],
    ['ndvi', 'Карта NDVI'],
    ['mask', 'Маска растительности'],
  ];
  let busy = false;
  let analysisId;
  const setResultThreshold = bindNdviRecalculation(
    document.querySelector('#analysis-recalculation'),
    async threshold => {
      const { data, mask } = await requestNdviRecalculation(`/api/analyses/${analysisId}`, threshold);
      renderResult(data, mask);
    },
    value => { newAnalysis.disabled = value; },
  );

  const format = (value, digits = 2) => value === null
    ? 'Нет данных'
    : new Intl.NumberFormat('ru-RU', { maximumFractionDigits: digits }).format(value);

  function showError(message) {
    error.textContent = message;
    error.hidden = false;
  }

  function clearError() {
    error.hidden = true;
    error.textContent = '';
  }

  function showProgress(message, percent) {
    progress.hidden = false;
    status.textContent = message;
    if (percent === undefined) progressBar.removeAttribute('value');
    else progressBar.value = percent;
  }

  function setBusy(value) {
    busy = value;
    fields.disabled = value;
    submit.textContent = value ? 'Выполняется анализ…' : 'Запустить анализ';
    if (!value) {
      progress.hidden = true;
      status.textContent = '';
      progressBar.removeAttribute('value');
    }
  }

  function buildPayload() {
    const data = new FormData();
    let total = 0;
    for (const input of channelInputs) {
      const file = input.files[0];
      if (!file) {
        if (input.required) throw new Error(`Загрузите обязательный канал ${input.name}.`);
        continue;
      }
      const label = input.name === 'boundary' ? 'Маска границ' : input.name;
      if (!/\.tiff?$/i.test(file.name)) {
        throw new Error(`${label}: выберите файл GeoTIFF (.tif или .tiff).`);
      }
      if (!file.size) throw new Error(`${label}: файл пустой.`);
      if (file.size > 32 * MiB) throw new Error(`${label}: размер файла больше 32 МиБ.`);
      total += file.size;
      data.append(input.name, file);
    }
    if (total >= 128 * MiB) {
      throw new Error('Суммарный размер файлов слишком велик. Ограничение запроса — 128 МиБ.');
    }
    const threshold = form.elements.threshold.valueAsNumber;
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
      throw new Error('Введите порог NDVI от 0 до 1.');
    }
    data.append('threshold', String(threshold));
    return data;
  }

  function apiError(code, response) {
    if ([404, 405, 501].includes(code)) {
      return 'API анализа недоступен. Откройте сайт через запущенный сервер FastAPI, а не через статический сервер.';
    }
    if (typeof response?.detail === 'string') return response.detail;
    if (Array.isArray(response?.detail)) {
      const details = response.detail.map(item => item?.msg).filter(Boolean);
      if (details.length) return details.join('; ');
    }
    if (code === 413) return 'Превышен допустимый размер загрузки.';
    if (code === 422) return 'Проверьте форматы, геопривязку и значения загруженных файлов.';
    if (code >= 500) return 'Сервер не смог завершить анализ. Попробуйте ещё раз.';
    return `Не удалось выполнить анализ (HTTP ${code}).`;
  }

  function requestAnalysis(data) {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open('POST', '/api/analyses');
      request.responseType = 'json';
      request.upload.addEventListener('progress', event => {
        if (event.lengthComputable && event.total > 0) {
          const percent = Math.floor(event.loaded / event.total * 100);
          showProgress(`Загрузка файлов: ${percent}%`, percent);
        }
      });
      request.upload.addEventListener('load', () => {
        showProgress('Файлы отправлены. Сервер проверяет данные и рассчитывает NDVI…');
      });
      request.addEventListener('load', () => {
        if (request.status === 201) resolve(request.response);
        else reject(new Error(apiError(request.status, request.response)));
      });
      request.addEventListener('error', () => {
        reject(new Error('Не удалось соединиться с сервером. Проверьте запуск FastAPI и повторите анализ.'));
      });
      request.addEventListener('abort', () => reject(new Error('Загрузка прервана. Попробуйте снова.')));
      request.send(data);
    });
  }

  function validateResult(data, mask) {
    const finite = value => typeof value === 'number' && Number.isFinite(value);
    const imageURL = key => typeof data.images?.[key] === 'string' &&
      data.images[key] === `/api/analyses/${data.id}/images/${key}.png`;
    if (!data || typeof data.id !== 'string' ||
        !imageURL('ndvi') ||
        (mask ? data.id !== analysisId : !imageURL('mask')) ||
        (data.images.rgb !== undefined && !imageURL('rgb')) ||
        !finite(data.threshold) || !finite(data.coverage_pct) ||
        !finite(data.width) || !finite(data.height) || typeof data.crs !== 'string' ||
        typeof data.boundary_used !== 'boolean' || typeof data.scl_used !== 'boolean' ||
        !Array.isArray(data.warnings) || !data.warnings.every(item => typeof item === 'string') ||
        !metricFields.every(([key]) => data[key] === null || finite(data[key]))) {
      throw new Error('Сервер вернул неполный или некорректный результат анализа.');
    }
  }

  function renderImages(images) {
    views.replaceChildren();
    for (const [key, title] of imageTypes) {
      if (!images[key]) continue;
      const figure = document.createElement('figure');
      figure.dataset.k = key;
      const image = document.createElement('img');
      image.alt = title;
      const caption = document.createElement('figcaption');
      caption.textContent = title;
      const failure = document.createElement('p');
      failure.className = 'analysis-image-error';
      failure.hidden = true;
      failure.textContent = 'Не удалось загрузить изображение с сервера.';
      image.addEventListener('error', () => {
        image.hidden = true;
        failure.hidden = false;
      });
      figure.append(image, failure, caption);
      views.append(figure);
      image.src = images[key];
    }
    rgbNote.hidden = Boolean(images.rgb);
    views.dataset.count = String(views.childElementCount);
  }

  function renderResult(data, mask) {
    validateResult(data, mask);
    if (mask) {
      const figure = views.querySelector('[data-k="mask"]');
      mask.alt = figure.querySelector('img').alt;
      figure.querySelector('img').replaceWith(mask);
      figure.querySelector('.analysis-image-error').hidden = true;
    } else {
      renderImages(data.images);
    }
    metrics.replaceChildren();
    for (const [key, label, digits] of metricFields) {
      const item = document.createElement('div');
      const term = document.createElement('dt');
      const value = document.createElement('dd');
      term.textContent = label;
      value.textContent = format(data[key], digits);
      if (data[key] === null) value.classList.add('analysis-unavailable');
      item.append(term, value);
      metrics.append(item);
    }
    // Предупреждения API дополняются указанием фактической области расчёта.
    const messages = [...data.warnings];
    if (!data.boundary_used) {
      messages.unshift('Маска границ не загружена: анализируется весь растр, включая пропуски данных.');
    }
    warningList.replaceChildren(...messages.map(message => {
      const item = document.createElement('li');
      item.textContent = message;
      return item;
    }));
    warnings.hidden = messages.length === 0;
    meta.textContent = `${data.width} × ${data.height} пикселей · ${data.crs} · Порог NDVI: ${format(data.threshold, 6)} · ${data.scl_used ? 'SCL учтена' : 'Без SCL'} · ${data.boundary_used ? 'По маске границ' : 'Весь растр'}`;
  }

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (busy) return;
    clearError();
    try {
      const data = buildPayload();
      setBusy(true);
      showProgress('Загружаем файлы…');
      const response = await requestAnalysis(data);
      renderResult(response);
      analysisId = response.id;
      setResultThreshold(response.threshold);
      form.hidden = true;
      result.hidden = false;
      document.querySelector('#analysis-result-heading').focus();
    } catch (reason) {
      showError(reason.message || 'Не удалось выполнить анализ.');
    } finally {
      setBusy(false);
    }
  });

  newAnalysis.addEventListener('click', () => {
    if (busy) return;
    // Новый расчёт отправляет новые файлы; сохранённые результаты API не перезаписываются.
    form.reset();
    setUploadThreshold(form.elements.threshold.defaultValue);
    analysisId = undefined;
    clearError();
    result.hidden = true;
    views.replaceChildren();
    metrics.replaceChildren();
    warningList.replaceChildren();
    meta.textContent = '';
    form.hidden = false;
    channelInputs[0].focus();
  });
})();
