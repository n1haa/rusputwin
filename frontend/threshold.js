function bindNdviSlider(slider) {
  const output = document.querySelector(`output[for="${slider.id}"]`);
  const step = slider.step;
  const format = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 6 });
  const update = () => { output.value = format.format(slider.valueAsNumber); };
  slider.addEventListener('input', () => {
    if (slider.step === 'any') {
      const value = slider.value;
      slider.step = step;
      slider.value = value;
    }
    update();
  });
  return value => {
    // Опубликованный из CLI порог может не совпадать с шагом ползунка.
    const steps = (Number(value) - Number(slider.min)) / Number(step);
    slider.step = Math.abs(steps - Math.round(steps)) < 1e-9 ? step : 'any';
    slider.value = String(value);
    update();
  };
}

function bindNdviRecalculation(form, apply, lock) {
  const slider = form.elements.threshold;
  const setSlider = bindNdviSlider(slider);
  const submit = form.querySelector('button[type="submit"]');
  const reset = form.querySelector('[data-reset]');
  const status = form.querySelector('[role="status"]');
  const error = form.querySelector('[role="alert"]');
  let busy = false;

  async function recalculate() {
    if (busy) return;
    busy = slider.disabled = submit.disabled = reset.disabled = true;
    lock(true);
    error.hidden = true;
    status.textContent = 'Пересчитываем результаты…';
    try {
      await apply(slider.valueAsNumber);
      status.textContent = 'Маска и показатели обновлены.';
    } catch (reason) {
      status.textContent = '';
      error.textContent = reason.message || 'Не удалось пересчитать результаты.';
      error.hidden = false;
    } finally {
      busy = slider.disabled = submit.disabled = reset.disabled = false;
      lock(false);
    }
  }

  form.addEventListener('submit', event => {
    event.preventDefault();
    void recalculate();
  });
  reset.addEventListener('click', () => {
    if (busy) return;
    setSlider(slider.defaultValue);
    void recalculate();
  });

  return value => {
    setSlider(value);
    error.hidden = true;
    status.textContent = '';
  };
}

async function requestNdviRecalculation(base, threshold) {
  let response;
  try {
    response = await fetch(`${base}/recalculate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ threshold }),
    });
  } catch {
    throw new Error('Не удалось соединиться с сервером. Повторите пересчёт.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof data?.detail === 'string'
      ? data.detail
      : `Не удалось пересчитать результаты (HTTP ${response.status}).`);
  }
  const url = data?.images?.mask;
  const prefix = `${base}/recalculations/`;
  if (data?.threshold !== threshold || typeof url !== 'string' || !url.startsWith(prefix) ||
      !/^[a-f0-9]{32}\/mask\.png$/.test(url.slice(prefix.length))) {
    throw new Error('Сервер вернул некорректный результат пересчёта.');
  }
  const mask = new Image();
  mask.src = url;
  try {
    await mask.decode();
  } catch {
    throw new Error('Не удалось загрузить новую маску. Повторите пересчёт.');
  }
  return { data, mask };
}
