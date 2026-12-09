(() => {
  'use strict';

  const { softmax, softmaxPartial, plot, sampleCurve, format, bindControls } = Lab;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const number = (value) => value !== 0 && Math.abs(value) < 0.00001
    ? value.toExponential(4).replaceAll('-', '−')
    : format(value);
  const subscript = (index) => '₁₂₃'[index];

  function tableRow(body, label, columns) {
    const row = body.insertRow();
    const header = document.createElement('th');
    header.scope = 'row';
    header.textContent = label;
    row.append(header);
    const cells = Array.from({ length: columns }, () => row.insertCell());
    return { row, cells };
  }

  function initNormalization() {
    const form = byId('softmax-controls');
    const fields = byId('softmax-scores');
    const count = form.elements.count;
    const defaults = [2, 1, 0, -1, -2, -3];
    const scores = [...defaults];
    const bars = byId('softmax-bars');
    const body = byId('softmax-calculations');
    const rows = defaults.map((value, index) => {
      const label = document.createElement('label');
      const field = document.createElement('input');
      label.textContent = `类别 ${index + 1}`;
      field.type = 'number';
      field.inputMode = 'decimal';
      field.min = '-1000';
      field.max = '1000';
      field.step = 'any';
      field.required = true;
      field.defaultValue = value;
      field.className = 'matrix-cell';
      label.append(field);
      fields.append(label);

      // 编辑期间可能出现空值或越界值，计算沿用最近一次有效输入。
      field.addEventListener('input', () => {
        field.setAttribute('aria-invalid', String(!field.validity.valid));
        if (field.validity.valid) scores[index] = field.valueAsNumber;
      });
      field.addEventListener('blur', () => {
        if (!field.validity.valid) field.value = scores[index];
        field.removeAttribute('aria-invalid');
      });

      const bar = document.createElement('li');
      const name = document.createElement('span');
      const rail = document.createElement('span');
      const fill = document.createElement('span');
      const percent = document.createElement('span');
      name.textContent = `类别 ${index + 1}`;
      rail.className = 'probability-rail';
      rail.setAttribute('aria-hidden', 'true');
      fill.className = 'probability-fill';
      percent.className = 'mono';
      rail.append(fill);
      bar.append(name, rail, percent);
      bars.append(bar);
      return { label, field, bar, fill, percent, ...tableRow(body, `类别 ${index + 1}`, 4) };
    });

    form.addEventListener('reset', () => {
      rows.forEach(({ field }, index) => {
        scores[index] = defaults[index];
        field.removeAttribute('aria-invalid');
      });
    });

    const presets = {
      equal: [2, 2, 2, 2, 2, 2],
      peak: [0, 8, 0, 0, 0, 0],
      negative: [-4, -2, -5, -3, -6, -7],
    };
    for (const button of form.querySelectorAll('[data-score-preset]')) {
      button.addEventListener('click', () => {
        const preset = presets[button.dataset.scorePreset];
        rows.forEach(({ field }, index) => {
          scores[index] = preset[index];
          field.value = preset[index];
          field.removeAttribute('aria-invalid');
        });
        count.dispatchEvent(new Event('input', { bubbles: true }));
      });
    }

    bindControls(form, () => {
      const size = count.valueAsNumber;
      const active = scores.slice(0, size);
      const { max, shifted, exp, denominator, probabilities } = softmax(active);
      const winners = active.flatMap((score, index) => score === max ? [index + 1] : []);

      rows.forEach(({ label, field, bar, fill, percent, row, cells }, index) => {
        const hidden = index >= size;
        label.hidden = bar.hidden = row.hidden = hidden;
        field.disabled = hidden;
        if (hidden) return;
        const chance = probabilities[index];
        const width = chance * 100;
        fill.style.width = `${width}%`;
        percent.textContent = `${number(width)}%`;
        bar.classList.toggle('is-predicted', winners.includes(index + 1));
        const values = [active[index], shifted[index], exp[index], chance];
        cells.forEach((cell, column) => { cell.textContent = number(values[column]); });
      });

      write('softmax-denominator', `m = ${number(max)}；Σⱼ exp(xⱼ − m) ≈ ${number(denominator)}`);
      write('softmax-example', `p₁ = exp(${number(shifted[0])}) / Σⱼ exp(xⱼ − m) ≈ ${number(exp[0])} / ${number(denominator)} ≈ ${number(probabilities[0])}`);
      write('softmax-total', format(probabilities.reduce((sum, value) => sum + value, 0)));
      write('softmax-prediction', `类别 ${winners.join('、')}${winners.length > 1 ? '（并列）' : ''}`);
    });
  }

  function initPartials() {
    const form = byId('partial-controls');
    const { output, input, score } = form.elements;
    const defaults = [2, 1, 0];
    const scores = [...defaults];
    const draw = plot(byId('partial-plot'));
    const body = byId('partial-rows');
    const rows = scores.map((_, index) => tableRow(body, `x${subscript(index)}`, 2));

    form.addEventListener('input', (event) => {
      const i = Number(input.value);
      if (event.target === input) score.value = scores[i];
      if (event.target === score) scores[i] = score.valueAsNumber;
    });
    form.addEventListener('reset', () => defaults.forEach((value, index) => { scores[index] = value; }));

    bindControls(form, () => {
      const k = Number(output.value);
      const i = Number(input.value);
      const x = scores[i];
      const same = k === i;
      const { probabilities } = softmax(scores);
      const probability = probabilities[k];
      const slope = softmaxPartial(probabilities, k, i);
      const yk = `y${subscript(k)}`;
      const xi = `x${subscript(i)}`;
      const expression = same ? `${yk}(1 − ${yk})` : `−${yk}y${subscript(i)}`;

      write('partial-score-vector', `x = [${scores.map(format).join(', ')}]`);
      write('partial-plot-title', `改变 ${xi} 时 ${yk} 的概率`);
      write('partial-calculation', `${yk} ≈ ${number(probability)}；∂${yk}/∂${xi} = ${expression} ≈ ${number(slope)}`);
      write('partial-explanation', same
        ? `提高 ${xi} 会提高 ${yk}。分子和分母都增大，但同一类别在总和中的占比变大，曲线向上。`
        : `提高 ${xi} 会降低 ${yk}。${yk} 的分子不变，分母增大，曲线向下。`);

      rows.forEach(({ row, cells }, index) => {
        cells[0].textContent = index === k ? '自身输入' : '其他输入';
        cells[1].textContent = number(softmaxPartial(probabilities, k, index));
        row.classList.toggle('is-selected', index === i);
        if (index === i) row.setAttribute('aria-current', 'true');
        else row.removeAttribute('aria-current');
      });

      const domain = [Number(score.min), Number(score.max)];
      const curve = (value) => softmax(scores.map((original, index) => index === i ? value : original)).probabilities[k];
      const tangent = [Math.max(domain[0], x - 1.6), Math.min(domain[1], x + 1.6)].map((value) => [value, probability + slope * (value - x)]);
      draw({
        x: domain, y: [-0.03, 1.03], xName: xi, yName: yk, cursor: x, yTicks: [0, 0.25, 0.5, 0.75, 1],
        series: [
          { points: sampleCurve(curve, ...domain), ink: 'accent' },
          { points: tangent, ink: 'violet', dash: [7, 4] },
        ],
        markers: [{ point: [x, probability], ink: 'accent' }],
      });
    });
  }

  initNormalization();
  initPartials();
})();
