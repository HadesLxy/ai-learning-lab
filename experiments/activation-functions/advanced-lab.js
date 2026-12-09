(() => {
  'use strict';

  const { activations, rectifier, elu, normalCdf, normalDensity, plot, sampleCurve, format, bindControls } = Lab;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const number = (value) => Math.abs(value) > 0 && Math.abs(value) < 0.00001
    ? value.toExponential(3).replaceAll('-', '−')
    : format(value);
  const slopeText = (value) => value === null ? '不可导' : number(value);
  const domain = [-6, 6];
  const leakyDefault = 0.01;
  const preluDefault = 0.25;
  const rreluDefaults = [1 / 8, 1 / 3];

  function drawCurves(draw, entries, { x, derivative = false, view = domain, guide, y, yTicks, yName } = {}) {
    const series = guide ? [guide] : [];
    const markers = [];
    const current = [];
    const inView = x >= view[0] && x <= view[1];

    for (const { model, ink, dash, positiveInk } of entries) {
      const fn = derivative ? model.derivative : model.apply;
      const jump = derivative && fn(0) === null;
      const value = fn(x);
      if (jump || positiveInk) {
        // 左右两段独立采样，原点处只画单侧极限，避免竖线暗示导数取中间值。
        const left = (input) => jump && input === 0 ? model.leftDerivative : fn(input);
        const right = (input) => jump && input === 0 ? 1 : fn(input);
        series.push({ points: sampleCurve(left, view[0], 0), ink, dash, weight: positiveInk ? 3 : 2 });
        series.push({ points: sampleCurve(right, 0, view[1]), ink: positiveInk ?? ink, dash: positiveInk ? [6, 4] : dash });
        if (jump) {
          markers.push({ point: [0, model.leftDerivative], ink, open: true });
          markers.push({ point: [0, 1], ink: positiveInk ?? ink, open: true });
        }
      } else {
        series.push({ points: sampleCurve(fn, ...view), ink, dash });
      }
      if (inView && value !== null) current.push({ point: [x, value], ink: x > 0 ? positiveInk ?? ink : ink, radius: entries.length > 1 ? 3 : 4 });
    }

    const values = [0, ...series.flatMap(({ points }) => points.map(([, value]) => value))];
    const min = Math.min(...values);
    const max = Math.max(...values);
    const pad = Math.max(0.06, (max - min) * 0.08);
    draw({
      x: view, y: y ?? [min - pad, max + pad], yTicks, yName: yName ?? (derivative ? 'f′(x)' : 'f(x)'),
      series, markers: [...markers, ...current], cursor: inView ? x : undefined,
    });
  }

  function initVariants() {
    const form = byId('variants-controls');
    const { kind, x, leaky, prelu, mode, lower, upper } = form.elements;
    const resample = byId('rrelu-resample');
    const error = byId('rrelu-bounds-error');
    const drawValue = plot(byId('variants-value-plot'));
    const drawDerivative = plot(byId('variants-derivative-plot'));
    let bounds = [...rreluDefaults];
    let sampled;

    function sampleSlope() {
      const [start, end] = bounds;
      sampled = start + Math.random() * (end - start);
    }

    function indicateBounds(valid) {
      error.hidden = valid;
      for (const field of [lower, upper]) field.setAttribute('aria-invalid', String(!valid));
    }

    form.addEventListener('input', (event) => {
      if (event.target === lower || event.target === upper) {
        const next = [lower.valueAsNumber, upper.valueAsNumber];
        const valid = lower.validity.valid && upper.validity.valid && next[0] <= next[1];
        indicateBounds(valid);
        if (!valid || (bounds[0] === next[0] && bounds[1] === next[1])) return;
        bounds = next;
        sampleSlope();
      }
      if (event.target === mode && mode.value === 'train') sampleSlope();
    });
    form.addEventListener('reset', () => {
      bounds = [...rreluDefaults];
      indicateBounds(true);
      sampleSlope();
    });
    resample.addEventListener('click', () => {
      sampleSlope();
      form.dispatchEvent(new Event('input'));
    });
    sampleSlope();

    bindControls(form, () => {
      const selected = kind.value;
      const input = x.valueAsNumber;
      const evaluating = mode.value === 'eval';
      const rrelu = evaluating ? (bounds[0] + bounds[1]) / 2 : sampled;
      const alpha = { relu: 0, leaky: leaky.valueAsNumber, prelu: prelu.valueAsNumber, rrelu }[selected];
      const model = rectifier(alpha);
      const value = model.apply(input);
      const slope = model.derivative(input);
      byId('leaky-parameters').hidden = selected !== 'leaky';
      byId('prelu-parameters').hidden = selected !== 'prelu';
      byId('rrelu-parameters').hidden = selected !== 'rrelu';
      resample.disabled = evaluating || !error.hidden;

      const [start, end] = bounds.map(number);
      const detail = {
        relu: 'ReLU 在负半轴的斜率固定为 0。',
        leaky: 'Leaky ReLU 使用手动指定的超参数。',
        prelu: 'PReLU 在真实训练中会学习 α。这里显示的是滑块模拟值。',
        rrelu: evaluating ? `评估用均值 α = (${start} + ${end}) / 2 ≈ ${number(rrelu)}。`
          : `训练演示在区间 [${start}, ${end}] 均匀采样，当前样本 α ≈ ${number(rrelu)}。`,
      };
      write('variants-alpha', number(alpha));
      write('variants-value', number(value));
      write('variants-derivative', slopeText(slope));
      write('variants-calculation', input < 0
        ? `f(${number(input)}) = α × (${number(input)}) ≈ ${number(value)}；f′(x) = α ≈ ${number(alpha)}`
        : `f(${number(input)}) = ${number(value)}；${input === 0 ? `左导数 = ${number(alpha)}，右导数 = 1` : 'f′(x) = 1'}`);
      write('variants-mode-detail', detail[selected]);
      const entries = [{ model, ink: 'accent', positiveInk: 'blue' }];
      drawCurves(drawValue, entries, { x: input });
      drawCurves(drawDerivative, entries, { x: input, derivative: true });
    });
  }

  function initElu() {
    const form = byId('elu-controls');
    const drawValue = plot(byId('elu-value-plot'));
    const drawDerivative = plot(byId('elu-derivative-plot'));
    const references = [
      { model: activations.relu, ink: 'blue', dash: [7, 4] },
      { model: rectifier(leakyDefault), ink: 'violet', dash: [2, 4] },
    ];

    bindControls(form, () => {
      const alpha = form.elements.alpha.valueAsNumber;
      const x = form.elements.x.valueAsNumber;
      const model = elu(alpha);
      const entries = [...references, { model, ink: 'accent' }];
      write('elu-value', number(model.apply(x)));
      write('elu-derivative', slopeText(model.derivative(x)));
      write('elu-left', number(alpha));
      write('elu-origin', alpha === 1
        ? 'α = 1：左导数与右导数均为 1，原点一阶连续可导。'
        : `α = ${number(alpha)}：左导数与右导数不相等，原点不可导。`);
      write('elu-bound', `负半轴输出大于 −α = ${number(-alpha)}，当 x → −∞ 时趋近这个下界。`);
      const guide = { points: [[domain[0], -alpha], [0, -alpha]], ink: 'muted', dash: [5, 5] };
      drawCurves(drawValue, entries, { x, guide });
      drawCurves(drawDerivative, entries, { x, derivative: true });
    });
  }

  function initGates() {
    const form = byId('gate-controls');
    const drawCoefficients = plot(byId('gate-coefficients-plot'));
    const drawDensity = plot(byId('gate-density-plot'));
    const drawValue = plot(byId('gate-value-plot'));
    const drawDerivative = plot(byId('gate-derivative-plot'));
    const { sigmoid, silu, gelu } = activations;
    const coefficients = [
      { model: sigmoid, ink: 'accent' }, { model: { apply: normalCdf }, ink: 'violet', dash: [7, 4] },
    ];
    const entries = [{ model: silu, ink: 'accent' }, { model: gelu, ink: 'violet', dash: [7, 4] }];
    const densityPoints = sampleCurve(normalDensity, ...domain);

    bindControls(form, () => {
      const x = form.elements.x.valueAsNumber;
      const probability = normalCdf(x);
      const textX = number(x);
      const input = x < 0 ? `(${textX})` : textX;
      write('silu-calculation', `SiLU(${textX}) = ${input} × σ(${textX}) ≈ ${input} × ${number(sigmoid.apply(x))} ≈ ${number(silu.apply(x))}；导数 ≈ ${number(silu.derivative(x))}`);
      write('gelu-calculation', `GELU(${textX}) = ${input} × Φ(${textX}) ≈ ${input} × ${number(probability)} ≈ ${number(gelu.apply(x))}；导数 ≈ ${number(gelu.derivative(x))}`);
      write('gate-density-note', `Φ(${textX}) ≈ ${number(probability)}，表示 x 左侧的总面积。阴影只显示图中可见的区间 [−6, ${textX}]。`);
      drawCurves(drawCoefficients, coefficients, { x, y: [-0.05, 1.05], yTicks: [0, 0.25, 0.5, 0.75, 1], yName: '系数' });
      drawDensity({
        x: domain, y: [0, 0.45], yTicks: [0, 0.1, 0.2, 0.3, 0.4], yName: 'φ(x)', cursor: x,
        series: [{ points: densityPoints, ink: 'violet' }],
        area: { points: sampleCurve(normalDensity, domain[0], x), ink: 'violet' },
        markers: [{ point: [x, normalDensity(x)], ink: 'violet' }],
      });
      drawCurves(drawValue, entries, { x });
      drawCurves(drawDerivative, entries, { x, derivative: true });
    });
  }

  function initSoftplus() {
    const form = byId('softplus-controls');
    const drawValue = plot(byId('softplus-value-plot'));
    const drawDerivative = plot(byId('softplus-derivative-plot'));
    const { softplus, relu } = activations;
    const entries = [{ model: softplus, ink: 'accent' }, { model: relu, ink: 'blue', dash: [7, 4] }];
    bindControls(form, () => {
      const x = form.elements.x.valueAsNumber;
      const textX = number(x);
      write('softplus-value', `Softplus(${textX}) ≈ ${number(softplus.apply(x))}；ReLU(${textX}) = ${number(relu.apply(x))}`);
      write('softplus-derivative', `Softplus′(${textX}) = σ(${textX}) ≈ ${number(softplus.derivative(x))}；ReLU′(${textX}) ${x === 0 ? '不可导' : `= ${slopeText(relu.derivative(x))}`}`);
      drawCurves(drawValue, entries, { x });
      drawCurves(drawDerivative, entries, { x, derivative: true });
    });
  }

  function initComparison() {
    const form = byId('advanced-compare-controls');
    const choices = byId('advanced-compare-choices');
    const readings = byId('advanced-compare-results');
    const draw = plot(byId('advanced-compare-plot'));
    const { relu, silu, gelu, softplus } = activations;
    const average = (rreluDefaults[0] + rreluDefaults[1]) / 2;
    const entries = [
      { name: 'ReLU', model: relu, ink: 'blue', dash: [8, 4], info: '负半轴 α=0', checked: true },
      { name: 'Leaky ReLU', model: rectifier(leakyDefault), ink: 'amber', dash: [3, 4], info: 'α=0.01' },
      { name: 'PReLU', model: rectifier(preluDefault), ink: 'pink', dash: [9, 4], info: 'α 初始为 0.25' },
      { name: 'RReLU', model: rectifier(average), ink: 'sky', dash: [10, 3, 2, 3], info: '评估 α ≈ 0.229167' },
      { name: 'ELU', model: elu(1), ink: 'accent', info: 'α=1', checked: true },
      { name: 'SiLU', model: silu, ink: 'rose', dash: [2, 3], info: '控制系数 σ(x)', checked: true },
      { name: 'GELU', model: gelu, ink: 'violet', dash: [5, 3], info: '控制系数 Φ(x)', checked: true },
      { name: 'Softplus', model: softplus, ink: 'lime', info: 'β=1', checked: true },
    ];
    const fields = entries.map(({ name, ink, dash, checked }) => {
      const label = document.createElement('label');
      label.className = 'checkbox-field';
      const field = document.createElement('input');
      field.type = 'checkbox';
      field.defaultChecked = Boolean(checked);
      const key = document.createElement('span');
      key.className = 'plot-key';
      key.dataset.ink = ink;
      if (dash) key.setAttribute('data-dash', '');
      key.textContent = name;
      label.append(field, key);
      choices.append(label);
      return field;
    });

    bindControls(form, () => {
      const selected = entries.filter((_, index) => fields[index].checked);
      const x = form.elements.x.valueAsNumber;
      const zoom = form.elements.zoom.checked;
      const view = zoom ? [-2.5, 0.5] : domain;
      const derivative = form.elements.view.value === 'derivative';
      write('advanced-compare-title', derivative ? '导函数对比' : '原函数对比');
      const reading = `x = ${number(x)}`;
      write('advanced-compare-note', selected.length === 0 ? '选择至少一个函数即可绘制曲线。'
        : (x < view[0] || x > view[1]) ? `${reading} 在放大范围之外，下面仍会显示读数。` : `${reading} · 已选 ${selected.length} 个函数。`);

      const rows = selected.map(({ name, ink, dash, model, info }) => {
        const row = document.createElement('tr');
        const header = document.createElement('th');
        header.scope = 'row';
        const key = document.createElement('span');
        key.className = 'plot-key';
        key.dataset.ink = ink;
        if (dash) key.setAttribute('data-dash', '');
        key.textContent = name;
        header.append(key);
        row.append(header);
        for (const value of [number(model.apply(x)), slopeText(model.derivative(x)), info]) row.insertCell().textContent = value;
        return row;
      });
      readings.replaceChildren(...rows);
      drawCurves(draw, selected, { x, derivative, view });
    });
  }

  initVariants();
  initElu();
  initGates();
  initSoftplus();
  initComparison();
})();
