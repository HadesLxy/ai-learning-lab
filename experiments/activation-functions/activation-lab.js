(() => {
  'use strict';

  const { activations, format, factor, addBias, bindControls, plot, sampleCurve } = Lab;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };

  function initComposition() {
    const form = byId('composition-controls');
    const draw = plot(byId('composition-plot'));
    const domain = [-6, 6];

    bindControls(form, () => {
      const fields = form.elements;
      const [x, a, b, c, d] = ['x', 'a', 'b', 'c', 'd'].map((name) => fields[name].valueAsNumber);
      const useRelu = fields.relu.checked;
      const first = (value) => a * value + b;
      const linear = (value) => c * first(value) + d;
      const withRelu = (value) => c * activations.relu.apply(first(value)) + d;
      const y = first(x);
      const signal = useRelu ? activations.relu.apply(y) : y;

      write('composition-mode', useRelu ? '当前使用 ReLU 路径' : '当前使用无激活路径');
      write('composition-first', `y = ax + b = ${addBias(`${factor(a)} × ${factor(x)}`, b)} = ${format(y)}`);
      const middle = useRelu ? `r = max(0, ${format(y)}) = ${format(signal)}；` : '';
      const second = addBias(`${factor(c)} × ${factor(signal)}`, d);
      write('composition-second', `${middle}z = c${useRelu ? 'r' : 'y'} + d = ${second} = ${format(c * signal + d)}`);
      write('composition-merged', `无激活时 z = (ca)x + (cb + d) = ${addBias(`${format(c * a)}x`, c * b + d)}`);

      const bend = -b / a;
      const nonlinearX = bend > domain[0] && bend < domain[1] ? [domain[0], bend, domain[1]] : domain;
      const linearPoints = domain.map((value) => [value, linear(value)]);
      const nonlinearPoints = nonlinearX.map((value) => [value, withRelu(value)]);
      const candidates = [0, ...linearPoints.map(([, value]) => value), ...nonlinearPoints.map(([, value]) => value)];
      const min = Math.min(...candidates);
      const max = Math.max(...candidates);
      const padding = Math.max(0.25, (max - min) * 0.1);
      draw({
        x: domain, y: [min - padding, max + padding], yName: 'z', cursor: x,
        series: [
          { points: nonlinearPoints, ink: 'accent', weight: useRelu ? 3 : 2 },
          { points: linearPoints, ink: 'blue', dash: [6, 4], weight: useRelu ? 2 : 3 },
        ],
        markers: [{ point: [x, c * signal + d], ink: useRelu ? 'accent' : 'blue' }],
      });
    });
  }

  function initCurves() {
    const form = byId('curve-controls');
    const drawFunction = plot(byId('function-plot'));
    const drawDerivative = plot(byId('derivative-plot'));
    const readings = byId('curve-readings');
    const template = byId('curve-reading-template');
    const domain = [-6, 6];
    const unitTicks = [0, 0.25, 0.5, 0.75, 1];
    const info = {
      step: { title: '阶跃函数', ink: 'blue', formula: 'H(x) = 0（x < 0），1（x ≥ 0）；H′(x) = 0（x ≠ 0）', details: '输出 {0, 1} · 最大导数 0（x ≠ 0） · x = 0 处跳跃，不可导。' },
      sigmoid: { title: 'Sigmoid', ink: 'accent', formula: 'σ(x) = 1 / (1 + exp(−x))；σ′(x) = σ(x)(1 − σ(x))', details: '输出 (0, 1) · 最大导数 0.25（x = 0） · 处处可导。' },
      tanh: { title: 'Tanh', ink: 'blue', dash: [7, 4], formula: 'tanh(x) = 2σ(2x) − 1；tanh′(x) = 1 − tanh²(x)', details: '输出 (−1, 1) · 最大导数 1（x = 0） · 处处可导。' },
      relu: { title: 'ReLU', ink: 'violet', dash: [2, 4], formula: 'ReLU(x) = max(0, x)；ReLU′(x) = 0（x < 0），1（x > 0）', details: '输出 [0, +∞) · 最大导数 1（x > 0） · x = 0 处左右斜率不同，不可导。' },
    };
    const cards = Object.entries(info).map(([kind, entry]) => {
      const card = template.content.firstElementChild.cloneNode(true);
      card.dataset.curve = kind;
      const field = (name) => card.querySelector(`[data-field="${name}"]`);
      field('title').textContent = entry.title;
      field('title').dataset.ink = entry.ink;
      if (entry.dash) field('title').setAttribute('data-dash', '');
      field('formula').textContent = entry.formula;
      field('details').textContent = entry.details;
      readings.append(card);
      return { card, kind, value: field('value'), derivative: field('derivative') };
    });

    function curves(kinds, x, derivative) {
      const series = [];
      const markers = [];
      const current = [];
      for (const kind of kinds) {
        const { ink, dash } = info[kind];
        const fn = derivative ? activations[kind].derivative : activations[kind].apply;
        // 不连续的两侧独立画线，端点用空心圆明确标注。
        if (kind === 'step' || (derivative && kind === 'relu')) {
          const top = kind === 'step' && derivative ? 0 : 1;
          series.push({ points: [[-6, 0], [0, 0]], ink, dash }, { points: [[0, top], [6, top]], ink, dash });
          markers.push({ point: [0, 0], ink, open: true });
          if (top !== 0) markers.push({ point: [0, top], ink, open: derivative });
        } else {
          series.push({ points: sampleCurve(fn, ...domain), ink, dash });
        }
        if (fn(x) !== null) current.push({ point: [x, fn(x)], ink, radius: kinds.length > 1 ? 2.8 : 4 });
      }
      return { series, markers: [...markers, ...current] };
    }

    bindControls(form, () => {
      const kind = form.elements.kind.value;
      const x = form.elements.x.valueAsNumber;
      const kinds = kind === 'compare' ? ['sigmoid', 'tanh', 'relu'] : [kind];
      for (const card of cards) {
        card.card.hidden = !kinds.includes(card.kind);
        if (card.card.hidden) continue;
        const fn = activations[card.kind];
        const derivative = fn.derivative(x);
        card.value.textContent = format(fn.apply(x));
        card.derivative.textContent = derivative === null ? '不可导' : format(derivative);
      }

      let range = { y: [-0.12, 1.12], yTicks: unitTicks };
      if (kind === 'tanh') range = { y: [-1.15, 1.15], yTicks: [-1, -0.5, 0, 0.5, 1] };
      if (kind === 'relu') range = { y: [-0.5, 6.5], yTicks: [0, 2, 4, 6] };
      if (kind === 'compare') range = { y: [-1.25, 6.5], yTicks: [-1, 0, 2, 4, 6] };
      drawFunction({ x: domain, cursor: x, yName: 'f(x)', ...range, ...curves(kinds, x, false) });
      drawDerivative({ x: domain, cursor: x, yName: 'f′(x)', y: [-0.12, 1.12], yTicks: unitTicks, ...curves(kinds, x, true) });
    });
  }

  function initTransform() {
    const form = byId('transform-controls');
    const draw = plot(byId('transform-plot'));
    const { stage } = form.elements;
    const previous = byId('transform-previous');
    const next = byId('transform-next');
    const sigmoid = activations.sigmoid.apply;
    const domain = [-5, 5];
    const stages = [
      { name: '原始 Sigmoid', expression: 'σ(x)', fn: sigmoid, detail: '以 Sigmoid 为起点。x = 0 时输出 0.5，输出范围是 (0, 1)。' },
      { name: '横向压缩', expression: 'σ(2x)', fn: (x) => sigmoid(2 * x), detail: '把输入乘以 2。同一个输出现在只需要原来一半的横坐标。' },
      { name: '纵向拉伸', expression: '2σ(2x)', fn: (x) => 2 * sigmoid(2 * x), detail: '把输出乘以 2。每个纵坐标变为原来的两倍，输出范围是 (0, 2)。' },
      { name: '向下平移', expression: '2σ(2x) − 1', fn: (x) => 2 * sigmoid(2 * x) - 1, detail: '把每个纵坐标减去 1。曲线穿过原点，输出范围变为 (−1, 1)，与 Tanh 重合。' },
    ];

    function advance(change) {
      stage.value = String(Number(stage.value) + change);
      stage.dispatchEvent(new Event('input', { bubbles: true }));
    }

    previous.addEventListener('click', () => advance(-1));
    next.addEventListener('click', () => advance(1));
    bindControls(form, () => {
      const index = Number(stage.value);
      const x = form.elements.x.valueAsNumber;
      const current = stages[index];
      const value = current.fn(x);
      previous.disabled = index === 0;
      next.disabled = index === stages.length - 1;
      byId('transform-reference').hidden = index === 0;
      write('transform-caption', `第 ${index + 1} 步 · ${current.name}`);
      write('transform-value', `x = ${format(x)} 时，${current.expression} ≈ ${format(value)}`);
      write('transform-explanation', current.detail);

      const series = [];
      if (index > 0) series.push({ points: sampleCurve(stages[index - 1].fn, ...domain), ink: 'blue', dash: [6, 4] });
      series.push({ points: sampleCurve(current.fn, ...domain), ink: 'accent' });
      draw({ x: domain, y: [-1.2, 2.2], yTicks: [-1, 0, 1, 2], cursor: x, series, markers: [{ point: [x, value], ink: 'accent' }] });
    });
  }

  function initGradient() {
    const form = byId('gradient-controls');
    const { layers, layer, factor: local } = form.elements;
    const draw = plot(byId('gradient-plot'));
    const factors = Array(Number(layers.max)).fill(local.valueAsNumber);
    const scientific = (value) => value === 0 ? '0' : value.toExponential(4).replace('-', '−');

    function syncLayerControl() {
      const count = layers.valueAsNumber;
      const selected = Math.min(Number(layer.value), count - 1);
      if (layer.options.length !== count) {
        layer.replaceChildren(...Array.from({ length: count }, (_, index) => new Option(`第 ${index + 1} 层`, String(index))));
        layer.value = String(selected);
      }
      local.value = factors[selected];
    }

    form.addEventListener('input', (event) => {
      if (event.target === local) factors[Number(layer.value)] = local.valueAsNumber;
      else syncLayerControl();
    });
    form.addEventListener('reset', () => factors.fill(Number(local.defaultValue)));
    for (const button of form.querySelectorAll('[data-gradient-preset]')) {
      button.addEventListener('click', () => {
        factors.fill(Number(button.dataset.gradientPreset));
        syncLayerControl();
        local.dispatchEvent(new Event('input', { bubbles: true }));
      });
    }

    syncLayerControl();
    bindControls(form, () => {
      syncLayerControl();
      const count = layers.valueAsNumber;
      const index = Number(layer.value) + 1;
      const products = [1];
      for (const value of factors.slice(0, count)) products.push(products.at(-1) * value);
      const final = products[count];
      const firstZero = products.indexOf(0);
      write('gradient-final', scientific(final));
      write('gradient-log', final > 0 ? format(Math.log10(final)) : '未定义（乘积为 0）');
      write('gradient-calc', `G(${index}) = G(${index - 1}) × g(${index}) = ${scientific(products[index - 1])} × ${format(factors[index - 1])} ≈ ${scientific(products[index])}`);
      byId('gradient-zero').hidden = firstZero === -1;
      if (firstZero !== -1) write('gradient-zero', `从第 ${firstZero} 层起乘积为 0。零值没有对数坐标，因此曲线在上一层停止。`);

      const points = products.slice(0, firstZero === -1 ? products.length : firstZero).map((value, depth) => [depth, Math.log10(value)]);
      const step = Math.max(1, Math.ceil(Math.abs(points.at(-1)[1]) / 4));
      const yTicks = [-4 * step, -3 * step, -2 * step, -step, 0];
      const xTicks = [...new Set(Array.from({ length: 5 }, (_, tick) => Math.round(tick * count / 4)))];
      const markers = [{ point: points.at(-1), ink: 'accent' }];
      if (index < points.length - 1) markers.push({ point: points[index], ink: 'violet' });
      draw({
        x: [0, count], xTicks, xName: '层数', y: [yTicks[0], 0], yTicks, yName: '累计乘积',
        formatY: (exponent) => `10^${format(exponent)}`, cursor: index,
        series: [{ points, ink: 'accent' }], markers,
      });
    });
  }

  initComposition();
  initCurves();
  initTransform();
  initGradient();
})();
