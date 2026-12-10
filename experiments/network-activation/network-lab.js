(() => {
  'use strict';

  const { activations, softmax, bindControls, shapeTuple, format } = Lab;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const formatPercent = (value) => `${value > 0 && value < 0.000001 ? value.toExponential(3).replace('-', '−') : format(value)}%`;
  const structureForm = byId('network-structure-controls');
  const outputForm = byId('network-output-controls');
  const moduleRows = byId('network-module-rows');
  const moduleChildren = byId('network-module-children');
  const codeView = byId('network-code');
  const previous = byId('network-previous');
  const next = byId('network-next');
  const copyButton = byId('network-copy-code');
  const diagram = byId('network-diagram');
  const context = diagram.getContext('2d');

  const hiddenActivations = [
    { label: '无激活' },
    { label: 'ReLU', code: 'nn.ReLU()' },
    { label: 'Sigmoid', code: 'nn.Sigmoid()' },
    { label: 'Tanh', code: 'nn.Tanh()' },
    { label: 'Leaky ReLU', code: 'nn.LeakyReLU(negative_slope=0.01)' },
    { label: 'PReLU', code: 'nn.PReLU(num_parameters=1, init=0.25)', parameters: 1 },
    { label: 'RReLU', code: 'nn.RReLU(lower=1/8, upper=1/3)' },
    { label: 'ELU', code: 'nn.ELU(alpha=1.0)' },
    { label: 'SiLU', code: 'nn.SiLU()' },
    { label: 'GELU', code: 'nn.GELU(approximate="none")' },
    { label: 'Softplus', code: 'nn.Softplus(beta=1.0)' },
  ];
  const taskMethods = { binary: 'Sigmoid', multiclass: 'Softmax', regression: '线性输出' };
  let diagramLayers = [];
  let modelView;
  let selectedStep = 0;

  function rangeField({ name, text, min, max, value, step = 1 }) {
    const field = document.createElement('div');
    const label = document.createElement('label');
    const output = document.createElement('output');
    const input = document.createElement('input');
    field.className = 'range-field';
    input.id = `network-${name}`;
    input.name = name;
    input.type = 'range';
    input.min = min;
    input.max = max;
    input.step = step;
    input.defaultValue = value;
    label.htmlFor = input.id;
    label.textContent = text;
    output.htmlFor.add(input.id);
    output.dataset.valueFor = name;
    field.append(label, output, input);
    return { field, input };
  }

  const defaultWidths = [5, 3, 4, 3];
  const defaultActivations = ['ReLU', 'Tanh', 'ReLU', 'GELU'];
  const hiddenControls = byId('network-hidden-controls');
  const stages = defaultWidths.map((size, index) => {
    const group = document.createElement('fieldset');
    const legend = document.createElement('legend');
    const stageName = `隐藏层 ${index + 1}`;
    const width = rangeField({ name: `units-${index + 1}`, text: '神经元数', min: 1, max: 8, value: size });
    const selectField = document.createElement('div');
    const wrap = document.createElement('div');
    const select = document.createElement('select');
    const label = document.createElement('label');
    group.className = 'network-stage-controls controls';
    legend.textContent = stageName;
    selectField.className = 'select-field';
    wrap.className = 'select-wrap';
    select.id = `network-activation-${index + 1}`;
    label.htmlFor = select.id;
    label.textContent = '激活函数';
    select.append(...hiddenActivations.map((activation, item) => {
      const selected = activation.label === defaultActivations[index];
      return new Option(activation.label, String(item), selected, selected);
    }));
    wrap.append(select);
    selectField.append(label, wrap);
    group.append(legend, width.field, selectField);
    hiddenControls.append(group);
    return { group, name: stageName, input: width.input, select };
  });

  const scoreControls = byId('network-class-scores');
  const scores = [2, 1, 0, -1, -2, -3].map((value, index) => {
    const slider = rangeField({ name: `score-${index + 1}`, text: `类别 ${index + 1} 得分`, min: -12, max: 12, step: 0.1, value });
    scoreControls.append(slider.field);
    return slider;
  });
  const bars = byId('network-probability-bars');
  const barRows = scores.map((_, index) => {
    const row = document.createElement('li');
    const label = document.createElement('span');
    const rail = document.createElement('span');
    const fill = document.createElement('span');
    const value = document.createElement('span');
    label.textContent = `类别 ${index + 1}`;
    rail.className = 'probability-rail';
    rail.setAttribute('aria-hidden', 'true');
    fill.className = 'probability-fill';
    value.className = 'mono';
    rail.append(fill);
    row.append(label, rail, value);
    bars.append(row);
    return { row, fill, value };
  });

  function readHead() {
    const task = outputForm.elements.task.value;
    const width = task === 'multiclass' ? outputForm.elements.classes.valueAsNumber : 1;
    return { task, width, method: taskMethods[task] };
  }

  function drawNetwork() {
    if (!context || !diagramLayers.length) return;
    const width = diagram.clientWidth;
    const height = diagram.clientHeight;
    if (!width || !height) return;
    const density = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * density);
    const pixelHeight = Math.round(height * density);
    if (diagram.width !== pixelWidth) diagram.width = pixelWidth;
    if (diagram.height !== pixelHeight) diagram.height = pixelHeight;
    context.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);
    context.clearRect(0, 0, width, height);

    const styles = getComputedStyle(diagram);
    const color = (name) => styles.getPropertyValue(`--${name}`).trim();
    const gap = (width - 92) / (diagramLayers.length - 1);
    const center = (height + 2) / 2;
    const columns = diagramLayers.map((layer, index) => ({
      ...layer,
      x: 46 + index * gap,
      ys: Array.from({ length: layer.width }, (_, item) => center + (item - (layer.width - 1) / 2) * 25),
    }));
    const step = modelView.steps[selectedStep];

    // 图中每根连线代表相邻两层之间的一个权重，所有连线先于节点绘制。
    function drawConnections(active) {
      context.strokeStyle = color(active ? 'accent' : 'muted');
      context.lineWidth = active ? 1.5 : 1;
      context.globalAlpha = active ? 0.64 : 0.29;
      context.beginPath();
      columns.forEach((right, index) => {
        const highlighted = index === step.layer && step.type === 'linear';
        if (index === 0 || highlighted !== active) return;
        const left = columns[index - 1];
        for (const y1 of left.ys) {
          for (const y2 of right.ys) {
            context.moveTo(left.x, y1);
            context.lineTo(right.x, y2);
          }
        }
      });
      context.stroke();
    }
    drawConnections(false);
    drawConnections(true);
    context.globalAlpha = 1;
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    for (const [index, { x, ys, ink, title, width: units }] of columns.entries()) {
      const active = index === step.layer;
      context.fillStyle = color(active ? 'accent' : 'text');
      context.font = '600 14px system-ui, sans-serif';
      context.fillText(title, x, 21);
      context.fillStyle = color(ink);
      context.font = '13px ui-monospace, Consolas, monospace';
      context.fillText(String(units), x, height - 18);
      context.strokeStyle = color(ink);
      context.lineWidth = active ? 2.6 : 1.5;
      for (const y of ys) {
        context.beginPath();
        context.arc(x, y, 7.5, 0, Math.PI * 2);
        context.fillStyle = color(`${ink}-soft`);
        context.fill();
        context.stroke();
      }
    }
  }

  function moduleRow(step, batch) {
    const row = document.createElement('tr');
    const header = document.createElement('th');
    const module = document.createElement('code');
    header.scope = 'row';
    header.textContent = step.stage;
    row.append(header);
    module.className = `network-module network-module-${step.type}`;
    module.textContent = step.code;
    row.insertCell().append(module);
    for (const value of [shapeTuple([batch, step.input]), shapeTuple([batch, step.output]), step.parameters]) {
      row.insertCell().textContent = value;
    }
    return row;
  }

  function renderStructure() {
    const fields = structureForm.elements;
    const batch = fields.batch.valueAsNumber;
    const features = fields.features.valueAsNumber;
    const depth = fields.depth.valueAsNumber;
    const featuresOut = fields.featuresOut.valueAsNumber;
    const steps = [];
    let width = features;
    diagramLayers = [{ title: '输入', width: features, ink: 'blue' }];

    function addLinear(stage, layer, name, output) {
      steps.push({ stage, layer, name, type: 'linear', code: `nn.Linear(${width}, ${output})`, input: width, output, parameters: (width + 1) * output });
      width = output;
    }

    stages.forEach(({ group, name, input, select }, index) => {
      group.hidden = index >= depth;
      if (group.hidden) return;
      const activation = hiddenActivations[Number(select.value)];
      const layer = index + 1;
      addLinear(name, layer, `linear${layer}`, input.valueAsNumber);
      if (activation.code) {
        steps.push({
          stage: name, layer, name: `activation${layer}`, type: 'activation', code: activation.code,
          input: width, output: width, parameters: activation.parameters ?? 0,
        });
      }
      diagramLayers.push({ title: name, width, ink: 'accent' });
    });
    addLinear('输出层', depth + 1, 'output', featuresOut);
    diagramLayers.push({ title: '输出', width: featuresOut, ink: 'violet' });
    diagram.style.setProperty('--topology-width', `${Math.max(288, diagramLayers.length * 80)}px`);

    const parameters = steps.reduce((sum, step) => sum + step.parameters, 0);
    write('network-hidden-count', depth);
    write('network-module-count', steps.length);
    write('network-parameter-count', parameters);
    write('network-parameter-formula', `Linear 参数量 = (输入特征数 + 1) × 输出特征数。当前总量 = ${steps.filter((step) => step.parameters > 0).map((step) => step.parameters).join(' + ')} = ${parameters}。`);
    write('network-output-config', `模型输出形状 ${shapeTuple([batch, featuresOut])}`);
    moduleRows.replaceChildren(...steps.map((step) => moduleRow(step, batch)));
    moduleChildren.replaceChildren(...steps.map(moduleChild));
    modelView = { batch, steps, parameters, source: renderCode(steps, batch, features, featuresOut, parameters) };
    write('network-copy-status', '');
    showStep(0);
  }

  function moduleChild(step, index) {
    const item = document.createElement('li');
    const button = document.createElement('button');
    const name = document.createElement('code');
    const caption = document.createElement('span');
    button.type = 'button';
    button.className = `button network-child network-child-${step.type}`;
    name.textContent = `self.${step.name}`;
    caption.textContent = `${step.stage} · ${step.code.split('(')[0]}`;
    button.append(name, caption);
    button.addEventListener('click', () => showStep(index, true));
    item.append(button);
    return item;
  }

  function forwardLine(step) {
    return `x = self.${step.name}(x)`;
  }

  function renderCode(steps, batch, features, featuresOut, parameters) {
    const prefix = [
      'import torch', 'from torch import nn', '', '', 'class CustomNetwork(nn.Module):',
      '    def __init__(self):', '        super().__init__()', '        # 定义并注册每个子模块',
      ...steps.map((step) => `        self.${step.name} = ${step.code}  # ${step.stage}`),
      '', '    def forward(self, x):', '        # 按顺序调用子模块',
    ];
    const body = steps.map((step) => `        ${forwardLine(step)}`);
    const suffix = [
      '        return x', '', '', '# 实例化模型，并准备一批输入样本',
      'model = CustomNetwork()', 'model.eval()', `x = torch.zeros(${shapeTuple([batch, features])})`,
      '', '# 通过 model(x) 执行一次前向传播', 'with torch.no_grad():', '    y = model(x)', '',
      `assert y.shape == ${shapeTuple([batch, featuresOut])}`,
      `assert sum(p.numel() for p in model.parameters()) == ${parameters}`, 'print(y.shape)', '',
    ];
    const lines = [...prefix, ...body, ...suffix];
    const fragment = document.createDocumentFragment();
    lines.forEach((line, index) => {
      if (index > 0) fragment.append('\n');
      const step = index - prefix.length;
      if (step >= 0 && step < body.length) {
        const highlight = document.createElement('span');
        highlight.dataset.forwardStep = step;
        highlight.textContent = line;
        fragment.append(highlight);
      } else fragment.append(line);
    });
    codeView.replaceChildren(fragment);
    codeView.parentElement.scrollTop = 0;
    return lines.join('\n');
  }

  function showStep(index, revealCode = false) {
    selectedStep = index;
    const { steps, batch, parameters } = modelView;
    const step = steps[index];
    const isLinear = step.type === 'linear';
    previous.disabled = index === 0;
    next.disabled = index === steps.length - 1;
    write('network-step-position', `第 ${index + 1} 步 / 共 ${steps.length} 步`);
    write('network-step-component', `${step.stage} · ${step.code}`);
    write('network-step-line', forwardLine(step));
    write('network-step-input', shapeTuple([batch, step.input]));
    write('network-step-output', shapeTuple([batch, step.output]));
    write('network-step-weight', isLinear ? shapeTuple([step.output, step.input]) : step.parameters ? shapeTuple([step.parameters]) : '无');
    write('network-step-bias', isLinear ? shapeTuple([step.output]) : '无');
    write('network-step-parameters', step.parameters);
    write('network-step-total', parameters);
    write('network-step-math', isLinear
      ? `Y = XWᵀ + b。最后一维映射为 ${step.output} 个特征，批量维度保持 ${batch}。参数为 ${step.output} × ${step.input} + ${step.output} = ${step.parameters}。`
      : `Y = f(X)。激活逐元素计算，形状保持 ${shapeTuple([batch, step.output])}。${step.parameters ? '此 PReLU 的所有特征共用一个可学习斜率。' : ''}`);

    write('network-diagram-current', `当前步骤 ${index + 1} · ${step.stage} · ${step.code}`);
    diagram.setAttribute('aria-label', `全连接网络。${diagramLayers.map(({ title, width }) => `${title} ${width} 个节点`).join('，')}。当前步骤：${step.stage} ${step.code}。`);
    drawNetwork();
    for (const [item, row] of [...moduleRows.children].entries()) {
      row.classList.toggle('is-selected', item === index);
      if (item === index) row.setAttribute('aria-current', 'step');
      else row.removeAttribute('aria-current');
      moduleChildren.children[item].firstElementChild.setAttribute('aria-pressed', String(item === index));
    }
    codeView.querySelector('[aria-current]')?.removeAttribute('aria-current');
    const line = codeView.querySelector(`[data-forward-step="${index}"]`);
    line.setAttribute('aria-current', 'step');
    if (revealCode) {
      const frame = codeView.parentElement;
      const bounds = frame.getBoundingClientRect();
      const lineBounds = line.getBoundingClientRect();
      if (lineBounds.top < bounds.top || lineBounds.bottom > bounds.bottom) {
        frame.scrollTop += lineBounds.top - bounds.top - frame.clientHeight / 3;
      }
    }
  }

  async function copyCode() {
    const source = modelView.source;
    let copied = false;
    try {
      await navigator.clipboard.writeText(source);
      copied = true;
    } catch {
      // 本地文件或受限浏览器可以使用选区复制作为后备。
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(codeView);
      selection.removeAllRanges();
      selection.addRange(range);
      try { copied = document.execCommand('copy'); } catch { /* 保留选区供手动复制。 */ }
      if (copied) selection.removeAllRanges();
    }
    write('network-copy-status', copied ? '已复制完整代码。' : '已选中代码，可按 Ctrl+C 或 ⌘+C 复制。');
  }

  function renderReadouts(readings) {
    const items = readings.map(([name, value]) => {
      const item = document.createElement('div');
      const term = document.createElement('dt');
      const detail = document.createElement('dd');
      term.textContent = name;
      detail.textContent = value;
      item.append(term, detail);
      return item;
    });
    byId('network-prediction-readouts').replaceChildren(...items);
  }

  function renderBinary(fields) {
    const score = fields.binaryScore.valueAsNumber;
    const threshold = fields.threshold.valueAsNumber;
    const probability = activations.sigmoid.apply(score);
    const positive = probability >= threshold;
    write('network-prediction-formula', `p = σ(z) = 1 / (1 + exp(−z))；z = ${format(score)}`);
    renderReadouts([['正类概率 p', format(probability)], ['负类概率 1 − p', format(1 - probability)], ['阈值判定', `类别 ${positive ? '1' : '0'}`]]);
    write('network-prediction-note', `规则是 p ≥ ${format(threshold)} 时判为正类，否则判为负类。`);
  }

  function renderMulticlass(count) {
    const logits = scores.slice(0, count).map(({ input }) => input.valueAsNumber);
    const { max, probabilities } = softmax(logits);
    const winners = [];
    barRows.forEach(({ row, fill, value }, index) => {
      row.hidden = index >= count;
      if (row.hidden) return;
      const percent = probabilities[index] * 100;
      const winner = logits[index] === max;
      if (winner) winners.push(index + 1);
      row.classList.toggle('is-predicted', winner);
      fill.style.width = `${percent}%`;
      value.textContent = formatPercent(percent);
    });
    const total = probabilities.reduce((sum, probability) => sum + probability, 0);
    const winnerText = `类别 ${winners.join('、')}${winners.length > 1 ? '（并列）' : ''}`;
    write('network-prediction-formula', `pₖ = exp(zₖ − m) / Σⱼ exp(zⱼ − m)；m = max(z) = ${format(max)}`);
    renderReadouts([['概率总和', format(total)], ['最高概率类别', winnerText]]);
    write('network-prediction-note', '同一个样本的所有类别共享分母。计算时先减最大得分，避免指数溢出。');
  }

  function renderRegression(fields) {
    const score = fields.regressionScore.valueAsNumber;
    write('network-prediction-formula', `ŷ = z = ${format(score)}`);
    renderReadouts([['预测数值', format(score)]]);
    write('network-prediction-note', '最后一个 Linear 的输出直接作为实数预测值。');
  }

  function renderOutput() {
    const head = readHead();
    const fields = outputForm.elements;
    const { task, width } = head;
    for (const name of ['binary', 'multiclass', 'regression']) {
      byId(`network-${name}-controls`).hidden = name !== task;
    }
    scores.forEach(({ field }, index) => { field.hidden = index >= width; });
    bars.hidden = task !== 'multiclass';
    write('network-output-method', `${width} 个输出神经元 · ${head.method}`);
    if (task === 'binary') renderBinary(fields);
    else if (task === 'multiclass') renderMulticlass(width);
    else renderRegression(fields);
  }

  if (context) {
    new ResizeObserver(drawNetwork).observe(diagram);
    document.addEventListener('lab-theme-change', drawNetwork);
  }
  previous.addEventListener('click', () => showStep(selectedStep - 1, true));
  next.addEventListener('click', () => showStep(selectedStep + 1, true));
  byId('network-restart').addEventListener('click', () => showStep(0, true));
  copyButton.addEventListener('click', copyCode);
  bindControls(structureForm, renderStructure);
  bindControls(outputForm, renderOutput);
})();
