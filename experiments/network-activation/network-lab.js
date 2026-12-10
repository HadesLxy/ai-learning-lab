(() => {
  'use strict';

  const { activations, softmax, bindControls, shapeTuple, format, linearLayout } = Lab;
  const { activationOptions: hiddenActivations, outputActivations, linearParameters, evaluate, moduleRegistration, registeredParameters, parameterCounts, pythonExample } = Lab.networkModel;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const formatPercent = (value) => `${value > 0 && value < 0.000001 ? value.toExponential(3).replace('-', '−') : format(value)}%`;
  const structureForm = byId('network-structure-controls');
  const outputForm = byId('network-output-controls');
  const compareForm = byId('network-compare-controls');
  const valuesForm = byId('network-values-controls');
  const positionSelect = byId('network-position');
  const buildMode = byId('network-build-mode');
  const activationStyle = byId('network-activation-style');
  const variableStyle = byId('network-variable-style');
  const moduleRows = byId('network-module-rows');
  const moduleChildren = byId('network-module-children');
  const codeView = byId('network-code');
  const previous = byId('network-previous');
  const next = byId('network-next');
  const copyButton = byId('network-copy-code');
  const diagram = byId('network-diagram');
  const loopSource = byId('network-loop-source');
  const modelNames = { custom: 'CustomNetwork', modulelist: 'ListNetwork → ModuleList', sequential: 'nn.Sequential' };
  const activationDefinition = () => buildMode.value === 'custom' ? activationStyle.value : 'module';

  const taskMethods = { binary: 'Sigmoid', multiclass: 'Softmax', regression: '线性输出' };
  const editedInputs = new Map();
  const baseFeatures = [1, -0.5, 0.25, 1.5, -1, 0.75, 0, -0.25];
  let positions = [];
  let diagramLayers = [];
  let modelView;
  let selectedStep = 0;
  const drawNetwork = Lab.drawNetwork(diagram, () => ({ layers: diagramLayers, active: modelView?.steps[selectedStep] }));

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

  const defaultWidths = [4, 4, 4, 3];
  const defaultActivations = ['Tanh', 'ReLU', 'ReLU', 'GELU'];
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

  const featureFields = baseFeatures.map((_, index) => {
    const label = document.createElement('label');
    const input = document.createElement('input');
    label.textContent = `特征 ${index + 1}`;
    input.type = 'number';
    input.className = 'matrix-cell';
    input.min = '-10';
    input.max = '10';
    input.step = 'any';
    input.inputMode = 'decimal';
    input.required = true;
    input.addEventListener('input', () => {
      input.setAttribute('aria-invalid', String(!input.validity.valid));
      if (!input.validity.valid) return;
      const position = positions[Number(positionSelect.value)];
      const vector = vectorFor(position);
      vector[index] = input.valueAsNumber;
      editedInputs.set(position.key, vector);
      refreshExample();
    });
    input.addEventListener('blur', () => {
      if (!input.validity.valid) input.value = vectorFor(positions[Number(positionSelect.value)])[index];
      input.removeAttribute('aria-invalid');
    });
    label.append(input);
    byId('network-input-values').append(label);
    return { input, label };
  });

  function vectorFor({ key, sample, location }) {
    const edited = editedInputs.get(key);
    return edited ? [...edited] : baseFeatures.map((value) => Math.round((value + (sample % 5) * 0.1 + (location % 4) * 0.05) * 100) / 100);
  }

  function setPositions(shape) {
    const current = positions[Number(positionSelect.value)]?.key;
    const sampleCount = shape.length === 1 ? 1 : shape[0];
    const locationCount = shape.length === 3 ? shape[1] : 1;
    positions = Array.from({ length: sampleCount * locationCount }, (_, index) => {
      const sample = Math.floor(index / locationCount);
      const location = index % locationCount;
      const label = shape.length === 1 ? '唯一输入向量' : shape.length === 2 ? `样本 ${sample + 1}` : `样本 ${sample + 1} · 位置 ${location + 1}`;
      return { key: `${sample},${location}`, sample, location, label };
    });
    positionSelect.replaceChildren(...positions.map((position, index) => new Option(position.label, String(index))));
    positionSelect.value = String(Math.max(0, positions.findIndex((position) => position.key === current)));
    byId('network-position-field').hidden = shape.length === 1;
    syncInputFields();
  }

  function syncInputFields() {
    const vector = vectorFor(positions[Number(positionSelect.value)]);
    featureFields.forEach(({ input, label }, index) => {
      label.hidden = index >= structureForm.elements.features.valueAsNumber;
      input.value = vector[index];
      input.removeAttribute('aria-invalid');
    });
    write('network-values-note', `每项可输入 −10 到 10。整张张量共 ${positions.length} 个特征向量，可逐个选择查看。`);
  }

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

  function moduleRow(step, leading, asModule) {
    const row = document.createElement('tr');
    const header = document.createElement('th');
    const module = document.createElement('code');
    header.scope = 'row';
    header.textContent = step.stage;
    row.append(header);
    module.className = `network-module network-module-${step.type}`;
    module.textContent = asModule(step) ? step.code : step.activation.fn;
    row.insertCell().append(module);
    for (const value of [shapeTuple([...leading, step.input]), shapeTuple([...leading, step.output]), step.parameters]) {
      row.insertCell().textContent = value;
    }
    return row;
  }

  function renderStructure() {
    const fields = structureForm.elements;
    const batch = fields.batch.valueAsNumber;
    const rank = Number(fields.rank.value);
    const features = fields.features.valueAsNumber;
    const depth = fields.depth.valueAsNumber;
    const featuresOut = fields.featuresOut.valueAsNumber;
    const leading = rank === 1 ? [] : rank === 2 ? [batch] : [batch, fields.positions.valueAsNumber];
    const shape = [...leading, features];
    byId('network-batch-field').hidden = rank === 1;
    byId('network-length-field').hidden = rank !== 3;
    const steps = [];
    let width = features;
    diagramLayers = [{ title: '输入', width: features, ink: 'blue' }];

    function addLinear(stage, layer, name, output) {
      steps.push({
        stage, layer, name, type: 'linear', code: `nn.Linear(${width}, ${output})`, input: width,
        output, parameters: linearLayout(width, output).parameters, ...linearParameters(layer, width, output),
      });
      width = output;
    }

    function addActivation(stage, layer, name, activation) {
      if (!activation.code) return;
      steps.push({
        stage, layer, name, type: 'activation', code: activation.code, activation,
        input: width, output: width, parameters: activation.parameters ?? 0,
      });
    }

    stages.forEach(({ group, name, input, select }, index) => {
      group.hidden = index >= depth;
      if (group.hidden) return;
      const activation = hiddenActivations[Number(select.value)];
      const layer = index + 1;
      addLinear(name, layer, `linear${layer}`, input.valueAsNumber);
      addActivation(name, layer, `activation${layer}`, activation);
      diagramLayers.push({ title: name, width, ink: 'accent' });
    });
    const outputFanIn = width;
    addLinear('输出层', depth + 1, 'out', featuresOut);
    addActivation('输出层', depth + 1, 'output_activation', outputActivations[fields.outputActivation.value]);
    diagramLayers.push({ title: '输出', width: featuresOut, ink: 'violet' });
    diagram.style.setProperty('--topology-width', `${Math.max(288, diagramLayers.length * 80)}px`);

    write('network-hidden-count', depth);
    write('network-module-count', steps.length);
    write('network-last-axis', rank - 1);
    write('network-output-config', `${shapeTuple(shape)} → ${shapeTuple([...leading, featuresOut])} · dim=-1 对应 dim=${rank - 1}`);
    const examples = [[], [10], [10, 5]].map((prefix) => {
      const item = document.createElement('li');
      item.textContent = `${shapeTuple([...prefix, features])} → ${shapeTuple([...prefix, featuresOut])}`;
      return item;
    });
    byId('network-shape-examples').replaceChildren(...examples);
    modelView = { shape, leading, steps, outputFanIn };
    selectedStep = 0;
    setPositions(shape);
    Lab.containerLesson.update(steps, leading, (index) => {
      if (buildMode.value !== 'sequential') {
        buildMode.value = 'sequential';
        syncParameters();
        refreshExample();
      }
      showStep(index, true);
      byId('network-step-panel').focus({ preventScroll: true });
    });
    syncParameters();
    refreshExample();
    renderComparison();
    codeView.parentElement.scrollTop = 0;
  }

  function syncParameters() {
    const registry = registeredParameters(modelView.steps, activationDefinition(), buildMode.value);
    const counts = parameterCounts(registry);
    modelView.parameters = counts.total;
    write('network-parameter-count', counts.total);
    write('network-weight-count', counts.weight);
    write('network-bias-count', counts.bias);
    const terms = modelView.steps.filter((step) => step.parameters > 0).map((step) => step.parameters);
    write('network-parameter-formula', `Linear 参数量 = (输入特征数 + 1) × 输出特征数。当前总量 = ${terms.join(' + ')} = ${counts.total}。`);
    Lab.parameterViewer.update(registry, counts);
  }

  function moduleChild(step, index) {
    const item = document.createElement('li');
    const button = document.createElement('button');
    const name = document.createElement('code');
    const caption = document.createElement('span');
    button.type = 'button';
    button.dataset.step = index;
    button.className = `button network-child network-child-${step.type}`;
    name.textContent = buildMode.value === 'custom' ? `self.${step.name}` : moduleRegistration(step, index, buildMode.value).access;
    caption.textContent = `${step.stage} · ${step.code.split('(')[0]}`;
    button.append(name, caption);
    button.addEventListener('click', () => showStep(index, true));
    item.append(button);
    return item;
  }

  function renderCode({ prefix, body, suffix, buildMode }) {
    const lines = [...prefix, ...body.map((line) => `        ${line}`), ...suffix];
    const fragment = document.createDocumentFragment();
    lines.forEach((line, index) => {
      if (index > 0) fragment.append('\n');
      const step = index - prefix.length;
      const marker = buildMode === 'custom' && step >= 0 && step < body.length ? step
        : buildMode === 'modulelist' && step === 1 ? 'loop'
          : buildMode === 'sequential' && line === '        y = model(x)' ? 'call' : null;
      if (marker !== null) {
        const highlight = document.createElement('span');
        highlight.dataset.forwardStep = marker;
        highlight.textContent = line;
        fragment.append(highlight);
      } else fragment.append(line);
    });
    codeView.replaceChildren(fragment);
    return lines.join('\n');
  }

  function refreshExample(revealCode = false) {
    const vectors = positions.map((position) => vectorFor(position).slice(0, modelView.shape.at(-1)));
    modelView.trace = evaluate(modelView.steps, vectors);
    const example = pythonExample({ ...modelView, vectors, activationStyle: activationDefinition(), variableStyle: variableStyle.value, buildMode: buildMode.value });
    modelView.forwardLines = example.forwardLines;
    modelView.asModule = example.asModule;
    modelView.source = renderCode(example);
    moduleRows.replaceChildren(...modelView.steps.map((step) => moduleRow(step, modelView.leading, example.asModule)));
    moduleChildren.replaceChildren(...modelView.steps.flatMap((step, index) => example.asModule(step) ? [moduleChild(step, index)] : []));
    activationStyle.disabled = variableStyle.disabled = buildMode.value !== 'custom';
    loopSource.hidden = buildMode.value !== 'sequential';
    write('network-tree-model', modelNames[buildMode.value]);
    write('network-registration-note', activationDefinition() === 'module'
      ? '父模型和各子模块都继承 nn.Module。点击子模块可查看对应的前向步骤。'
      : 'Linear 注册为子模块，激活在 forward() 中调用函数。函数式 PReLU 的斜率仍注册为模型参数。');
    write('network-copy-status', '');
    showStep(selectedStep, revealCode);
  }

  const vectorText = (values) => `[${values.map(format).join(', ')}]`;

  function renderStepValues(step, trace) {
    const index = Number(positionSelect.value);
    const input = trace.input[index];
    const output = trace.output[index];
    const entries = [['输入 X', vectorText(input)]];
    if (trace.products) {
      entries.push(['权重 W（每行对应一个输出）', `[${step.weight.map(vectorText).join(',\n ')}]`]);
      entries.push(['矩阵乘积 XWᵀ', vectorText(trace.products[index])], ['偏置 b', vectorText(step.bias)]);
    }
    entries.push(['输出 Y', vectorText(output)]);
    const items = entries.map(([label, value]) => {
      const group = document.createElement('div');
      const title = document.createElement('p');
      const data = document.createElement('pre');
      title.className = 'hint';
      title.textContent = label;
      data.className = 'network-vector mono';
      data.textContent = value;
      group.append(title, data);
      return group;
    });
    write('network-step-vector-label', positions[index].label);
    byId('network-step-numbers').replaceChildren(...items);
  }

  function showStep(index, revealCode = false) {
    selectedStep = index;
    const { steps, leading, parameters, trace, asModule, forwardLines } = modelView;
    const step = steps[index];
    const sequential = buildMode.value === 'sequential';
    const returning = index === steps.length;
    const stepCount = steps.length + Number(sequential);
    const outputShape = shapeTuple([...leading, step?.output ?? steps.at(-1).output]);
    const isLinear = step?.type === 'linear';
    const component = returning ? '返回最终输出' : `${step.stage} · ${asModule(step) ? step.code : step.activation.fn}`;
    previous.disabled = index === 0;
    next.disabled = index === stepCount - 1;
    write('network-step-position', `第 ${index + 1} 步 / 共 ${stepCount} 步`);
    write('network-step-component', component);
    write('network-step-line', returning ? 'return input' : forwardLines[index]);
    write('network-step-input', returning ? outputShape : shapeTuple([...leading, step.input]));
    write('network-step-output', outputShape);
    write('network-step-weight', isLinear ? shapeTuple([step.output, step.input]) : step?.parameters ? shapeTuple([step.parameters]) : '无');
    write('network-step-bias', isLinear ? shapeTuple([step.output]) : '无');
    write('network-step-parameters', step?.parameters ?? 0);
    write('network-step-total', parameters);
    write('network-step-math', returning ? '循环结束，将最后一个子模块的输出直接返回，数值和形状均保持原样。' : isLinear
      ? `Y = XWᵀ + b。每个特征向量使用同一组参数，最后一维映射为 ${step.output} 个特征。参数为 ${step.output} × ${step.input} + ${step.output} = ${step.parameters}。`
      : step.activation === outputActivations.softmax
        ? `沿最后一维（dim=${leading.length}）对每个向量单独归一化，形状保持 ${shapeTuple([...leading, step.output])}。`
        : `Y = f(X)。${step.activation.label} 逐元素计算，形状保持 ${shapeTuple([...leading, step.output])}。${step.parameters ? '所有特征共用一个可学习斜率。' : ''}`);
    const finalOutput = trace.at(-1).output;
    renderStepValues(step, returning ? { input: finalOutput, output: finalOutput } : trace[index]);

    write('network-diagram-current', `当前步骤 ${index + 1} · ${component}`);
    diagram.setAttribute('aria-label', `全连接网络。${diagramLayers.map(({ title, width }) => `${title} ${width} 个节点`).join('，')}。当前步骤 ${component}。`);
    drawNetwork();
    for (const [item, row] of [...moduleRows.children].entries()) {
      row.classList.toggle('is-selected', item === index);
      if (item === index) row.setAttribute('aria-current', 'step');
      else row.removeAttribute('aria-current');
    }
    for (const button of moduleChildren.querySelectorAll('button')) button.setAttribute('aria-pressed', String(Number(button.dataset.step) === index));
    Lab.containerLesson.highlight(sequential ? index : -1);
    byId('network-loop-iterate').classList.toggle('is-running', sequential && !returning);
    loopSource.querySelector('[aria-current]')?.removeAttribute('aria-current');
    if (sequential) {
      byId(returning ? 'network-loop-return' : 'network-loop-call').setAttribute('aria-current', 'step');
      write('network-loop-module', returning ? '已遍历所有已注册的子模块。' : `本次迭代取出 self._modules["${index}"]（${step.code}）。`);
    }
    codeView.querySelector('[aria-current]')?.removeAttribute('aria-current');
    const marker = sequential ? 'call' : buildMode.value === 'modulelist' ? 'loop' : index;
    const line = codeView.querySelector(`[data-forward-step="${marker}"]`);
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

  function renderComparison() {
    const z0 = compareForm.elements.z0.valueAsNumber;
    const z1 = compareForm.elements.z1.valueAsNumber;
    const difference = z1 - z0;
    const sigmoid = activations.sigmoid.apply;
    const p = sigmoid(difference);
    const normalized = softmax([z0, z1]).probabilities;
    const independent = [sigmoid(z0), sigmoid(z1)];
    const winner = difference === 0 ? '并列' : `类别 ${difference > 0 ? 1 : 0}`;
    const hits = [z0, z1].flatMap((score, index) => score >= 0 ? [index] : []);
    const independentDecision = hits.length ? `类别 ${hits.join('、')}${hits.length === 2 ? ' 同时选中' : ''}` : '均未选中';
    const singleParams = modelView.outputFanIn + 1;
    const display = (value) => value > 0 && value < 0.000001 ? value.toExponential(3).replace('-', '−') : format(value);
    const rows = [
      ['单输出 Sigmoid', [sigmoid(-difference), p], winner, singleParams],
      ['双输出 Softmax', normalized, winner, 2 * singleParams],
      ['两个独立 Sigmoid', independent, independentDecision, 2 * singleParams],
    ];
    byId('network-compare-rows').replaceChildren(...rows.map(([name, probabilities, decision, count]) => {
      const row = document.createElement('tr');
      const header = document.createElement('th');
      header.scope = 'row';
      header.textContent = name;
      row.append(header);
      for (const value of [...probabilities.map(display), format(probabilities[0] + probabilities[1]), decision, count]) {
        row.insertCell().textContent = value;
      }
      return row;
    }));
    write('network-compare-equivalence', `Softmax(z₀, z₁)₁ = 1 / (1 + exp(z₀ − z₁)) = σ(z₁ − z₀) = σ(${format(difference)}) ≈ ${display(p)}`);
    write('network-compare-note', `当前输出层输入宽度为 ${modelView.outputFanIn}，每个输出对应 ${modelView.outputFanIn} 个权重和 1 个偏置。`);
  }

  function applyCoursePreset(head) {
    const fields = structureForm.elements;
    fields.features.value = 3;
    fields.depth.value = 2;
    stages.slice(0, 2).forEach(({ input, select }, index) => {
      input.value = 4;
      select.value = String(hiddenActivations.findIndex((activation) => activation.label === defaultActivations[index]));
    });
    fields.featuresOut.value = head === 'softmax' ? 2 : 1;
    fields.outputActivation.value = head;
    structureForm.dispatchEvent(new Event('input'));
  }

  previous.addEventListener('click', () => showStep(selectedStep - 1, true));
  next.addEventListener('click', () => showStep(selectedStep + 1, true));
  byId('network-restart').addEventListener('click', () => showStep(0, true));
  copyButton.addEventListener('click', copyCode);
  byId('network-preset-softmax').addEventListener('click', () => applyCoursePreset('softmax'));
  byId('network-preset-sigmoid').addEventListener('click', () => applyCoursePreset('sigmoid'));
  byId('sequential-start').addEventListener('click', () => {
    buildMode.value = 'sequential';
    editedInputs.clear();
    structureForm.elements.rank.value = '2';
    structureForm.elements.batch.value = structureForm.elements.batch.defaultValue;
    positionSelect.value = '0';
    applyCoursePreset('softmax');
    byId('network-step-panel').focus();
  });
  structureForm.addEventListener('reset', () => {
    editedInputs.clear();
    positionSelect.value = '0';
    activationStyle.value = 'module';
    variableStyle.value = 'reuse';
    buildMode.value = 'custom';
    Lab.containerLesson.reset();
  });
  positionSelect.addEventListener('input', () => {
    syncInputFields();
    showStep(selectedStep);
  });
  valuesForm.addEventListener('submit', (event) => event.preventDefault());
  valuesForm.querySelector('[data-reset]').addEventListener('click', () => {
    editedInputs.clear();
    positionSelect.value = '0';
    syncInputFields();
    refreshExample(true);
  });
  activationStyle.addEventListener('input', () => {
    syncParameters();
    refreshExample(true);
  });
  buildMode.addEventListener('change', () => {
    selectedStep = Math.min(selectedStep, modelView.steps.length - 1);
    syncParameters();
    refreshExample();
    codeView.parentElement.scrollTop = 0;
  });
  variableStyle.addEventListener('input', () => refreshExample(true));
  bindControls(structureForm, renderStructure);
  bindControls(outputForm, renderOutput);
  bindControls(compareForm, renderComparison);
})();
