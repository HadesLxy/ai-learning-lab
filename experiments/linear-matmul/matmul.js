(() => {
  'use strict';

  const { format, factor, addBias, dot } = Lab;
  const form = document.querySelector('#matrix-controls');
  const previous = document.querySelector('#previous-step');
  const next = document.querySelector('#next-step');
  const position = document.querySelector('#step-position');
  const detail = document.querySelector('#step-detail');
  const calculation = document.querySelector('#step-formula');
  const productDisplays = [document.querySelector('#product-first'), document.querySelector('#product-second')];
  const sumDisplay = document.querySelector('#product-sum');
  const codeDisplay = document.querySelector('#forward-code');
  const modeButtons = [...form.querySelectorAll('[data-mode]')];
  const network = document.querySelector('#forward-network');
  const networkPosition = document.querySelector('#network-position');
  const networkInputs = [...network.querySelector('#network-inputs').children];
  const networkOutputs = [...network.querySelector('#network-outputs').children];
  const canvas = network.querySelector('canvas');
  const context = canvas.getContext('2d');

  const inputDefaults = [[2, 3], [1, -1], [0, 2], [-2, 1]];
  const weightDefaults = [[1, 2], [3, 4], [5, 6]];
  const biasDefaults = [[0.1, 0.2, 0.3]];
  const leadingShapes = { single: [], batch: [2], tensor: [2, 2] };
  const rows = inputDefaults.length;
  const features = inputDefaults[0].length;
  const outputs = weightDefaults.length;
  let mode = 'single';
  let step = 0;

  function createGrid(id, height, width, createCell) {
    const grid = document.getElementById(id);
    grid.style.setProperty('--cols', width);
    return Array.from({ length: height }, (_, row) => Array.from({ length: width }, (_, column) => {
      const cell = createCell(row, column);
      cell.classList.add('matrix-cell');
      grid.append(cell);
      return cell;
    }));
  }

  function editableGrid(id, label, defaults) {
    const values = defaults.map((row) => [...row]);
    const cells = createGrid(id, defaults.length, defaults[0].length, (row, column) => {
      const field = document.createElement('input');
      field.type = 'number';
      field.inputMode = 'decimal';
      field.min = '-10';
      field.max = '10';
      field.step = '0.1';
      field.required = true;
      field.defaultValue = defaults[row][column];
      field.setAttribute('aria-label', `${label} 第 ${row + 1} 行第 ${column + 1} 列`);

      // 中间编辑状态留在输入框里，只有合法值会用于计算。
      field.addEventListener('input', () => {
        field.setAttribute('aria-invalid', String(!field.validity.valid));
        if (field.validity.valid) {
          values[row][column] = field.valueAsNumber;
          render();
        }
      });
      field.addEventListener('blur', () => {
        if (!field.validity.valid) field.value = values[row][column];
        field.removeAttribute('aria-invalid');
      });
      return field;
    });
    return { values, cells };
  }

  const input = editableGrid('matrix-x', '输入 X', inputDefaults);
  const weights = editableGrid('matrix-w', 'PyTorch 权重 W', weightDefaults);
  const biases = editableGrid('matrix-b', '偏置 b', biasDefaults);
  const resultCells = createGrid('matrix-y', rows, outputs, (row, column) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.addEventListener('click', () => selectOutput(row, column));
    return button;
  });
  const theoreticalCells = createGrid('matrix-a', features, outputs, () => document.createElement('span'));

  const vectorGrids = [input.cells, resultCells].map((cells) => ({
    cells,
    labels: cells.map(([first]) => {
      const label = document.createElement('span');
      label.className = 'matrix-row-label';
      first.before(label);
      return label;
    }),
    container: cells[0][0].parentElement,
  }));

  function vectorCount() {
    return leadingShapes[mode].reduce((count, dimension) => count * dimension, 1);
  }

  function vectorLabel(row) {
    if (mode === 'single') return '单条数据';
    if (mode === 'batch') return `样本 ${row + 1}`;
    const width = leadingShapes.tensor[1];
    return `位置 [${Math.floor(row / width) + 1}, ${row % width + 1}]`;
  }

  function symbol(letter, index) {
    return `${letter}${'₁₂₃'[index]}`;
  }

  function selectOutput(row, column) {
    step = row * outputs + column;
    render();
  }

  function renderMode() {
    const count = vectorCount();
    for (const button of modeButtons) button.setAttribute('aria-pressed', String(button.dataset.mode === mode));

    for (const { cells, labels, container } of vectorGrids) {
      container.classList.toggle('has-row-labels', count > 1);
      cells.forEach((vector, index) => {
        labels[index].hidden = count === 1 || index >= count;
        labels[index].textContent = vectorLabel(index);
        for (const cell of vector) cell.hidden = index >= count;
      });
    }
    input.cells.forEach((vector, row) => vector.forEach((cell, feature) => {
      cell.setAttribute('aria-label', `${vectorLabel(row)}的输入 ${symbol('x', feature)}`);
    }));

    function showShape(name, last, matrixId) {
      const dimensions = [...leadingShapes[mode], last];
      const tuple = `(${dimensions.join(', ')}${dimensions.length === 1 ? ',' : ''})`;
      const shape = document.getElementById(`forward-${name}-shape`);
      shape.replaceChildren(...dimensions.map((dimension) => {
        const item = document.createElement('span');
        item.textContent = dimension;
        return item;
      }));
      shape.setAttribute('aria-hidden', 'true');
      document.getElementById(`forward-${name}-tuple`).textContent = tuple;
      document.getElementById(matrixId).textContent = tuple;
    }

    showShape('input', features, 'matrix-x-shape');
    showShape('output', outputs, 'matrix-y-shape');
    document.querySelector('#forward-sharing-note').textContent = count === 1
      ? '1 个输入向量，最后一维由 2 变为 3。'
      : `前导维度保持不变，${count} 个输入向量共用同一套 W 和 b。`;
  }

  function highlight(cell, mark) {
    if (mark) cell.dataset.mark = mark;
    else delete cell.dataset.mark;
  }

  function drawConnections() {
    if (!context) return;
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const density = window.devicePixelRatio || 1;
    const width = Math.round(bounds.width * density);
    const height = Math.round(bounds.height * density);
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    context.setTransform(density, 0, 0, density, 0, 0);
    context.clearRect(0, 0, bounds.width, bounds.height);
    const styles = getComputedStyle(network);
    const accent = styles.getPropertyValue('--accent').trim();
    const muted = styles.getPropertyValue('--muted').trim();
    const background = styles.getPropertyValue('--canvas').trim();
    const selected = step % outputs;

    function anchor(node, side) {
      const box = node.getBoundingClientRect();
      return { x: box[side] - bounds.left, y: box.top + box.height / 2 - bounds.top };
    }

    // 先画未选中的连线，再画高亮与权重值，交叉处仍可辨认。
    function drawColumn(column, active) {
      const end = anchor(networkOutputs[column], 'left');
      const starts = networkInputs.map((node) => anchor(node, 'right'));
      context.globalAlpha = active ? 1 : 0.4;
      context.strokeStyle = active ? accent : muted;
      context.lineWidth = active ? 2 : 1;
      for (const start of starts) {
        context.beginPath();
        context.moveTo(start.x, start.y);
        context.lineTo(end.x, end.y);
        context.stroke();
      }
      if (!active) return;

      context.font = '600 13px ui-monospace, Consolas, monospace';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      starts.forEach((start, feature) => {
        const fraction = 0.42;
        const x = start.x + (end.x - start.x) * fraction;
        const y = start.y + (end.y - start.y) * fraction + (feature === 0 ? -11 : 11);
        const label = `× ${format(weights.values[column][feature])}`;
        const boxWidth = context.measureText(label).width + 6;
        context.fillStyle = background;
        context.fillRect(x - boxWidth / 2, y - 8, boxWidth, 16);
        context.fillStyle = accent;
        context.fillText(label, x, y);
      });
    }

    networkOutputs.forEach((_, column) => {
      if (column !== selected) drawColumn(column, false);
    });
    drawColumn(selected, true);
  }

  function renderCode(vectors, bias) {
    // 仅在生成示例时为向量恢复前导维度，计算仍逐个使用相同的权重。
    let x = vectors;
    if (mode === 'single') x = vectors[0];
    if (mode === 'tensor') {
      const [groups, width] = leadingShapes.tensor;
      x = Array.from({ length: groups }, (_, index) => vectors.slice(index * width, (index + 1) * width));
    }
    const literal = (value) => JSON.stringify(value).replaceAll(',', ', ');
    codeDisplay.textContent = `import torch
from torch import nn

linear = nn.Linear(2, 3, dtype=torch.float64)
with torch.no_grad():
    linear.weight.copy_(torch.tensor(
        ${literal(weights.values)}, dtype=linear.weight.dtype,
    ))
    linear.bias.copy_(torch.tensor(${literal(bias)}, dtype=linear.bias.dtype))

x = torch.tensor(${literal(x)}, dtype=linear.weight.dtype)
y = linear(x)
y_forward = linear.forward(x)
y_manual = x @ linear.weight.T + linear.bias

torch.testing.assert_close(y, y_forward)
torch.testing.assert_close(y, y_manual)
print(y.shape, y)`;
  }

  function render() {
    const row = Math.floor(step / outputs);
    const column = step % outputs;
    const count = vectorCount();
    const activeInputs = input.values.slice(0, count);
    const bias = biases.values[0];
    // XWᵀ 的每个元素都等于一个输入向量与 W 对应行的点积。
    const sums = activeInputs.map((vector) => weights.values.map((weightRow) => dot(vector, weightRow)));
    const result = sums.map((vector) => vector.map((sum, index) => sum + bias[index]));

    input.cells.forEach((cells, index) => cells.forEach((cell) => highlight(cell, index === row ? 'input' : '')));
    weights.cells.forEach((cells, index) => cells.forEach((cell) => highlight(cell, index === column ? 'weight' : '')));
    biases.cells[0].forEach((cell, index) => highlight(cell, index === column ? 'weight' : ''));
    theoreticalCells.forEach((cells, feature) => cells.forEach((cell, index) => {
      cell.textContent = format(weights.values[index][feature]);
      highlight(cell, index === column ? 'weight' : '');
    }));
    resultCells.slice(0, count).forEach((cells, i) => cells.forEach((cell, j) => {
      const active = i === row && j === column;
      const value = format(result[i][j]);
      cell.textContent = value;
      cell.setAttribute('aria-label', `查看${vectorLabel(i)}的 ${symbol('y', j)}，值 ${value}`);
      cell.setAttribute('aria-pressed', String(active));
      highlight(cell, active ? 'result' : '');
    }));

    networkPosition.textContent = vectorLabel(row);
    networkInputs.forEach((node, index) => {
      node.textContent = `${symbol('x', index)} = ${format(activeInputs[row][index])}`;
    });
    networkOutputs.forEach((node, index) => {
      node.firstElementChild.textContent = `${symbol('y', index)} = ${format(result[row][index])}`;
      node.lastElementChild.textContent = `${symbol('b', index)} = ${format(bias[index])}`;
      node.setAttribute('aria-pressed', String(index === column));
      highlight(node, index === column ? 'result' : '');
    });
    drawConnections();

    const total = count * outputs;
    previous.disabled = step === 0;
    next.disabled = step === total - 1;
    position.textContent = `第 ${step + 1} 项 / 共 ${total} 项`;
    detail.textContent = `${vectorLabel(row)} · 取 W 的第 ${column + 1} 行和偏置 ${symbol('b', column)}。`;
    const vector = activeInputs[row];
    const terms = vector.map((value, index) => value * weights.values[column][index]);
    productDisplays.forEach((display, index) => {
      display.textContent = `${factor(vector[index])} × ${factor(weights.values[column][index])} = ${format(terms[index])}`;
    });
    const sum = format(sums[row][column]);
    sumDisplay.textContent = `${addBias(format(terms[0]), terms[1])} = ${sum}`;
    calculation.textContent = `${symbol('y', column)} = ${addBias(sum, bias[column])} = ${format(result[row][column])}`;
    renderCode(activeInputs, bias);
  }

  for (const button of modeButtons) button.addEventListener('click', () => {
    mode = button.dataset.mode;
    if (step >= vectorCount() * outputs) step %= outputs;
    renderMode();
    render();
  });
  networkOutputs.forEach((node, column) => {
    node.addEventListener('click', () => selectOutput(Math.floor(step / outputs), column));
  });
  new ResizeObserver(drawConnections).observe(network);
  document.addEventListener('lab-theme-change', drawConnections);
  previous.addEventListener('click', () => { step -= 1; render(); });
  next.addEventListener('click', () => { step += 1; render(); });
  form.addEventListener('submit', (event) => event.preventDefault());
  form.querySelector('[data-reset]').addEventListener('click', () => {
    form.reset();
    for (const grid of [input, weights, biases]) {
      grid.cells.forEach((cells, row) => cells.forEach((field, column) => {
        grid.values[row][column] = field.valueAsNumber;
        field.removeAttribute('aria-invalid');
      }));
    }
    mode = 'single';
    step = 0;
    renderMode();
    render();
  });

  renderMode();
  render();
})();
