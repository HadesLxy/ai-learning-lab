(() => {
  'use strict';

  const { format, factor, addBias, dot } = Lab;
  const form = document.querySelector('#matrix-controls');
  const previous = document.querySelector('#previous-step');
  const next = document.querySelector('#next-step');
  const position = document.querySelector('#step-position');
  const detail = document.querySelector('#step-detail');
  const calculation = document.querySelector('#step-formula');

  const inputDefaults = [[1, 2, -1], [0, 1, 3]];
  const weightDefaults = [[1, -1], [2, 0], [0.5, 2]];
  const biasDefaults = [[0.5, -0.5]];
  const rows = inputDefaults.length;
  const features = inputDefaults[0].length;
  const outputs = weightDefaults[0].length;
  const stepCount = rows * outputs;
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
  const weights = editableGrid('matrix-a', '理论权重 A', weightDefaults);
  const biases = editableGrid('matrix-b', '偏置 b', biasDefaults);
  const resultCells = createGrid('matrix-y', rows, outputs, (row, column) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.addEventListener('click', () => {
      step = row * outputs + column;
      render();
    });
    return button;
  });
  const storedCells = createGrid('matrix-w', outputs, features, () => document.createElement('span'));

  function highlight(cell, mark) {
    if (mark) cell.dataset.mark = mark;
    else delete cell.dataset.mark;
  }

  function render() {
    const row = Math.floor(step / outputs);
    const column = step % outputs;
    const bias = biases.values[0];
    // 理论权重的一列就是 PyTorch 存储的一行，点积与画面使用同一份转置结果。
    const transposed = storedCells.map((_, index) => weights.values.map((weightRow) => weightRow[index]));
    const result = input.values.map((vector) => transposed.map((weightRow, index) => dot(vector, weightRow) + bias[index]));

    input.cells.forEach((cells, index) => cells.forEach((cell) => highlight(cell, index === row ? 'input' : '')));
    weights.cells.forEach((cells) => cells.forEach((cell, index) => highlight(cell, index === column ? 'weight' : '')));
    biases.cells[0].forEach((cell, index) => highlight(cell, index === column ? 'weight' : ''));
    storedCells.forEach((cells, index) => cells.forEach((cell, feature) => {
      cell.textContent = format(transposed[index][feature]);
      highlight(cell, index === column ? 'weight' : '');
    }));
    resultCells.forEach((cells, i) => cells.forEach((cell, j) => {
      const active = i === row && j === column;
      const value = format(result[i][j]);
      cell.textContent = value;
      cell.setAttribute('aria-label', `查看输出 Y 第 ${i + 1} 行第 ${j + 1} 列，值 ${value}`);
      cell.setAttribute('aria-pressed', String(active));
      highlight(cell, active ? 'result' : '');
    }));

    previous.disabled = step === 0;
    next.disabled = step === stepCount - 1;
    position.textContent = `第 ${step + 1} 步 / 共 ${stepCount} 步`;
    detail.textContent = `取 X 的第 ${row + 1} 行、A 的第 ${column + 1} 列和偏置 b[${column + 1}]。`;
    const terms = input.values[row].map((value, index) => `${factor(value)} × ${factor(transposed[column][index])}`);
    calculation.textContent = `Y[${row + 1}, ${column + 1}] = ${addBias(terms.join(' + '), bias[column])} = ${format(result[row][column])}`;
  }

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
    step = 0;
    render();
  });

  render();
})();
