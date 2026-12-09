(() => {
  'use strict';

  const { activations, softmax, format, bindControls, shapeTuple, renderTensorShape } = Lab;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const sum = (values) => values.reduce((total, value) => total + value, 0);
  const number = (value) => value !== 0 && Math.abs(value) < 0.00001
    ? value.toExponential(3).replaceAll('-', '−')
    : format(value);
  const pythonList = (values) => JSON.stringify(values).replaceAll(',', ', ');

  function editableNumbers(form, defaults, label) {
    const values = [...defaults];
    const fields = defaults.map((value, index) => {
      const field = document.createElement('input');
      field.type = 'number';
      field.inputMode = 'decimal';
      field.className = 'matrix-cell';
      field.min = '-1000';
      field.max = '1000';
      field.step = 'any';
      field.required = true;
      field.defaultValue = value;
      field.setAttribute('aria-label', label(index));

      // 编辑时可能出现空值或越界值，计算沿用最近一次有效输入。
      field.addEventListener('input', () => {
        if (field.validity.valid) values[index] = field.valueAsNumber;
        field.setAttribute('aria-invalid', String(!field.validity.valid));
      });
      field.addEventListener('blur', () => {
        if (!field.validity.valid) field.value = values[index];
        field.removeAttribute('aria-invalid');
      });
      return field;
    });
    form.addEventListener('reset', () => {
      defaults.forEach((value, index) => {
        values[index] = value;
        fields[index].removeAttribute('aria-invalid');
      });
    });
    return { values, fields };
  }

  function tableRow(title, values) {
    const row = document.createElement('tr');
    const header = document.createElement('th');
    header.scope = 'row';
    header.textContent = title;
    row.append(header);
    values.forEach((value) => {
      const cell = row.insertCell();
      cell.textContent = value;
    });
    return row;
  }

  function initActivationApi() {
    const form = byId('activation-api-controls');
    const input = byId('activation-api-input');
    const table = byId('activation-api-results');
    const methods = [['sigmoid', 'Sigmoid'], ['tanh', 'Tanh'], ['relu', 'ReLU']];
    const { values, fields } = editableNumbers(form, [0.7, -1.2, 0, 2.3], (index) => `输入 x[${index}]`);

    fields.forEach((field, index) => {
      const label = document.createElement('label');
      label.textContent = `x[${index}]`;
      label.append(field);
      input.append(label);
    });

    bindControls(form, () => {
      const rows = [tableRow('输入 x', values.map(number))];
      for (const [method, name] of methods) {
        rows.push(tableRow(name, values.map((value) => number(activations[method].apply(value)))));
      }
      rows.forEach((row) => {
        [...row.cells].slice(1).forEach((cell, index) => { cell.dataset.group = index; });
      });
      table.replaceChildren(...rows);

      const comparisons = methods.map(([method, name]) => `${method} = (torch.${method}(x), x.${method}(), nn.${name}()(x))`).join('\n');
      write('activation-api-code', `import torch
from torch import nn

x = torch.tensor(${pythonList(values)}, dtype=torch.float64)
# 每行依次使用 torch 函数、Tensor 方法和 nn 模块
${comparisons}

for function, method, module in (sigmoid, tanh, relu):
    torch.testing.assert_close(function, method)
    torch.testing.assert_close(function, module)
    assert function.shape == method.shape == module.shape == x.shape
    print(function.shape, function)`);
    });
  }

  function initMatrixSoftmax() {
    const form = byId('softmax-dim-controls');
    const input = byId('softmax-dim-input');
    const output = byId('softmax-dim-output');
    const groups = byId('softmax-dim-groups');
    const steps = byId('softmax-dim-steps');
    const rowCount = 2;
    const columnCount = 3;
    const coordinates = (index) => [Math.floor(index / columnCount), index % columnCount];
    const position = (index) => {
      const [row, column] = coordinates(index);
      return `第 ${row + 1} 行第 ${column + 1} 列`;
    };
    const { values, fields } = editableNumbers(form, [1.3, -1.5, 0.6, 3.8, 0.7, -2.9], position);
    let selected = 0;
    let lastAxis;

    input.append(...fields);
    const outputs = fields.map(() => {
      const cell = document.createElement('span');
      cell.className = 'matrix-cell';
      output.append(cell);
      return cell;
    });
    const selectors = Array.from({ length: columnCount }, (_, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'button';
      button.dataset.group = index;
      button.addEventListener('click', () => {
        selected = index;
        render();
      });
      groups.append(button);
      return button;
    });
    form.addEventListener('reset', () => { selected = 0; });

    function render() {
      const dim = Number(form.elements.dim.value);
      const axis = dim === -1 ? 1 : dim;
      const byColumn = axis === 0;
      const count = byColumn ? columnCount : rowCount;
      if (axis !== lastAxis) selected = 0;
      lastAxis = axis;

      const groupName = (index) => `第 ${index + 1} ${byColumn ? '列' : '行'}`;
      write('softmax-dim-axis', dim === -1 ? 'dim=-1 对应 dim=1。每行独立归一化。' : `dim=${dim}。每${byColumn ? '列' : '行'}独立归一化。`);

      for (const [group, button] of selectors.entries()) {
        button.hidden = group >= count;
        if (button.hidden) continue;

        // 固定另一维，仅沿所选的轴取出参与同一次归一化的元素。
        const indices = fields.flatMap((_, index) => coordinates(index)[1 - axis] === group ? [index] : []);
        const xs = indices.map((index) => values[index]);
        const { max, shifted, exp, denominator, probabilities } = softmax(xs);
        const active = group === selected;
        button.setAttribute('aria-pressed', String(active));
        button.textContent = `${groupName(group)} · Σ = ${format(sum(probabilities))}`;

        indices.forEach((index, item) => {
          for (const cell of [fields[index], outputs[index]]) {
            cell.dataset.group = group;
            cell.toggleAttribute('data-active-group', active);
          }
          outputs[index].textContent = number(probabilities[item]);
          outputs[index].title = `${position(index)}的概率`;
        });

        if (active) {
          write('softmax-dim-selection', `${groupName(group)} · x = [${xs.map(number).join(', ')}]`);
          write('softmax-dim-denominator', `m = ${number(max)}；公共分母 Σ exp(xᵢ − m) ≈ ${number(denominator)}`);
          steps.replaceChildren(...indices.map((index, item) => {
            const row = tableRow(byColumn ? `第 ${coordinates(index)[0] + 1} 行` : `第 ${coordinates(index)[1] + 1} 列`,
              [xs[item], shifted[item], exp[item], probabilities[item]].map(number));
            row.dataset.group = group;
            return row;
          }));
        }
      }

      const first = pythonList(values.slice(0, columnCount));
      const second = pythonList(values.slice(columnCount));
      write('softmax-dim-code', `import torch
from torch import nn

x = torch.tensor([${first},
                  ${second}], dtype=torch.float64)
y = torch.softmax(x, dim=${dim})
torch.testing.assert_close(y, x.softmax(dim=${dim}))
torch.testing.assert_close(y, nn.Softmax(dim=${dim})(x))

totals = y.sum(dim=${dim})
torch.testing.assert_close(totals, torch.ones_like(totals))
print(y, totals)`);
    }

    bindControls(form, render);
  }

  function initTensorSoftmax() {
    const form = byId('softmax-tensor-controls');
    const axisFields = [...form.querySelectorAll('[data-tensor-axis]')];
    const indices = byId('softmax-tensor-indices');
    const chain = ['input', 'logits', 'probabilities'].map((name) => byId(`softmax-chain-${name}`));

    bindControls(form, () => {
      const rank = Number(form.elements.rank.value);
      axisFields.forEach((field, index) => { field.hidden = index >= rank; });
      const shape = axisFields.slice(0, rank).map((field) => field.querySelector('input').valueAsNumber);
      const last = rank - 1;
      const classes = shape[last];
      const prefix = shape.slice(0, last);
      const groups = prefix.reduce((product, size) => product * size, 1);
      const linearOut = form.elements.linearOut.valueAsNumber;
      const linearShape = [...prefix, linearOut];
      const tuple = shapeTuple(shape);

      write('softmax-tensor-input-shape', tuple);
      write('softmax-tensor-output-shape', tuple);
      write('softmax-tensor-axis', last);
      write('softmax-tensor-groups', groups);
      write('softmax-tensor-classes', classes);
      write('softmax-tensor-group-note', prefix.length
        ? `前导维度的大小相乘，得到 ${prefix.join(' × ')} = ${groups} 组。每组沿最后一维取 ${classes} 个得分。`
        : `一维张量只有一组得分，一共 ${classes} 个类别。`);

      indices.replaceChildren(...shape.map((size, axis) => {
        const row = tableRow(axis, [format(axis - rank), size]);
        row.classList.toggle('is-selected', axis === last);
        return row;
      }));

      renderTensorShape(chain[0], shape, '输入特征形状');
      renderTensorShape(chain[1], linearShape, '类别得分形状');
      renderTensorShape(chain[2], linearShape, '类别概率形状');
      write('softmax-chain-note', `Linear 把最后一维从 ${classes} 个输入特征映射为 ${linearOut} 个类别得分。Softmax 对每组得分归一化，形状仍是 ${shapeTuple(linearShape)}。`);

      write('softmax-tensor-code', `import torch
from torch import nn

x = torch.arange(${groups * classes}, dtype=torch.float64).reshape(${tuple})
y = torch.softmax(x, dim=-1)  # 对应 dim=${last}
assert y.shape == x.shape
totals = y.sum(dim=-1)
torch.testing.assert_close(totals, torch.ones_like(totals))

linear = nn.Linear(${classes}, ${linearOut}, dtype=x.dtype)
logits = linear(x)
probabilities = torch.softmax(logits, dim=-1)
assert logits.shape == probabilities.shape == ${shapeTuple(linearShape)}
totals = probabilities.sum(dim=-1)
torch.testing.assert_close(totals, torch.ones_like(totals))
print(x.shape, y.shape)
print(logits.shape, probabilities.shape)`);
    });
  }

  initActivationApi();
  initMatrixSoftmax();
  initTensorSoftmax();
})();
