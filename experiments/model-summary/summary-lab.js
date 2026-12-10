(() => {
  'use strict';

  const { bindControls, shapeTuple, linearLayout } = Lab;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const form = byId('summary-controls');
  const fields = form.elements;
  const diagram = byId('summary-diagram');
  const integer = new Intl.NumberFormat('zh-CN');
  const mebibytes = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 6 });
  const types = {
    fp32: { label: 'FP32', bytes: 4, torch: 'float32' },
    fp64: { label: 'FP64', bytes: 8, torch: 'float64' },
    fp16: { label: 'FP16', bytes: 2, torch: 'float16' },
    bf16: { label: 'BF16', bytes: 2, torch: 'bfloat16' },
  };
  let layers = [];
  const draw = Lab.drawNetwork(diagram, () => ({ layers }));

  const hidden = [4, 4, 4, 4].map((value, index) => {
    const label = document.createElement('label');
    const field = document.createElement('input');
    label.textContent = `隐藏层 ${index + 1}`;
    field.type = 'number';
    field.name = `hidden-${index + 1}`;
    field.className = 'matrix-cell';
    field.min = '1';
    field.max = '4096';
    field.step = '1';
    field.defaultValue = value;
    field.required = true;
    label.append(field);
    byId('summary-hidden-widths').append(label);
    return { label, field };
  });

  const controls = [fields.inputs, fields.outputs, fields.batch, fields.depth, ...hidden.map(({ field }) => field)];
  const validValues = new Map(controls.map((field) => [field, Number(field.defaultValue)]));
  const valueFor = (field) => validValues.get(field);
  for (const field of controls) {
    field.addEventListener('blur', () => {
      if (!field.validity.valid) field.value = valueFor(field);
      field.removeAttribute('aria-invalid');
      byId('summary-input-error').hidden = controls.every((control) => control.validity.valid);
    });
  }

  function row(title, cells) {
    const item = document.createElement('tr');
    const label = document.createElement('th');
    label.scope = 'row';
    label.textContent = title;
    item.append(label);
    cells.forEach((value) => { item.insertCell().textContent = value; });
    return item;
  }

  function modelRows(widths, withBias) {
    const rows = [];
    const bias = withBias ? 'True' : 'False';
    for (let index = 1; index < widths.length; index++) {
      const [input, output] = widths.slice(index - 1, index + 1);
      const affine = linearLayout(input, output, withBias);
      rows.push({ label: 'Linear', input, output, ...affine, code: `nn.Linear(${input}, ${output}, bias=${bias})` });
      const last = index === widths.length - 1;
      const activation = last ? 'Softmax' : index === 1 ? 'Tanh' : 'ReLU';
      rows.push({ label: activation, input: output, output, weights: 0, biases: 0, parameters: 0, code: last ? 'nn.Softmax(dim=-1)' : `nn.${activation}()` });
    }
    return rows;
  }

  function memoryReport({ batch, input, outputElements, params, dtype }) {
    const inputElements = batch * input;
    const lines = [
      ['Input size', inputElements],
      ['Forward/backward pass size', 2 * outputElements],
      ['Params size', params],
      ['Estimated Total Size', inputElements + 2 * outputElements + params],
    ];
    const size = (bytes) => `${integer.format(bytes)} 字节 · ${mebibytes.format(bytes / 2 ** 20)} MiB`;
    write('summary-dtype-heading', `通用估算 · ${dtype.label}（${dtype.bytes} 字节）`);
    byId('summary-memory-rows').replaceChildren(...lines.map(([label, elements]) => row(label, [size(elements * 4), size(elements * dtype.bytes)])));
    write('summary-memory-formula', `总空间 ≈ (输入 ${integer.format(inputElements)} + 2 × 模块输出 ${integer.format(outputElements)} + 参数 ${integer.format(params)}) × 每元素字节数`);
  }

  function writePython(rows, batch, input, dtype) {
    const declarations = rows.map(({ code }) => `    ${code},`).join('\n');
    write('summary-python', `import torch
from torch import nn

# 构造当前全连接模型并选择数据类型
dtype = torch.${dtype.torch}
model = nn.Sequential(
${declarations}
).to(dtype=dtype)
x = torch.zeros(${shapeTuple([batch, input])}, dtype=dtype)

params = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

# 逐模块统计输出，用两倍输出量近似前后向空间
output_elements = 0
y = x
with torch.no_grad():
    for layer in model:
        y = layer(y)
        output_elements += y.numel()

input_bytes = x.numel() * x.element_size()
pass_bytes = 2 * output_elements * x.element_size()
print("输出形状：", tuple(y.shape))
print("参数总量、可训练、不可训练：", params, trainable, params - trainable)
print("输入、前后向、参数、总估算（字节）：",
      input_bytes, pass_bytes, param_bytes, input_bytes + pass_bytes + param_bytes)

# 安装 torchsummary 后可单独查看经典 4 字节报告
# from torchsummary import summary
# summary(model.float(), input_size=(${input},), batch_size=${batch}, device="cpu")`);
  }

  function render() {
    for (const field of controls) {
      if (!field.disabled && field.validity.valid) validValues.set(field, field.valueAsNumber);
      field.setAttribute('aria-invalid', String(!field.validity.valid));
    }
    const depth = valueFor(fields.depth);
    hidden.forEach(({ label, field }, index) => {
      label.hidden = index >= depth;
      field.disabled = label.hidden;
    });
    byId('summary-hidden-group').hidden = depth === 0;
    byId('summary-input-error').hidden = controls.every((field) => field.validity.valid);
    const input = valueFor(fields.inputs);
    const output = valueFor(fields.outputs);
    const batch = valueFor(fields.batch);
    const dtype = types[fields.dtype.value];
    const widths = [input, ...hidden.slice(0, depth).map(({ field }) => valueFor(field)), output];
    const rows = modelRows(widths, fields.bias.checked);
    const params = rows.reduce((sum, step) => sum + step.parameters, 0);
    const weights = rows.reduce((sum, step) => sum + step.weights, 0);
    const biases = rows.reduce((sum, step) => sum + step.biases, 0);
    const outputElements = rows.reduce((sum, step) => sum + batch * step.output, 0);
    layers = widths.map((width, index) => {
      if (index === 0) return { width, title: '输入', ink: 'blue' };
      if (index === widths.length - 1) return { width, title: '输出', ink: 'violet' };
      return { width, title: `隐藏层 ${index}`, ink: 'accent' };
    });
    diagram.style.setProperty('--topology-width', `${Math.max(288, layers.length * 80)}px`);
    diagram.setAttribute('aria-label', layers.map(({ title, width }) => `${title} ${width}`).join(' → '));
    draw();
    write('summary-network-shapes', `${shapeTuple([batch, input])} → ${shapeTuple([batch, output])}`);
    write('summary-total-params', integer.format(params));
    write('summary-trainable-params', integer.format(params));
    write('summary-frozen-params', '0');
    byId('summary-layer-rows').replaceChildren(...rows.map((step, index) => row(`${step.label}-${index + 1}`, [
      shapeTuple([batch, step.input]), shapeTuple([batch, step.output]),
      step.weightShape ? shapeTuple(step.weightShape) : '—', step.biasShape ? shapeTuple(step.biasShape) : '—',
      integer.format(step.weights), integer.format(step.biases), integer.format(step.parameters),
    ])));
    write('summary-parameter-formula', `参数总量 = 权重 ${integer.format(weights)} + 偏置 ${integer.format(biases)} = ${integer.format(params)}`);
    memoryReport({ batch, input, outputElements, params, dtype });
    writePython(rows, batch, input, dtype);
  }

  byId('summary-grow-batch').addEventListener('click', () => {
    fields.batch.value = Math.min(Number(fields.batch.max), valueFor(fields.batch) * 2);
    render();
  });
  byId('summary-wide').addEventListener('click', () => {
    fields.depth.value = 2;
    hidden[0].field.disabled = hidden[1].field.disabled = false;
    hidden[0].field.value = 400;
    hidden[1].field.value = 1000;
    render();
  });
  bindControls(form, render);
})();
