(() => {
  'use strict';

  const { format, shapeTuple, copyCode } = Lab;
  const { linearStep, activationStep, activationOptions, outputActivations, evaluate, registeredParameters, parameterCounts } = Lab.networkModel;
  const byId = (id) => document.getElementById(`checkpoint-${id}`);
  const write = (id, value) => { byId(id).textContent = value; };
  const defaults = { width: 4, names: 'sequential', activation: 'Tanh' };
  const features = [1, -0.5, 0.25];
  const modelDtype = 'torch.float32';
  const modelDevice = 'cpu';
  const configControls = ['width', 'names', 'activation'].map(byId);
  const inputControls = ['input-size', 'dtype', 'device'].map(byId);
  const tensor = byId('tensor');
  let live = buildModel(defaults);
  let saved;
  let beforeLoad;

  function buildModel(config) {
    const { width, activation } = config;
    const firstActivation = activationOptions.find(({ label }) => label === activation);
    const relu = activationOptions.find(({ label }) => label === 'ReLU');
    return {
      config,
      steps: [
        linearStep('隐藏层 1', 1, 'linear1', features.length, width),
        activationStep('隐藏层 1', 1, 'activation1', width, firstActivation),
        linearStep('隐藏层 2', 2, 'linear2', width, 4),
        activationStep('隐藏层 2', 2, 'activation2', 4, relu),
        linearStep('输出层', 3, 'out', 4, 2),
        activationStep('输出层', 3, 'output_activation', 2, outputActivations.softmax),
      ],
    };
  }

  function parameters(model) {
    return registeredParameters(model.steps, 'module', model.config.names);
  }

  function parameterMap(model) {
    return Object.fromEntries(parameters(model).map((item) => [item.key, item]));
  }

  function restore(model, state) {
    // 调用者已核对全部键和形状。按名称复制，注册表与前向计算共用目标数组。
    for (const { key, values } of parameters(model)) values.splice(0, values.length, ...state[key]);
  }

  function snapshot(model) {
    // 只序列化参数张量的数值。结构配置留在页面中，用来复算参考输出。
    const json = JSON.stringify(Object.fromEntries(parameters(model).map(({ key, values }) => [key, values])), null, 2);
    const copy = buildModel(model.config);
    restore(copy, JSON.parse(json));
    return { json, model: copy };
  }

  function mismatches() {
    if (!saved) return [];
    const current = parameterMap(live);
    const stored = parameterMap(saved.model);
    const messages = [];
    const missing = Object.keys(current).filter((key) => !Object.hasOwn(stored, key));
    const unexpected = Object.keys(stored).filter((key) => !Object.hasOwn(current, key));
    if (missing.length) messages.push(`Missing keys · 当前模型需要 ${missing.join('、')}`);
    if (unexpected.length) messages.push(`Unexpected keys · 存档多出 ${unexpected.join('、')}`);
    for (const [key, entry] of Object.entries(current)) {
      if (!Object.hasOwn(stored, key)) continue;
      const original = shapeTuple(stored[key].shape);
      const target = shapeTuple(entry.shape);
      if (original !== target) messages.push(`Size mismatch · ${key} 的存档形状为 ${original}，目标形状为 ${target}`);
    }
    return messages;
  }

  const inputs = [...features, 0].map((value, index) => {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'number';
    input.className = 'matrix-cell';
    input.step = 'any';
    input.min = '-10';
    input.max = '10';
    input.required = true;
    input.defaultValue = value;
    label.append(`特征 ${index + 1}`, input);
    byId('features').append(label);
    return { label, input };
  });

  function readInput() {
    const count = Number(byId('input-size').value);
    const dtype = byId('dtype').value;
    const device = byId('device').value;
    const visible = inputs.slice(0, count);
    const errors = [];
    if (count !== features.length) errors.push(`形状不匹配 · 输入有 ${count} 个特征，第一层需要 ${features.length} 个。`);
    if (dtype !== modelDtype) errors.push(`dtype 不匹配 · 输入为 ${dtype}，参数为 ${modelDtype}。`);
    if (device !== modelDevice) errors.push(`device 不匹配 · 输入在 ${device}，模型在 ${modelDevice}。`);
    if (visible.some(({ input }) => !input.validity.valid)) errors.push('特征值无效 · 请输入 −10 到 10 之间的数。');
    return { vector: visible.map(({ input }) => input.valueAsNumber), errors };
  }

  function showMessages(id, messages) {
    byId(id).replaceChildren(...messages.map((message) => {
      const item = document.createElement('li');
      item.textContent = message;
      return item;
    }));
  }

  function renderPrediction() {
    const count = Number(byId('input-size').value);
    inputs.forEach(({ label, input }, index) => {
      label.hidden = index >= count;
      input.setAttribute('aria-invalid', String(!label.hidden && !input.validity.valid));
    });
    const { vector, errors } = readInput();
    showMessages('input-errors', errors);
    byId('repair').disabled = errors.length === 0;
    write('forward-status', errors.length ? '先修复输入，再运行前向传播。' : '检查通过。更改输入时会重新计算三个状态的输出。');
    const result = (model) => model && !errors.length ? evaluate(model.steps, [vector]).at(-1).output[0] : null;
    const reference = result(saved?.model);
    const readings = [['存档模型', reference], ['最近一次成功加载前', result(beforeLoad)], ['当前模型', result(live)]];
    byId('predictions').replaceChildren(...readings.map(([label, probabilities]) => {
      const row = document.createElement('tr');
      const name = document.createElement('th');
      name.scope = 'row';
      name.textContent = label;
      row.append(name);
      const difference = reference && probabilities ? Math.max(...probabilities.map((value, index) => Math.abs(value - reference[index]))) : null;
      const summary = probabilities
        ? [...probabilities.map(format), probabilities[0] === probabilities[1] ? '并列' : String(Number(probabilities[1] > probabilities[0]))]
        : ['—', '—', '—'];
      const delta = difference === null ? '—' : difference === 0 ? '0' : difference.toExponential(4);
      for (const value of [...summary, delta]) row.insertCell().textContent = value;
      return row;
    }));
    return errors.length === 0;
  }

  function renderTensors() {
    const maps = [saved?.model, beforeLoad, live].map((model) => model ? parameterMap(model) : {});
    const keys = new Set([...Object.keys(maps[2]), ...Object.keys(maps[0]), ...Object.keys(maps[1])]);
    const selected = tensor.value;
    tensor.replaceChildren(...[...keys].map((key) => new Option(key)));
    if (keys.has(selected)) tensor.value = selected;
    ['saved-tensor', 'before-tensor', 'live-tensor'].forEach((id, index) => {
      const entry = maps[index][tensor.value];
      const vector = (values) => `[${values.map(format).join(', ')}]`;
      if (!entry) {
        write(id, '无此参数');
        return;
      }
      const value = entry.shape.length === 2 ? `[${entry.values.map(vector).join(',\n ')}]` : vector(entry.values);
      write(id, `${shapeTuple(entry.shape)}\n${value}`);
    });
  }

  function render() {
    write('architecture', live.steps.map(({ code }) => code.replace(/^nn\./, '')).join(' → '));
    const counts = parameterCounts(parameters(live));
    write('counts', `${counts.tensors} 个参数张量 · ${counts.total} 个标量参数`);
    byId('load').disabled = byId('clear').disabled = !saved;
    write('json', saved?.json ?? '暂无存档');
    const errors = mismatches();
    showMessages('load-errors', errors);
    let compatibility = '先保存当前模型，再尝试重建或加载。';
    if (saved) {
      if (errors.length) compatibility = '兼容性检查未通过。';
      else if (saved.model.config.activation !== live.config.activation) {
        compatibility = `参数可加载。第一层激活从 ${saved.model.config.activation} 变为 ${live.config.activation}，计算逻辑已改变，输出可能不同。`;
      } else compatibility = '存档与当前模型的参数名称、形状及激活均匹配。';
    }
    write('compatibility', compatibility);
    renderTensors();
    renderPrediction();
  }

  const example = {
    'model.py': [
      'from torch import nn', '', '', 'def build_model():', '    # 参数键来自子模块的位置',
      '    return nn.Sequential(', ...live.steps.map(({ code }) => `        ${code},`), '    )', '',
    ].join('\n'),
    'save_model.py': `from pathlib import Path
import torch
from model import build_model


if __name__ == "__main__":
    # 固定随机种子，创建尚未训练的示例模型
    torch.manual_seed(7)
    model = build_model()
    path = Path(__file__).with_name("model.pt")
    torch.save(model.state_dict(), path)
    print("已保存随机初始化的参数：", path)
`,
    'predict.py': `from pathlib import Path
import torch
from model import build_model


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    path = Path(__file__).with_name("model.pt")
    # 先将状态字典读入 CPU，再装入重新构建的模型
    model = build_model()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    # 使用模型的 dtype 和 device 创建输入，检查最后一个维度
    weight = model[0].weight
    x = torch.tensor([${features.join(', ')}], dtype=weight.dtype, device=weight.device)
    assert x.shape[-1] == model[0].in_features
    with torch.no_grad():
        probabilities = model(x)
    print("示例概率：", probabilities.tolist())
    print("概率和：", probabilities.sum().item())
    print("最高概率类别：", probabilities.argmax().item())
`,
  };

  function renderCode() {
    write('code', example[byId('file').value]);
    byId('code').parentElement.scrollTop = 0;
    write('copy-status', '');
  }

  for (const control of configControls) control.addEventListener('change', () => {
    live = buildModel({ width: Number(byId('width').value), names: byId('names').value, activation: byId('activation').value });
    write('status', '已重建当前模型。');
    render();
  });
  for (const control of inputControls) control.addEventListener('change', renderPrediction);
  for (const { input } of inputs) input.addEventListener('input', renderPrediction);
  tensor.addEventListener('change', renderTensors);

  byId('random').addEventListener('click', () => {
    for (const { type, input, weight, bias } of live.steps) {
      if (type !== 'linear') continue;
      // 与 nn.Linear 默认初始化使用相同的均匀分布范围。
      const bound = 1 / Math.sqrt(input);
      const sample = () => (2 * Math.random() - 1) * bound;
      for (const row of weight) for (let column = 0; column < row.length; column++) row[column] = sample();
      for (let row = 0; row < bias.length; row++) bias[row] = sample();
    }
    write('status', '已随机初始化当前模型。');
    render();
  });
  byId('save').addEventListener('click', () => {
    saved = snapshot(live);
    beforeLoad = undefined;
    write('status', '已把当前参数复制到模拟存档。');
    render();
  });
  byId('load').addEventListener('click', () => {
    if (!saved) return;
    if (mismatches().length) {
      write('status', '加载被拒绝，当前参数保持原值。');
      return;
    }
    beforeLoad = snapshot(live).model;
    restore(live, JSON.parse(saved.json));
    write('status', '已按名称将存档参数加载到当前模型。');
    render();
  });
  byId('clear').addEventListener('click', () => {
    saved = beforeLoad = undefined;
    write('status', '已清空模拟存档。');
    render();
  });
  byId('forward').addEventListener('click', () => {
    if (renderPrediction()) write('forward-status', '前向传播完成，可以在下方比较输出。');
  });
  byId('repair').addEventListener('click', () => {
    byId('input-size').value = String(features.length);
    byId('dtype').value = modelDtype;
    byId('device').value = modelDevice;
    inputs.slice(0, features.length).forEach(({ input }) => {
      if (!input.validity.valid) input.value = input.defaultValue;
    });
    renderPrediction();
    write('forward-status', '已将输入的形状、dtype 和 device 与模型对齐，并重新计算输出。');
  });
  byId('reset').addEventListener('click', () => {
    live = buildModel(defaults);
    saved = beforeLoad = undefined;
    for (const [id, value] of Object.entries(defaults)) byId(id).value = value;
    byId('input-size').value = String(features.length);
    byId('dtype').value = modelDtype;
    byId('device').value = modelDevice;
    for (const { input } of inputs) input.value = input.defaultValue;
    tensor.replaceChildren();
    byId('file').value = 'model.py';
    write('status', '已恢复课程模型和默认输入，模拟存档已清空。');
    render();
    renderCode();
  });
  byId('file').addEventListener('change', renderCode);
  byId('copy').addEventListener('click', async () => {
    const filename = byId('file').value;
    const copied = await copyCode(byId('code'));
    if (filename === byId('file').value) write('copy-status', copied ? `已复制 ${filename}。` : '已选中代码，可按 Ctrl+C 或 ⌘+C 复制。');
  });

  render();
  renderCode();
})();
