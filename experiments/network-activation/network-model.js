(() => {
  'use strict';

  const { activations, dot, elu, rectifier, shapeTuple, softmax } = Lab;
  const elementwise = (apply) => (vector) => vector.map(apply);
  const sigmoid = activations.sigmoid.apply;
  const preluInitial = 0.25;
  const activationOptions = [
    { label: '无激活' },
    { label: 'ReLU', code: 'nn.ReLU()', fn: 'torch.relu', apply: elementwise(activations.relu.apply) },
    { label: 'Sigmoid', code: 'nn.Sigmoid()', fn: 'torch.sigmoid', apply: elementwise(sigmoid) },
    { label: 'Tanh', code: 'nn.Tanh()', fn: 'torch.tanh', apply: elementwise(Math.tanh) },
    { label: 'Leaky ReLU', code: 'nn.LeakyReLU(negative_slope=0.01)', fn: 'F.leaky_relu', args: ', negative_slope=0.01', apply: elementwise(rectifier(0.01).apply) },
    { label: 'PReLU', code: `nn.PReLU(num_parameters=1, init=${preluInitial})`, fn: 'torch.prelu', parameters: 1, apply: elementwise(rectifier(preluInitial).apply) },
    { label: 'RReLU', code: 'nn.RReLU(lower=1/8, upper=1/3)', fn: 'F.rrelu', args: ', lower=1/8, upper=1/3, training=self.training', apply: elementwise(rectifier((1/8 + 1/3) / 2).apply) },
    { label: 'ELU', code: 'nn.ELU(alpha=1.0)', fn: 'F.elu', args: ', alpha=1.0', apply: elementwise(elu(1).apply) },
    { label: 'SiLU', code: 'nn.SiLU()', fn: 'F.silu', apply: elementwise(activations.silu.apply) },
    { label: 'GELU', code: 'nn.GELU(approximate="none")', fn: 'F.gelu', args: ', approximate="none"', apply: elementwise(activations.gelu.apply) },
    { label: 'Softplus', code: 'nn.Softplus(beta=1.0)', fn: 'F.softplus', args: ', beta=1.0', apply: elementwise(activations.softplus.apply) },
  ];
  const outputActivations = {
    none: activationOptions[0],
    sigmoid: activationOptions[2],
    softmax: { label: 'Softmax', code: 'nn.Softmax(dim=-1)', fn: 'torch.softmax', args: ', dim=-1', apply: (vector) => softmax(vector).probabilities },
  };

  function linearParameters(layer, input, output) {
    // 每层的固定示例权重和偏置可随宽度重建，权重按 PyTorch 的行顺序存放。
    const weight = Array.from({ length: output }, (_, row) => Array.from({ length: input }, (_, column) =>
      ((layer * 3 + row * 2 + column * 3) % 9 - 4) / 10));
    const bias = Array.from({ length: output }, (_, row) => ((layer + row) % 5 - 2) / 10);
    return { weight, bias };
  }

  function linearStep(stage, layer, name, input, output) {
    return {
      stage, layer, name, type: 'linear', code: `nn.Linear(${input}, ${output})`, input, output,
      parameters: Lab.linearLayout(input, output).parameters, ...linearParameters(layer, input, output),
    };
  }

  function activationStep(stage, layer, name, width, activation) {
    return {
      stage, layer, name, type: 'activation', code: activation.code, activation,
      input: width, output: width, parameters: activation.parameters ?? 0,
    };
  }

  function evaluate(steps, vectors) {
    let current = vectors;
    return steps.map((step) => {
      const input = current;
      // 保留每个前导索引的向量位置，各位置共用同一套参数。
      const products = step.type === 'linear' ? input.map((vector) => step.weight.map((row) => dot(vector, row))) : null;
      current = products
        ? products.map((row) => row.map((value, index) => value + step.bias[index]))
        : input.map(step.activation.apply);
      return { input, products, output: current };
    });
  }

  function moduleRegistration(step, index, buildMode) {
    if (buildMode === 'sequential') return { key: String(index), access: `model[${index}]` };
    if (buildMode === 'modulelist') return { key: `layers.${index}`, access: `model.layers[${index}]` };
    return { key: step.name, access: `model.${step.name}` };
  }

  function registeredParameters(steps, activationStyle, buildMode = 'custom') {
    const direct = [];
    const nested = [];
    for (const [index, step] of steps.entries()) {
      const { key: owner, access } = moduleRegistration(step, index, buildMode);
      if (step.type === 'linear') {
        nested.push(
          { key: `${owner}.weight`, owner, access: `${access}.weight`, member: 'weight', kind: 'weight', shape: [step.output, step.input], values: step.weight },
          { key: `${owner}.bias`, owner, access: `${access}.bias`, member: 'bias', kind: 'bias', shape: [step.output], values: step.bias },
        );
      } else if (step.parameters) {
        const childModule = activationStyle === 'module' || buildMode !== 'custom';
        const key = childModule ? `${owner}.weight` : `${step.name}_weight`;
        const collection = childModule ? nested : direct;
        collection.push({ key, owner: childModule ? owner : '', access: childModule ? `${access}.weight` : `model.${key}`, member: childModule ? 'weight' : key, kind: 'weight', shape: [1], values: [preluInitial] });
      }
    }
    // PyTorch 先枚举模型自身注册的参数，再按注册顺序访问各子模块。
    return [...direct, ...nested];
  }

  function parameterCounts(parameters) {
    const counts = { tensors: parameters.length, weight: 0, bias: 0, total: 0 };
    for (const { shape, kind } of parameters) {
      const size = shape.reduce((product, dimension) => product * dimension, 1);
      counts[kind] += size;
      counts.total += size;
    }
    return counts;
  }

  const pythonList = (values) => JSON.stringify(values).replaceAll(',', ', ');

  function customClass(steps, activationStyle, variableStyle) {
    const asModule = (step) => step.type === 'linear' || activationStyle === 'module';
    const declarations = [];
    const imports = ['import torch', 'from torch import nn'];
    if (steps.some((step) => !asModule(step) && step.activation.fn.startsWith('F.'))) imports.push('from torch.nn import functional as F');

    let input = 'x';
    const body = steps.map((step) => {
      let call;
      if (asModule(step)) {
        declarations.push(`        self.${step.name} = ${step.code}  # ${step.stage}`);
        call = `self.${step.name}(${input})`;
      } else if (step.parameters) {
        // 函数式 PReLU 仍需注册可学习斜率，参数数量与模块写法相同。
        declarations.push(`        self.${step.name}_weight = nn.Parameter(torch.full((1,), ${preluInitial}))`);
        call = `${step.activation.fn}(${input}, self.${step.name}_weight)`;
      } else call = `${step.activation.fn}(${input}${step.activation.args ?? ''})`;

      const output = variableStyle === 'named' ? `${step.name}_out` : 'x';
      input = output;
      return `${output} = ${call}`;
    });

    const prefix = [
      ...imports, '', '', 'class CustomNetwork(nn.Module):', '    def __init__(self):',
      '        super().__init__()', '        # 定义并注册模型组件', ...declarations, '',
      '    def forward(self, x):', '        # 按顺序执行变换',
    ];
    return { prefix, body, closing: [`        return ${input}`], build: 'CustomNetwork()', asModule, forwardLines: body };
  }

  function containerClass(steps, buildMode) {
    const imports = ['import torch', 'from torch import nn', '', ''];
    const asModule = () => true;
    if (buildMode === 'sequential') {
      const prefix = [...imports, 'def build_model():', '    return nn.Sequential(',
        ...steps.map((step) => `        ${step.code},`), '    )'];
      return { prefix, body: [], closing: [], build: 'build_model()', asModule, forwardLines: steps.map(() => 'input = module(input)') };
    }

    const prefix = [...imports, 'class ListNetwork(nn.Module):', '    def __init__(self):',
      '        super().__init__()', '        # 注册子模块，前向顺序由下方的循环定义',
      '        self.layers = nn.ModuleList([', ...steps.map((step) => `            ${step.code},`),
      '        ])', '', '    def forward(self, x):'];
    return {
      prefix, body: ['for module in self.layers:', '    x = module(x)'], closing: ['        return x'],
      build: 'ListNetwork()', asModule, forwardLines: steps.map(() => 'x = module(x)'),
    };
  }

  function pythonExample({ steps, shape, vectors, parameters, activationStyle, variableStyle, buildMode }) {
    const definition = buildMode === 'custom'
      ? customClass(steps, activationStyle, variableStyle)
      : containerClass(steps, buildMode);
    const weights = steps.flatMap((step, index) => {
      if (step.type !== 'linear') return [];
      const { access } = moduleRegistration(step, index, buildMode);
      return [
        `        ${access}.weight.copy_(torch.tensor(`,
        `            ${pythonList(step.weight)}, dtype=torch.float64, device=device))`,
        `        ${access}.bias.copy_(torch.tensor(`,
        `            ${pythonList(step.bias)}, dtype=torch.float64, device=device))`,
      ];
    });
    const shapeOut = [...shape.slice(0, -1), steps.at(-1).output];
    const suffix = [
      ...definition.closing, '', '', 'if __name__ == "__main__":',
      '    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
      `    model = ${definition.build}.to(device=device, dtype=torch.float64).eval()`,
      '    # 写入与网页一致的固定示例权重和偏置',
      '    with torch.no_grad():', ...weights, '', '    # 按当前设置恢复张量的各个维度',
      '    x = torch.tensor([', ...vectors.map((vector) => `        ${pythonList(vector)},`),
      `    ], dtype=torch.float64, device=device).reshape(${shapeTuple(shape)})`, '    with torch.no_grad():',
      '        y = model(x)', '', `    assert y.shape == ${shapeTuple(shapeOut)}`,
      `    assert sum(p.numel() for p in model.parameters()) == ${parameters}`,
      '    print("输出形状：", y.shape)', '    print("示例前向输出：", y)', '',
    ];
    return { ...definition, suffix, buildMode };
  }

  Lab.networkModel = { activationOptions, outputActivations, linearStep, activationStep, evaluate, moduleRegistration, registeredParameters, parameterCounts, pythonExample };
})();
