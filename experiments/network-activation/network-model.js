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

  function registeredParameters(steps, activationStyle) {
    const direct = [];
    const nested = [];
    for (const step of steps) {
      if (step.type === 'linear') {
        nested.push(
          { key: `${step.name}.weight`, owner: step.name, member: 'weight', kind: 'weight', shape: [step.output, step.input], values: step.weight },
          { key: `${step.name}.bias`, owner: step.name, member: 'bias', kind: 'bias', shape: [step.output], values: step.bias },
        );
      } else if (step.parameters) {
        const childModule = activationStyle === 'module';
        const key = childModule ? `${step.name}.weight` : `${step.name}_weight`;
        const collection = childModule ? nested : direct;
        collection.push({ key, owner: childModule ? step.name : '', member: childModule ? 'weight' : key, kind: 'weight', shape: [1], values: [preluInitial] });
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

  function pythonExample({ steps, shape, vectors, parameters, activationStyle, variableStyle }) {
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
    const weights = steps.filter((step) => step.type === 'linear').flatMap((step) => [
      `        model.${step.name}.weight.copy_(torch.tensor(`,
      `            ${pythonList(step.weight)}, dtype=torch.float64))`,
      `        model.${step.name}.bias.copy_(torch.tensor(${pythonList(step.bias)}, dtype=torch.float64))`,
    ]);
    const shapeOut = [...shape.slice(0, -1), steps.at(-1).output];
    const suffix = [
      `        return ${input}`, '', '', 'if __name__ == "__main__":',
      '    model = CustomNetwork().double().eval()', '    # 写入与网页一致的固定示例权重和偏置',
      '    with torch.no_grad():', ...weights, '', '    # 按当前设置恢复张量的各个维度',
      '    x = torch.tensor([', ...vectors.map((vector) => `        ${pythonList(vector)},`),
      `    ], dtype=torch.float64).reshape(${shapeTuple(shape)})`, '    with torch.no_grad():',
      '        y = model(x)', '', `    assert y.shape == ${shapeTuple(shapeOut)}`,
      `    assert sum(p.numel() for p in model.parameters()) == ${parameters}`,
      '    print("输出形状：", y.shape)', '    print("示例前向输出：", y)', '',
    ];
    return { prefix, body, suffix, asModule };
  }

  Lab.networkModel = { activationOptions, outputActivations, linearParameters, evaluate, registeredParameters, parameterCounts, pythonExample };
})();
