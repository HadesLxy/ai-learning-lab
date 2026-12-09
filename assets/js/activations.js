(() => {
  'use strict';

  // 根据符号选择指数形式，避免对很大的负输入计算 exp(−x)。
  function sigmoid(x) {
    const exp = Math.exp(-Math.abs(x));
    return x >= 0 ? 1 / (1 + exp) : exp / (1 + exp);
  }

  function sigmoidDerivative(x) {
    const exp = Math.exp(-Math.abs(x));
    return exp / (1 + exp) ** 2;
  }

  function rectifier(alpha) {
    return {
      apply: (x) => x < 0 ? alpha * x : x,
      derivative: (x) => x === 0 && alpha !== 1 ? null : (x < 0 ? alpha : 1),
      leftDerivative: alpha,
    };
  }

  function elu(alpha) {
    return {
      apply: (x) => x < 0 ? alpha * Math.expm1(x) : x,
      derivative: (x) => x === 0 && alpha !== 1 ? null : (x < 0 ? alpha * Math.exp(x) : 1),
      leftDerivative: alpha,
    };
  }

  function normalDensity(x) {
    return Math.exp(-(x * x) / 2) / Math.sqrt(2 * Math.PI);
  }

  function normalCdf(x) {
    if (x === 0) return 0.5;
    // Abramowitz–Stegun 26.2.17。先求右尾，再利用对称性获得负半轴累积概率。
    const t = 1 / (1 + 0.2316419 * Math.abs(x));
    const polynomial = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    const tail = normalDensity(x) * polynomial;
    return x < 0 ? tail : 1 - tail;
  }

  const activations = {
    step: { apply: (x) => Number(x >= 0), derivative: (x) => x === 0 ? null : 0 },
    sigmoid: { apply: sigmoid, derivative: sigmoidDerivative },
    tanh: { apply: Math.tanh, derivative: (x) => 1 - Math.tanh(x) ** 2 },
    relu: { apply: (x) => Math.max(0, x), derivative: (x) => x === 0 ? null : Number(x > 0), leftDerivative: 0 },
    silu: { apply: (x) => x * sigmoid(x), derivative: (x) => sigmoid(x) + x * sigmoidDerivative(x) },
    gelu: { apply: (x) => x * normalCdf(x), derivative: (x) => normalCdf(x) + x * normalDensity(x) },
    softplus: {
      apply: (x) => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x))),
      derivative: sigmoid,
    },
  };

  function softmax(scores) {
    // 平移后最大指数项恒为 1，且分母一定大于零。
    const max = Math.max(...scores);
    const shifted = scores.map((score) => score - max);
    const exp = shifted.map(Math.exp);
    const denominator = exp.reduce((sum, value) => sum + value, 0);
    const probabilities = exp.map((value) => value / denominator);
    return { max, shifted, exp, denominator, probabilities };
  }

  function softmaxPartial(probabilities, k, i) {
    const yk = probabilities[k];
    return k === i ? yk * (1 - yk) : -yk * probabilities[i];
  }

  Lab.activations = activations;
  Lab.rectifier = rectifier;
  Lab.elu = elu;
  Lab.normalDensity = normalDensity;
  Lab.normalCdf = normalCdf;
  Lab.softmax = softmax;
  Lab.softmaxPartial = softmaxPartial;
})();
