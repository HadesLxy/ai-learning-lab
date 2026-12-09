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

  const activations = {
    step: { apply: (x) => Number(x >= 0), derivative: (x) => x === 0 ? null : 0 },
    sigmoid: { apply: sigmoid, derivative: sigmoidDerivative },
    tanh: { apply: Math.tanh, derivative: (x) => 1 - Math.tanh(x) ** 2 },
    relu: { apply: (x) => Math.max(0, x), derivative: (x) => x === 0 ? null : Number(x > 0) },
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
  Lab.softmax = softmax;
  Lab.softmaxPartial = softmaxPartial;
})();
