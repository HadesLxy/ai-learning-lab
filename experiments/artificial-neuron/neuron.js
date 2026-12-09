(() => {
  'use strict';

  const { format, factor, addBias, dot, activations } = Lab;
  const form = document.querySelector('#neuron-controls');
  const fields = form.elements;
  const sumDisplay = document.querySelector('#neuron-sum');
  const outputDisplay = document.querySelector('#neuron-output');
  const sumCalculation = document.querySelector('#neuron-calculation');
  const activationCalculation = document.querySelector('#activation-calculation');
  const description = document.querySelector('#activation-description');

  const activationOptions = {
    relu: { name: 'ReLU', apply: activations.relu.apply, formula: (z) => `max(0, ${z})`, description: 'ReLU 保留正数，将负数和零映射为 0。' },
    sigmoid: { name: 'Sigmoid', apply: activations.sigmoid.apply, formula: (z) => `1 / (1 + exp(−(${z})))`, description: 'Sigmoid 将实数压缩到 0 和 1 之间，输入为 0 时输出 0.5。' },
    tanh: { name: 'Tanh', apply: activations.tanh.apply, formula: (z) => `tanh(${z})`, description: 'Tanh 将实数压缩到 −1 和 1 之间，输入为 0 时输出 0。' },
    identity: { name: '恒等', apply: (z) => z, formula: (z) => z, description: '恒等函数原样传递预激活值。' },
  };

  let diagramValues;
  const draw = Lab.drawNeuron(document.querySelector('#neuron-diagram'), () => diagramValues);

  Lab.bindControls(form, () => {
    const inputs = [fields.x1, fields.x2, fields.x3].map((field) => field.valueAsNumber);
    const weights = [fields.w1, fields.w2, fields.w3].map((field) => field.valueAsNumber);
    const bias = fields.bias.valueAsNumber;
    const activation = activationOptions[fields.activation.value];
    const sum = dot(inputs, weights) + bias;
    const output = activation.apply(sum);
    const displayedOutput = format(output);
    const outputSeparator = Number(displayedOutput.replace('−', '-')) === output ? '=' : '≈';
    const terms = inputs.map((value, index) => `${factor(value)} × ${factor(weights[index])}`);

    sumDisplay.textContent = format(sum);
    outputDisplay.textContent = displayedOutput;
    sumCalculation.textContent = `z = ${addBias(terms.join(' + '), bias)} = ${format(sum)}`;
    activationCalculation.textContent = `y = ${activation.formula('z')} = ${activation.formula(format(sum))} ${outputSeparator} ${displayedOutput}`;
    description.textContent = activation.description;
    diagramValues = { inputs, weights, bias, sum, activation: activation.name, output };
    draw();
  });
})();
