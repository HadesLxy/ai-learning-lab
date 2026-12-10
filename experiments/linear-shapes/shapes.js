(() => {
  'use strict';

  const form = document.querySelector('#shape-controls');
  const { renderTensorShape, shapeTuple, linearLayout } = Lab;
  const fields = form.elements;
  const displays = Object.fromEntries([
    'input-shape', 'output-shape', 'input-tuple', 'output-tuple', 'linear-constructor',
    'vector-count', 'parameter-count', 'weight-shape', 'bias-shape', 'vector-formula',
    'parameter-formula', 'transform-formula', 'sharing-note',
  ].map((id) => [id, document.getElementById(id)]));

  function show(id, value) {
    displays[id].textContent = value;
  }

  Lab.bindControls(form, () => {
    const first = fields.dim1.valueAsNumber;
    const second = fields.dim2.valueAsNumber;
    const input = fields.inFeatures.valueAsNumber;
    const output = fields.outFeatures.valueAsNumber;
    const hasBias = fields.bias.checked;
    const vectors = first * second;
    const { parameters, weightShape, biasShape } = linearLayout(input, output, hasBias);

    const inputShape = [first, second, input];
    const outputShape = [first, second, output];
    renderTensorShape(displays['input-shape'], inputShape, '输入形状');
    renderTensorShape(displays['output-shape'], outputShape, '输出形状');
    show('input-tuple', shapeTuple(inputShape));
    show('output-tuple', shapeTuple(outputShape));
    show('linear-constructor', `nn.Linear(in_features=${input}, out_features=${output}, bias=${hasBias ? 'True' : 'False'})`);
    show('vector-count', vectors);
    show('parameter-count', parameters);
    show('weight-shape', shapeTuple(weightShape));
    show('bias-shape', biasShape ? shapeTuple(biasShape) : '无偏置（None）');
    show('vector-formula', `特征向量数 = ${first} × ${second} = ${vectors}`);
    show('parameter-formula', `参数总量 = ${output} × ${input}${hasBias ? ` + ${output}` : ''} = ${parameters}`);
    show('transform-formula', `对每个位置 (i, j)，y[i, j, :] = x[i, j, :] Wᵀ${hasBias ? ' + b' : ''}`);
    show('sharing-note', `${vectors} 个特征向量共用同一个权重矩阵${hasBias ? '和同一个偏置向量' : ''}。前两维的大小决定应用这套参数的次数。`);
  });
})();
