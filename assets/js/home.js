(() => {
  'use strict';

  const buttons = [...document.querySelectorAll('[data-category]')];
  const cards = [...document.querySelectorAll('[data-experiment]')];
  const title = document.querySelector('#category-title');
  const count = document.querySelector('#category-count');
  const grid = document.querySelector('#experiment-grid');
  const empty = document.querySelector('#empty-category');

  function showCategory(selected) {
    for (const button of buttons) button.setAttribute('aria-pressed', String(button === selected));
    const visible = cards.filter((card) => card.dataset.experiment === selected.dataset.category);
    for (const card of cards) card.hidden = !visible.includes(card);
    title.textContent = selected.textContent;
    count.textContent = `${visible.length} 个实验`;
    grid.hidden = visible.length === 0;
    empty.hidden = visible.length !== 0;
  }

  for (const button of buttons) button.addEventListener('click', () => showCategory(button));
  showCategory(buttons.find((button) => button.getAttribute('aria-pressed') === 'true'));

  // 使用神经元实验的默认算例绘制首页预览。
  const inputs = [1, 2, -1];
  const weights = [0.5, 1, -0.5];
  const bias = -0.5;
  const sum = Lab.dot(inputs, weights) + bias;
  const draw = Lab.drawNeuron(document.querySelector('#hero-neuron'), () => ({
    inputs, weights, bias, sum, activation: 'ReLU', output: Math.max(0, sum),
  }));
  draw();
})();
