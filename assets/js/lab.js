(() => {
  'use strict';

  const root = document.documentElement;
  const themeKey = 'ai-learning-lab-theme';
  const lightPreference = matchMedia('(prefers-color-scheme: light)');
  let selectedTheme;

  try {
    const savedTheme = localStorage.getItem(themeKey);
    if (savedTheme === 'light' || savedTheme === 'dark') selectedTheme = savedTheme;
  } catch {
    // 禁用存储时仍允许在当前页面切换主题。
  }

  function applyTheme(theme) {
    root.dataset.theme = theme;
    const toggle = document.querySelector('[data-theme-toggle]');
    if (toggle) {
      const dark = theme === 'dark';
      const label = dark ? '切换为浅色主题' : '切换为深色主题';
      toggle.setAttribute('aria-label', label);
      toggle.title = label;
      toggle.firstElementChild.textContent = dark ? '☀' : '☾';
    }
    document.dispatchEvent(new Event('lab-theme-change'));
  }

  function systemTheme() {
    return lightPreference.matches ? 'light' : 'dark';
  }

  // 在加载样式前设置主题，避免出现瞬间的主题闪烁。
  applyTheme(selectedTheme ?? systemTheme());
  document.addEventListener('DOMContentLoaded', () => {
    applyTheme(root.dataset.theme);
    document.querySelector('[data-theme-toggle]')?.addEventListener('click', () => {
      selectedTheme = root.dataset.theme === 'dark' ? 'light' : 'dark';
      applyTheme(selectedTheme);
      try {
        localStorage.setItem(themeKey, selectedTheme);
      } catch {
        // 有些浏览器会限制 file:// 页面保存偏好。
      }
    });
  });
  lightPreference.addEventListener('change', () => {
    if (!selectedTheme) applyTheme(systemTheme());
  });

  const decimal = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 6, useGrouping: false });

  function format(value) {
    return decimal.format(Math.abs(value) < 0.0000005 ? 0 : value).replace('-', '−');
  }

  function factor(value) {
    return value < 0 ? `(${format(value)})` : format(value);
  }

  function addBias(expression, bias) {
    return `${expression} ${bias < 0 ? '−' : '+'} ${format(Math.abs(bias))}`;
  }

  function dot(vector, weights) {
    return vector.reduce((sum, value, index) => sum + value * weights[index], 0);
  }

  function shapeTuple(dimensions) {
    return `(${dimensions.join(', ')}${dimensions.length === 1 ? ',' : ''})`;
  }

  function renderTensorShape(element, dimensions, label) {
    // 维数不变时更新已有标记，切换维数时才重新创建。
    if (element.children.length !== dimensions.length) {
      element.replaceChildren(...dimensions.map(() => document.createElement('span')));
    }
    dimensions.forEach((value, index) => { element.children[index].textContent = value; });
    element.setAttribute('aria-label', `${label} ${dimensions.join('，')}`);
  }

  function linearLayout(input, output, hasBias = true) {
    // nn.Linear 按输出特征存储权重的每一行，偏置每个输出一个。
    const weights = input * output;
    const biases = hasBias ? output : 0;
    return { weightShape: [output, input], biasShape: hasBias ? [output] : null, weights, biases, parameters: weights + biases };
  }

  function bindControls(form, render) {
    function update() {
      for (const output of form.querySelectorAll('[data-value-for]')) {
        output.value = format(form.elements[output.dataset.valueFor].valueAsNumber);
      }
      render();
    }

    form.addEventListener('input', update);
    form.addEventListener('submit', (event) => event.preventDefault());
    form.querySelector('[data-reset]').addEventListener('click', () => {
      form.reset();
      update();
    });
    update();
  }

  async function copyCode(code) {
    try {
      await navigator.clipboard.writeText(code.textContent);
      return true;
    } catch {
      // 本地文件或受限浏览器可以使用选区复制作为后备。
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      let copied = false;
      try { copied = document.execCommand('copy'); } catch { /* 保留选区供手动复制。 */ }
      if (copied) selection.removeAllRanges();
      return copied;
    }
  }

  window.Lab = { format, factor, addBias, dot, bindControls, shapeTuple, renderTensorShape, linearLayout, copyCode };
})();
