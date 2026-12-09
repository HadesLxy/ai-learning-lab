(() => {
  'use strict';

  function neuron(canvas, readValues) {
    const context = canvas.getContext('2d');
    if (!context) return () => {};

    function draw() {
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!width || !height) return;
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      context.setTransform(canvas.width / 520, 0, 0, canvas.height / 234, 0, 0);
      context.textAlign = 'center';
      context.textBaseline = 'middle';

      const styles = getComputedStyle(canvas);
      const color = (name) => styles.getPropertyValue(`--${name}`).trim();
      const { inputs, weights, bias, sum, activation, output } = readValues();
      const format = Lab.format;

      function line(fromX, fromY, toX, toY, stroke) {
        context.strokeStyle = stroke;
        context.lineWidth = 1.4;
        context.beginPath();
        context.moveTo(fromX, fromY);
        context.lineTo(toX, toY);
        context.stroke();
      }

      function label(message, x, y, ink, size = 15) {
        context.font = `600 ${size}px ui-monospace, Consolas, monospace`;
        context.fillStyle = ink;
        context.fillText(message, x, y);
      }

      function node(x, y, radius, fill, stroke, symbol, value) {
        context.beginPath();
        context.arc(x, y, radius, 0, Math.PI * 2);
        context.fillStyle = fill;
        context.strokeStyle = stroke;
        context.lineWidth = 1.5;
        context.fill();
        context.stroke();
        label(symbol, x, y - 7, stroke, 17);
        label(value, x, y + 10, color('text'), 13);
      }

      // 先绘制连线，再绘制节点和权重标签，避免交叠影响读数。
      const rows = [54, 117, 180];
      for (const y of rows) line(89, y, 236, 117, color('blue'));
      line(272, 78, 272, 48, color('accent'));
      line(307, 117, 376, 117, color('accent'));
      line(426, 117, 446, 117, color('violet'));
      for (const [index, y] of rows.entries()) {
        node(65, y, 25, color('blue-soft'), color('blue'), ['x₁', 'x₂', 'x₃'][index], format(inputs[index]));
        const labelY = [62, 106, 173][index];
        label(`× ${format(weights[index])}`, 148, labelY, color('blue'));
      }
      label(`b = ${format(bias)}`, 272, 32, color('accent'));
      node(272, 117, 36, color('accent-soft'), color('accent'), 'Σ', `z = ${format(sum)}`);
      node(401, 117, 26, color('violet-soft'), color('violet'), 'ƒ', activation);
      label('y', 473, 105, color('violet'), 18);
      label(format(output), 473, 126, color('text'), 14);
    }

    new ResizeObserver(draw).observe(canvas);
    document.addEventListener('lab-theme-change', draw);
    return draw;
  }

  Lab.drawNeuron = neuron;
})();
