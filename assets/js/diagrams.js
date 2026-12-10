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

  function network(canvas, readNetwork) {
    const context = canvas.getContext('2d');
    if (!context) return () => {};

    function draw() {
      const { layers, active } = readNetwork();
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (layers.length < 2 || !width || !height) return;
      const density = window.devicePixelRatio || 1;
      const pixelWidth = Math.round(width * density);
      const pixelHeight = Math.round(height * density);
      if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
      if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
      context.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);
      context.clearRect(0, 0, width, height);

      const styles = getComputedStyle(canvas);
      const color = (name) => styles.getPropertyValue(`--${name}`).trim();
      const gap = (width - 92) / (layers.length - 1);
      const center = (height + 2) / 2;
      const columns = layers.map((layer, index) => {
        const abbreviated = layer.width > 8;
        const count = abbreviated ? 7 : layer.width;
        return {
          ...layer, x: 46 + index * gap, abbreviated,
          ys: Array.from({ length: count }, (_, item) => center + (item - (count - 1) / 2) * 25)
            .filter((_, item) => !abbreviated || item !== 3),
        };
      });

      // 大层只画代表性节点，参数总数由真实宽度计算。
      function connections(highlight) {
        context.strokeStyle = color(highlight ? 'accent' : 'muted');
        context.lineWidth = highlight ? 1.5 : 1;
        context.globalAlpha = highlight ? 0.64 : 0.29;
        context.beginPath();
        columns.forEach((right, index) => {
          const selected = index === active?.layer && active?.type === 'linear';
          if (index === 0 || selected !== highlight) return;
          const left = columns[index - 1];
          for (const y1 of left.ys) {
            for (const y2 of right.ys) {
              context.moveTo(left.x, y1);
              context.lineTo(right.x, y2);
            }
          }
        });
        context.stroke();
      }
      connections(false);
      if (active?.type === 'linear') connections(true);
      context.globalAlpha = 1;
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      for (const [index, { x, ys, ink, title, width: units, abbreviated }] of columns.entries()) {
        const selected = index === active?.layer;
        context.fillStyle = color(selected ? 'accent' : 'text');
        context.font = '600 14px system-ui, sans-serif';
        context.fillText(title, x, 21);
        context.fillStyle = color(ink);
        context.font = '13px ui-monospace, Consolas, monospace';
        context.fillText(String(units), x, height - 18);
        if (abbreviated) context.fillText('⋮', x, center);
        context.strokeStyle = color(ink);
        context.fillStyle = color(`${ink}-soft`);
        context.lineWidth = selected ? 2.6 : 1.5;
        for (const y of ys) {
          context.beginPath();
          context.arc(x, y, 7.5, 0, Math.PI * 2);
          context.fill();
          context.stroke();
        }
      }
    }

    new ResizeObserver(draw).observe(canvas);
    document.addEventListener('lab-theme-change', draw);
    return draw;
  }

  Lab.drawNeuron = neuron;
  Lab.drawNetwork = network;
})();
