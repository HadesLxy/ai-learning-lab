(() => {
  'use strict';

  const ticks = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 2, useGrouping: false });
  const tickLabel = (value) => ticks.format(value).replace('-', '−');

  function sampleCurve(fn, start, end, divisions = 240) {
    return Array.from({ length: divisions + 1 }, (_, index) => {
      const x = start + (end - start) * index / divisions;
      return [x, fn(x)];
    });
  }

  function plot(canvas) {
    const context = canvas.getContext('2d');
    if (!context) return () => {};
    let spec;

    function draw() {
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!spec || !width || !height) return;

      const ratio = window.devicePixelRatio || 1;
      const pixelWidth = Math.round(width * ratio);
      const pixelHeight = Math.round(height * ratio);
      if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
      if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
      context.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);
      context.clearRect(0, 0, width, height);

      const styles = getComputedStyle(canvas);
      const color = (name) => styles.getPropertyValue(`--${name}`).trim();
      const { x, y, series, markers = [], cursor, xName = 'x', yName, formatY = tickLabel } = spec;
      const left = spec.formatY ? 64 : 55;
      const right = width - 18;
      const top = 26;
      const bottom = height - 41;
      const px = (value) => left + (value - x[0]) / (x[1] - x[0]) * (right - left);
      const py = (value) => bottom - (value - y[0]) / (y[1] - y[0]) * (bottom - top);
      const axisTicks = (domain) => Array.from({ length: 5 }, (_, index) => domain[0] + index * (domain[1] - domain[0]) / 4);

      function line(x1, y1, x2, y2, ink) {
        context.strokeStyle = color(ink);
        context.beginPath();
        context.moveTo(x1, y1);
        context.lineTo(x2, y2);
        context.stroke();
      }

      context.lineWidth = 1;
      context.font = '12px ui-monospace, Consolas, monospace';
      context.fillStyle = color('muted');
      context.textBaseline = 'middle';
      context.textAlign = 'right';
      for (const value of spec.yTicks ?? axisTicks(y)) {
        line(left, py(value), right, py(value), 'grid');
        context.fillText(formatY(value), left - 7, py(value));
      }
      context.textAlign = 'center';
      for (const value of spec.xTicks ?? axisTicks(x)) {
        line(px(value), top, px(value), bottom, 'grid');
        context.fillText(tickLabel(value), px(value), bottom + 13);
      }
      line(left, top, left, bottom, 'border');
      line(left, bottom, right, bottom, 'border');
      if (y[0] < 0 && y[1] > 0) line(left, py(0), right, py(0), 'border');
      if (x[0] < 0 && x[1] > 0) line(px(0), top, px(0), bottom, 'border');
      context.textAlign = 'left';
      if (yName) context.fillText(yName, left, 13);
      context.textAlign = 'right';
      context.fillText(xName, right, height - 9);

      // 先裁剪绘图区，切线和曲线都不会覆盖轴标签。
      context.save();
      context.beginPath();
      context.rect(left, top, right - left, bottom - top);
      context.clip();
      if (cursor !== undefined) {
        context.setLineDash([3, 4]);
        line(px(cursor), top, px(cursor), bottom, 'muted');
      }
      if (spec.area?.points.length) {
        const { points, ink, baseline = 0 } = spec.area;
        context.save();
        context.fillStyle = color(ink);
        context.globalAlpha = 0.25;
        context.beginPath();
        context.moveTo(px(points[0][0]), py(baseline));
        for (const [vx, vy] of points) context.lineTo(px(vx), py(vy));
        context.lineTo(px(points.at(-1)[0]), py(baseline));
        context.closePath();
        context.fill();
        context.restore();
      }
      for (const { points, ink, dash = [], weight = 2 } of series) {
        context.setLineDash(dash);
        context.lineWidth = weight;
        context.strokeStyle = color(ink);
        context.beginPath();
        for (const [index, [vx, vy]] of points.entries()) {
          if (index === 0) context.moveTo(px(vx), py(vy));
          else context.lineTo(px(vx), py(vy));
        }
        context.stroke();
      }
      context.restore();
      context.lineWidth = 1.6;
      for (const { point: [vx, vy], ink, open = false, radius = 4 } of markers) {
        context.beginPath();
        context.arc(px(vx), py(vy), radius, 0, Math.PI * 2);
        context.fillStyle = color(open ? 'canvas' : ink);
        context.strokeStyle = color(open ? ink : 'canvas');
        context.fill();
        context.stroke();
      }
    }

    new ResizeObserver(draw).observe(canvas);
    document.addEventListener('lab-theme-change', draw);
    return (nextSpec) => {
      spec = nextSpec;
      draw();
    };
  }

  Lab.sampleCurve = sampleCurve;
  Lab.plot = plot;
})();
