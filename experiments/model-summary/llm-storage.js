(() => {
  'use strict';

  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const form = byId('llm-controls');
  const fields = form.elements;
  const integer = new Intl.NumberFormat('zh-CN');
  const countUnits = { raw: 1n, b: 10n ** 9n, t: 10n ** 12n };
  const sizes = { gb: 10n ** 9n, gib: 2n ** 30n };
  const labels = { gb: 'GB', gib: 'GiB' };
  const precisions = {
    fp32: { name: 'FP32', halves: 8n }, fp16: { name: 'FP16', halves: 4n }, bf16: { name: 'BF16', halves: 4n },
    int8: { name: 'INT8', halves: 2n }, int4: { name: '4-bit', halves: 1n },
  };
  let count = 7n * countUnits.b;
  let capacity = { numerator: 24n, denominator: 1n, unit: 'gb' };

  function parseDecimal(text) {
    const match = /^(\d+|\d{1,3}(?:,\d{3})+)(?:\.(\d*))?$/.exec(text.trim().replace(/^\./, '0.'));
    if (!match) return null;
    const fraction = match[2] ?? '';
    return { numerator: BigInt(match[1].replaceAll(',', '') + fraction), denominator: 10n ** BigInt(fraction.length) };
  }

  function decimal(numerator, denominator) {
    const scale = 1_000_000n;
    const rounded = (numerator * scale + denominator / 2n) / denominator;
    if (rounded === 0n && numerator > 0n) return '< 0.000001';
    const whole = integer.format(rounded / scale);
    const fraction = String(rounded % scale).padStart(6, '0').replace(/0+$/, '');
    return whole + (fraction ? `.${fraction}` : '');
  }

  // 以半字节为最小计算单位，奇数个 4-bit 参数的理想大小也能精确表示。
  const byteCount = (halves) => `${integer.format(halves / 2n)}${halves % 2n ? '.5' : ''}`;
  const asUnit = (halves, unit) => decimal(halves, 2n * sizes[unit]);

  function chineseCount(amount) {
    const units = [[10n ** 12n, '万亿'], [10n ** 8n, '亿'], [10n ** 4n, '万']];
    const unit = units.find(([base]) => amount >= base);
    return unit ? `${decimal(amount, unit[0])} ${unit[1]}` : `${integer.format(amount)} 个`;
  }

  function setValidity(field, error, valid) {
    field.setAttribute('aria-invalid', String(!valid));
    byId(error).hidden = valid;
  }

  function readInputs() {
    const rawCount = parseDecimal(fields.count.value);
    const scaled = rawCount && rawCount.numerator * countUnits[fields.countUnit.value];
    const validCount = rawCount !== null && scaled % rawCount.denominator === 0n;
    if (validCount) count = scaled / rawCount.denominator;
    setValidity(fields.count, 'llm-count-error', validCount);

    const rawCapacity = parseDecimal(fields.capacity.value);
    if (rawCapacity) capacity = { ...rawCapacity, unit: fields.capacityUnit.value };
    setValidity(fields.capacity, 'llm-capacity-error', rawCapacity !== null);
  }

  function comparison(halves) {
    const { numerator, denominator, unit } = capacity;
    // 容量比较使用原始比例，不使用页面四舍五入后的 GB/GiB 数值。
    const divisor = 2n * sizes[unit];
    const difference = numerator * divisor - halves * denominator;
    const magnitude = difference < 0n ? -difference : difference;
    const delta = decimal(magnitude, divisor * denominator);
    write('llm-fit', difference > 0n ? '权重低于容量' : difference < 0n ? '权重超过容量' : '权重等于容量');
    const extra = difference === 0n ? '' : ` · ${difference > 0n ? '理论余量' : '理论缺口'} ${delta} ${labels[unit]}`;
    write('llm-capacity-detail', `指定容量 ${decimal(numerator, denominator)} ${labels[unit]}${extra}。比较仅计算权重字节数。`);
  }

  function precisionRows(selected) {
    const rows = Object.entries(precisions).map(([key, precision]) => {
      const row = document.createElement('tr');
      const label = document.createElement('th');
      label.scope = 'row';
      label.textContent = precision.name;
      row.append(label);
      const halves = count * precision.halves;
      for (const value of [byteCount(precision.halves), asUnit(halves, 'gb'), asUnit(halves, 'gib')]) row.insertCell().textContent = value;
      const scale = document.createElement('span');
      const fill = document.createElement('span');
      const relative = count === 0n ? 0 : Number(precision.halves) * 12.5;
      scale.className = 'probability-rail llm-scale';
      scale.setAttribute('aria-label', `FP32 权重大小的 ${relative}%`);
      scale.setAttribute('role', 'img');
      fill.className = 'probability-fill';
      fill.style.width = `${relative}%`;
      scale.append(fill);
      row.insertCell().append(scale);
      row.classList.toggle('is-selected', key === selected);
      return row;
    });
    byId('llm-precision-rows').replaceChildren(...rows);
  }

  function render() {
    readInputs();
    const selected = fields.precision.value;
    const precision = precisions[selected];
    const halves = count * precision.halves;
    write('llm-selected-precision', `${precision.name} · ${byteCount(precision.halves)} 字节/参数`);
    write('llm-count-exact', integer.format(count));
    write('llm-count-chinese', chineseCount(count));
    write('llm-bytes', `${byteCount(halves)} 字节`);
    write('llm-gb', `${asUnit(halves, 'gb')} GB`);
    write('llm-gib', `${asUnit(halves, 'gib')} GiB`);
    write('llm-storage-formula', `${integer.format(count)} × ${byteCount(precision.halves)} 字节/参数 = ${byteCount(halves)} 字节`);
    comparison(halves);
    precisionRows(selected);
  }

  for (const button of byId('llm-count-presets').querySelectorAll('button')) {
    button.addEventListener('click', () => {
      fields.count.value = button.dataset.count;
      fields.countUnit.value = button.dataset.unit ?? 'b';
      render();
    });
  }
  for (const value of [8, 12, 16, 24, 32, 48, 80, 96]) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'button';
    button.textContent = `${value} GB`;
    button.addEventListener('click', () => {
      fields.capacity.value = value;
      fields.capacityUnit.value = 'gb';
      render();
    });
    byId('llm-capacity-presets').append(button);
  }
  Lab.bindControls(form, render);
})();
