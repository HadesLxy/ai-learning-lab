(() => {
  'use strict';

  const { shapeTuple } = Lab;
  const { moduleRegistration, registeredParameters, parameterCounts } = Lab.networkModel;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const indexSelect = byId('sequential-index');
  const containerSelect = byId('sequential-container');
  const topologySelect = byId('sequential-topology');
  const moduleRows = byId('sequential-module-rows');
  let steps = [];
  let tensorCount = 0;

  const containers = {
    list: {
      note: '普通 list 的元素不会随父模型注册。仍可手动遍历执行，迁移设备时也要手动处理列表中的模块。',
      code: 'self.layers = [nn.Linear(3, 4), nn.Tanh()]\n# 在父模型的 forward 中自行遍历\nfor layer in self.layers:\n    x = layer(x)',
    },
    modulelist: {
      note: 'ModuleList 注册所有子模块。父模型可以收集参数、生成状态字典及迁移设备，由父模型的 forward 定义调用顺序。',
      code: 'self.layers = nn.ModuleList([nn.Linear(3, 4), nn.Tanh()])\n# 在父模型的 forward 中自行遍历\nfor layer in self.layers:\n    x = layer(x)',
    },
    sequential: {
      note: 'Sequential 注册所有子模块，并自带按顺序执行的 forward。父模型会递归收集参数并迁移设备。',
      code: 'self.layers = nn.Sequential(nn.Linear(3, 4), nn.Tanh())\n# 在父模型的 forward 中调用容器\nx = self.layers(x)',
    },
  };

  const topologies = {
    chain: ['x → A → B → y', '顺序结构把 A 的输出直接送入 B，适合直接用 Sequential 串接。'],
    branch: ['    ┌→ A ─┐\nx ──┤     ├→ 合并 → y\n    └→ B ─┘', '分支结构把同一个 x 送入 A 和 B，再合并两个结果。通常用自定义 forward 表达分流与合并。'],
    skip: ['x ──→ A ──→ ⊕ → y\n└───────────↑', '跳跃连接保留输入 x，在后面与 A(x) 相加。自定义 forward 可以显式保留并使用 x。'],
    loop: ['x → A ─┬→ y\n    ↑  │\n    └──┘', '循环结构可把 A 的输出重新送给同一个 A。自定义 forward 可以表达重复次数或停止条件。'],
  };

  function renderIndex() {
    const index = Number(indexSelect.value);
    const position = index < 0 ? steps.length + index : index;
    write('sequential-index-result', `model[${index}] 与 model._modules["${position}"] 指向同一个 ${steps[position].code}`);
  }

  function renderContainer() {
    const mode = containerSelect.value;
    const registered = mode !== 'list';
    const { note, code } = containers[mode];
    write('sequential-container-params', registered ? tensorCount : 0);
    write('sequential-container-state', registered ? tensorCount : 0);
    write('sequential-container-device', registered ? '递归迁移' : '需手动迁移');
    write('sequential-container-note', note);
    write('sequential-container-code', code);
  }

  function renderTopology() {
    const [graph, note] = topologies[topologySelect.value];
    write('sequential-topology-graph', graph);
    write('sequential-topology-note', note);
  }

  function update(nextSteps, leading, onStep) {
    steps = nextSteps;
    const previous = indexSelect.value;
    indexSelect.replaceChildren(...steps.map((step, index) => new Option(`${index} · ${step.code}`, index)), new Option('-1 · 最后一个模块', '-1'));
    if ([...indexSelect.options].some((option) => option.value === previous)) indexSelect.value = previous;
    renderIndex();
    moduleRows.replaceChildren(...steps.map((step, index) => {
      const { key, access } = moduleRegistration(step, index, 'sequential');
      const row = document.createElement('tr');
      const entry = document.createElement('th');
      const link = document.createElement('a');
      entry.scope = 'row';
      link.href = '#network-step-panel';
      link.textContent = JSON.stringify(key);
      link.setAttribute('aria-label', `执行步骤 ${index + 1} · ${access} · ${step.code}`);
      link.addEventListener('click', () => onStep(index));
      entry.append(link);
      row.append(entry);
      const values = [step.code, step.code.slice(3, step.code.indexOf('(')), step.name,
        shapeTuple([...leading, step.input]), shapeTuple([...leading, step.output]), step.parameters];
      for (const value of values) row.insertCell().textContent = value;
      return row;
    }));

    // 两个注册表来自相同的子模块序列，只改变路径前缀。
    const custom = registeredParameters(steps, 'module');
    const sequential = registeredParameters(steps, 'module', 'sequential');
    const counts = parameterCounts(sequential);
    tensorCount = counts.tensors;
    write('sequential-tensors', tensorCount);
    write('sequential-scalars', counts.total);
    write('sequential-trainable', counts.total);
    byId('sequential-key-rows').replaceChildren(...custom.map(({ key, shape }, index) => {
      const row = document.createElement('tr');
      for (const value of [key, sequential[index].key, shapeTuple(shape)]) row.insertCell().textContent = value;
      return row;
    }));
    renderContainer();
  }

  function highlight(index) {
    for (const [position, row] of [...moduleRows.rows].entries()) {
      row.classList.toggle('is-selected', position === index);
      if (position === index) row.setAttribute('aria-current', 'step');
      else row.removeAttribute('aria-current');
    }
  }

  function reset() {
    containerSelect.value = 'list';
    topologySelect.value = 'chain';
    if (indexSelect.options.length) indexSelect.selectedIndex = 0;
    renderTopology();
  }

  indexSelect.addEventListener('change', renderIndex);
  containerSelect.addEventListener('change', renderContainer);
  topologySelect.addEventListener('change', renderTopology);
  renderTopology();
  Lab.containerLesson = { update, highlight, reset };
})();
