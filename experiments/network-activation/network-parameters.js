(() => {
  'use strict';

  const { shapeTuple } = Lab;
  const byId = (id) => document.getElementById(id);
  const write = (id, value) => { byId(id).textContent = value; };
  const tree = byId('parameter-tree');
  const method = byId('parameter-method');
  const statePanel = byId('parameter-state-panel');
  const stateRows = byId('parameter-state-rows');
  let parameters = [];
  let selectedKey;

  const methods = {
    attribute: {
      type: 'Parameter',
      note: '通过属性访问一个已注册的参数对象。例如 model.linear1.weight 是线性层的权重张量。',
    },
    parameters: {
      type: 'Iterator[Parameter] · generator',
      note: '每次产出一个 Parameter。此处的输出按遍历顺序显示形状与元素数量。',
      code: '# 依次查看模型中的 Parameter\nparameters = model.parameters()\nprint(type(parameters).__name__)\nfor param in parameters:\n    print(type(param).__name__, tuple(param.shape),\n          param.numel(), param.requires_grad)',
    },
    named: {
      type: 'Iterator[tuple[str, Parameter]] · generator',
      note: '每次产出 (名称, Parameter) 二元组。名称反映参数在模型中的注册路径。',
      code: '# 每次迭代得到名称和 Parameter\nnamed = model.named_parameters()\nprint(type(named).__name__)\nfor item in named:\n    name, param = item\n    print(type(item).__name__, name, type(param).__name__,\n          tuple(param.shape), param.numel(), param.requires_grad)',
    },
    state: {
      type: 'OrderedDict[str, Tensor]',
      note: '用键查找张量值。默认返回脱离梯度跟踪的 Tensor，参数和持久化缓冲区都可以出现在字典里。',
      code: '# 默认 keep_vars=False，按键读取状态张量\nstate = model.state_dict()\nprint(type(state).__name__)\nfor key, value in state.items():\n    print(key, type(value).__name__, tuple(value.shape),\n          value.numel(), value.requires_grad)',
    },
  };

  const scalarCount = ({ shape }) => shape.reduce((product, dimension) => product * dimension, 1);
  const list = (values) => `[${values.join(', ')}]`;
  const tensorValues = ({ values, shape }) => shape.length === 2 ? `[${values.map(list).join(',\n ')}]` : list(values);

  function parameterButton(parameter, label, fromState = false) {
    const button = document.createElement('button');
    const name = document.createElement('code');
    button.type = 'button';
    button.className = fromState ? 'button parameter-key' : 'button parameter-leaf';
    button.dataset.parameterKey = parameter.key;
    name.textContent = label;
    button.append(name);
    if (!fromState) {
      const shape = document.createElement('span');
      shape.className = 'hint mono';
      shape.textContent = shapeTuple(parameter.shape);
      button.append(shape);
    }
    button.addEventListener('click', () => {
      selectedKey = parameter.key;
      renderSelection();
      if (fromState) byId('parameter-detail').scrollIntoView({ block: 'nearest' });
    });
    return button;
  }

  function renderTree() {
    const closed = new Set([...tree.querySelectorAll('details')].filter((group) => !group.open).map((group) => group.dataset.owner));
    const groups = new Map();
    const fragment = document.createDocumentFragment();
    for (const parameter of parameters) {
      const leaf = document.createElement('li');
      leaf.append(parameterButton(parameter, parameter.member));
      if (!parameter.owner) {
        fragment.append(leaf);
        continue;
      }
      if (!groups.has(parameter.owner)) {
        const branch = document.createElement('li');
        const details = document.createElement('details');
        const summary = document.createElement('summary');
        const children = document.createElement('ul');
        details.dataset.owner = parameter.owner;
        details.open = !closed.has(parameter.owner);
        summary.textContent = parameter.owner;
        details.append(summary, children);
        branch.append(details);
        fragment.append(branch);
        groups.set(parameter.owner, children);
      }
      groups.get(parameter.owner).append(leaf);
    }
    tree.replaceChildren(fragment);
  }

  function renderStateRows() {
    const rows = parameters.map((parameter) => {
      const row = document.createElement('tr');
      const key = document.createElement('th');
      const flat = parameter.values.flat();
      const preview = flat.slice(0, 4).join(', ');
      key.scope = 'row';
      key.append(parameterButton(parameter, parameter.key, true));
      row.append(key);
      row.insertCell().textContent = `Tensor · ${shapeTuple(parameter.shape)} · [${preview}${flat.length > 4 ? ', …' : ''}]`;
      return row;
    });
    stateRows.replaceChildren(...rows);
  }

  function renderExample(mode, selected) {
    if (mode === 'attribute') {
      write('parameter-example-code', `# 直接读取这个 Parameter\nparam = model.${selected.key}\nprint(type(param).__name__, tuple(param.shape),\n      param.numel(), param.requires_grad)\nprint(param)`);
      write('parameter-example-output', `Parameter ${shapeTuple(selected.shape)} ${scalarCount(selected)} True\nParameter containing:\ntensor(${tensorValues(selected)}, dtype=torch.float64,\n       requires_grad=True)`);
      return;
    }
    const state = mode === 'state';
    const entries = parameters.map((parameter) => {
      const details = `${shapeTuple(parameter.shape)} ${scalarCount(parameter)}`;
      if (state) return `${parameter.key} Tensor ${details} False`;
      if (mode === 'named') return `tuple ${parameter.key} Parameter ${details} True`;
      return `Parameter ${details} True`;
    });
    write('parameter-example-code', methods[mode].code);
    write('parameter-example-output', [state ? 'OrderedDict' : 'generator', ...entries].join('\n'));
  }

  function renderSelection() {
    const selected = parameters.find(({ key }) => key === selectedKey);
    const mode = method.value;
    const detached = mode === 'state';
    write('parameter-return-type', methods[mode].type);
    write('parameter-return-note', methods[mode].note);
    statePanel.hidden = !detached;
    write('parameter-selected-key', selected.key);
    write('parameter-selected-type', detached ? 'Tensor' : 'Parameter');
    write('parameter-selected-shape', shapeTuple(selected.shape));
    write('parameter-selected-count', scalarCount(selected));
    write('parameter-selected-grad', detached ? 'False' : 'True');
    write('parameter-selected-values', tensorValues(selected));
    for (const container of [tree, stateRows]) {
      for (const button of container.querySelectorAll('[data-parameter-key]')) {
        const active = button.dataset.parameterKey === selectedKey;
        button.setAttribute('aria-pressed', String(active));
        button.closest('tr')?.classList.toggle('is-selected', active);
      }
    }
    renderExample(mode, selected);
  }

  function update(items, counts) {
    parameters = items;
    if (!items.some(({ key }) => key === selectedKey)) selectedKey = items[0].key;
    write('parameter-tensor-count', counts.tensors);
    write('parameter-weight-count', counts.weight);
    write('parameter-bias-count', counts.bias);
    write('parameter-scalar-count', counts.total);
    renderTree();
    renderStateRows();
    renderSelection();
  }

  method.addEventListener('input', renderSelection);
  byId('parameter-reset').addEventListener('click', () => {
    method.value = 'attribute';
    selectedKey = parameters[0].key;
    for (const group of tree.querySelectorAll('details')) group.open = true;
    renderSelection();
  });
  Lab.parameterViewer = { update };
})();
