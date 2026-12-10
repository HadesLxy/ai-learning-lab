# AI Learning Lab

AI 交互式学习实验室，适合配合有道云笔记理解机器学习、深度学习、NLP 和大模型应用中的数学与算法。打开实验后，可以调整参数，对照示意图和公式观察计算结果。网站使用原生 HTML、CSS 和 JavaScript，直接在浏览器中运行，无需安装依赖。

## 已有实验

| 实验 | 可操作内容 |
| --- | --- |
| [人工神经元计算](./experiments/artificial-neuron/index.html) | 调整三个输入、权重和偏置，对比 ReLU、Sigmoid、Tanh 和恒等函数 |
| [全连接层张量形状转换](./experiments/linear-shapes/index.html) | 调整输入形状、输出特征数和偏置开关，观察形状与参数量 |
| [全连接层前向传播](./experiments/linear-matmul/index.html) | 编辑 `nn.Linear(2, 3)` 的输入、PyTorch 权重和偏置，逐项查看矩阵乘法，并切换单条、批量、三维张量 |
| [激活函数](./experiments/activation-functions/index.html) | 对应深度学习笔记第 3.1～3.27 节。包含激活函数及导数、梯度连乘、Softmax、ReLU 变体、ELU、SiLU、GELU 和 Softplus 的交互对比及 PyTorch API |
| [神经网络结构与激活函数选择](./experiments/network-activation/index.html) | 对应第 3.28～3.31 节、第 4.1～4.20 节及第 4.35～4.50 节。分步计算前向输出并查看状态字典，在[顺序模型实验](./experiments/network-activation/index.html#network-sequential)比较容器，在[模型保存与加载实验](./experiments/network-activation/index.html#network-checkpoint)验证参数恢复、兼容性和预测输入 |
| [神经网络 Summary](./experiments/model-summary/index.html#model-summary) 与 [大模型权重显存估算](./experiments/model-summary/index.html#llm-memory) | 对应第 4.21～4.27 节。逐层统计模型参数，对照经典 `torchsummary` 和按数据类型估算的空间，并用 GB、GiB 比较大模型权重和容量 |

## 目录结构

```text
ai-learning-lab/
├── index.html                         # 首页和实验目录
├── assets/
│   ├── css/styles.css                 # 主题、布局和公共组件
│   └── js/
│       ├── lab.js                     # 主题、控件绑定和计算辅助函数
│       ├── activations.js             # 激活函数、导数和 Softmax
│       ├── plots.js                   # 自适应画布坐标图
│       ├── diagrams.js                # 神经元示意图绘制
│       └── home.js                    # 首页分类和示意图
├── experiments/
│   ├── artificial-neuron/             # 独立页面和 neuron.js
│   ├── linear-shapes/                 # 独立页面和 shapes.js
│   ├── linear-matmul/                 # 独立页面和 matmul.js
│   ├── activation-functions/         # 激活函数与 Softmax 专题
│   ├── network-activation/           # 自定义模型、前向传播与输出选择
│   └── model-summary/                # 神经网络 Summary 与大模型显存估算
├── .nojekyll                          # 按原样发布静态文件
└── AGENTS.md                          # 实验开发和验证规范
```

## 本地运行

直接用浏览器打开根目录的 `index.html`。也可以从仓库根目录启动本地静态服务器。

```sh
python -m http.server 8000 --bind 127.0.0.1
```

然后访问 [本地实验室](http://127.0.0.1:8000/)。浏览器会保存手动选择的主题，首次打开时跟随系统设置。

## GitHub Pages 部署

1. 将项目文件提交并推送到 GitHub 仓库的 `main` 分支。
2. 在仓库的 **Settings → Pages → Build and deployment** 中，选择 **Deploy from a branch**。
3. 选择 `main` 和 `/(root)`，保存后等待 Pages 发布。站点地址会显示在 Pages 设置中。
4. 打开发布地址，依次从首页进入实验，并测试实验间的导航。各实验有独立地址，可以直接贴在有道云笔记中。

部署配置参见 [GitHub Pages 发布源文档](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)。

## 新增实验

1. 阅读 [AGENTS.md](./AGENTS.md)。在 `experiments/` 下用稳定的英文目录名创建 `index.html` 和实验脚本。
2. 从已有实验复用页眉、面包屑、参数面板、结果区和公式区。通过相对路径加载 `styles.css` 与 `lab.js`。
3. 在首页 `#experiment-grid` 中添加链接卡片，令卡片的 `data-experiment` 匹配分类按钮的 `data-category`。分类计数在切换时自动更新，更新默认分类的卡片时也同步修改首页初始计数。
4. 用可手算的样例核对数值和形状，再检查参数变更、恢复默认值、键盘操作、手机布局以及子路径下的导航。

全连接层的形状、存储布局与公式参见 [PyTorch `nn.Linear` 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)。
