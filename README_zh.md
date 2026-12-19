# CoSelTune

**CoSelTune: Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning**<br>
已被 ICLR 2027 接收

Zhuangcheng Pan¹ · Xinyao Li¹ · Zhifei Liao¹ · Furan Liu² · Jingjing Li¹

¹ 电子科技大学　² 成都信息工程大学

[English](README.md) · [核心代码](coseltune/) · [训练指南](docs/training.md) · [复现指南](docs/reproduction.md) · [论文引用](README.md#citation)

**哪些位置应该获得监督？哪些梯度需要跨层传递？** CoSelTune 在前向传播时保留完整上下文，联合设计监督分配与反向传播。

**[监督分配](coseltune/selection.py)**　我们发现，在相同的反向计算预算下，为答案预留监督位置后，两种词元选择方法的排名甚至发生了反转。CoSelTune 优先监督答案。长回答一轮放不下时，每轮保留首个词元和结束符的预测，分组轮换中间的目标。

**[非对称反向传播](coseltune/adapters.py)**　一个位置即使不再向前一层传递梯度，仍能通过注意力帮助预测答案。CoSelTune 保留所有可见位置对本层 K/V 适配器的梯度贡献，只让选中的位置跨层传递状态梯度。

![左侧为答案监督的分组轮换，右侧为本层适配器梯度与跨层状态梯度的不同路径。](docs/method.svg)

## 快速上手

使用 Python 3.11 或更高版本，用随机初始化的小模型完成一次训练更新，无需下载预训练权重。

```bash
git clone https://github.com/panzhuangcheng/CoSelTune.git
cd CoSelTune
python -m pip install -e ".[train]"
python -m examples.smoke
```

从 [`coseltune_loss`](coseltune/model.py) 可以看到[监督分配](coseltune/selection.py)、[注意力计算](coseltune/attention.py)和[适配器梯度](coseltune/adapters.py)如何配合。论文结果、覆盖率复算和配对检验见[复现指南](docs/reproduction.md)。
