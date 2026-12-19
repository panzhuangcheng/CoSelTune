# CoSelTune · ICLR 2027

**Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning**

Zhuangcheng Pan¹ · Xinyao Li¹ · Zhifei Liao¹ · Furan Liu² · Jingjing Li¹<br>
¹ 电子科技大学　² 成都信息工程大学

**[论文全文（PDF）](paper/CoSelTune_ICLR2027.pdf)** · [核心代码](coseltune/) · [快速上手](#快速上手) · [训练指南](docs/training.md) · [复现指南](docs/reproduction.md) · [论文引用](README.md#citation) · [English](README.md)

**即使只有预测答案的位置向前一层传递梯度，CoSelTune 仍能从完整的上下文中学习。**

![论文图 1。左图展示如何优先监督答案并跨轮次轮换目标，右图展示本层 K/V 适配器更新和跨层梯度传递的不同路径。](docs/method.svg)

- **[答案优先的监督分配与目标轮换](coseltune/selection.py)**　我们发现，在相同的反传预算下，优先监督答案就可能让两种词元选择方法的排名反转。CoSelTune 优先保留全部答案预测，覆盖完整后缀后再用剩余名额从前缀中均匀采样。若答案超出预算，每轮都保留对首个词元和结束符（EOS）的预测，并分组轮换中间的目标，逐轮覆盖整个答案。

- **[非对称反向传播](coseltune/adapters.py)**　只有选中的位置跨层传递状态梯度。它们通过注意力读取的每个位置，仍能为本层键和值（K/V）适配器提供梯度。为降低计算和显存开销，CoSelTune 在反传时分别扫描前缀和后缀查询，用低秩因子压缩前缀投影输入，并分块执行前缀的前馈网络（FFN）。

## 快速上手

使用 Python 3.11 或更高版本，在随机初始化的小模型上完成一次训练更新。

```bash
git clone https://github.com/panzhuangcheng/CoSelTune.git
cd CoSelTune
python -m pip install -e ".[train]"
python -m examples.smoke
```

核心实现见[损失计算](coseltune/model.py)和[注意力反向传播](coseltune/attention.py)。
