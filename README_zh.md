# CoSelTune · ICLR 2027

**Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning**

Zhuangcheng Pan¹ · Xinyao Li¹ · Zhifei Liao¹ · Furan Liu² · Jingjing Li¹<br>
¹ 电子科技大学　² 成都信息工程大学

[English](README.md) · [核心代码](coseltune/) · [快速上手](#快速上手) · [训练指南](docs/training.md) · [复现指南](docs/reproduction.md) · [论文引用](README.md#citation)

**即使只有预测答案的位置向前一层传递梯度，CoSelTune 仍能从完整的上下文中学习。**

![论文图 1。左图展示如何优先监督答案并跨轮次轮换目标，右图展示本层 K/V 适配器更新和跨层梯度传递的不同路径。](docs/method.svg)

**[监督分配](coseltune/selection.py)**　我们发现，在相同的反传预算下，优先监督答案就可能让两种词元选择方法的排名反转。CoSelTune 优先覆盖完整答案。如果一轮覆盖不完，就每轮保留首个词元和结束符的预测，分组轮换中间的目标。

**[非对称反向传播](coseltune/adapters.py)**　只有选中的位置跨层传递梯度。它们通过注意力读取的每个位置，都能参与本层键和值（K/V）适配器的更新。

## 快速上手

使用 Python 3.11 或更高版本，在随机初始化的小模型上完成一次训练更新。

```bash
git clone https://github.com/panzhuangcheng/CoSelTune.git
cd CoSelTune
python -m pip install -e ".[train]"
python -m examples.smoke
```

核心实现见[损失计算](coseltune/model.py)和[注意力反向传播](coseltune/attention.py)。
