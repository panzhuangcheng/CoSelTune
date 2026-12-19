# CoSelTune

**CoSelTune: Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning**<br>
ICLR 2027

Zhuangcheng Pan¹ · Xinyao Li¹ · Zhifei Liao¹ · Furan Liu² · Jingjing Li¹

¹ 电子科技大学　² 成都信息工程大学

[English](README.md) · [核心实现](coseltune/) · [实验与复现](docs/reproduction.md) · [论文引用](README.md#citation)

CoSelTune 在前向传播时读取整个输入，在反向传播时只让选中的位置向前一层传递梯度。预算优先分配给预测答案的位置，剩余名额从文档前缀中均匀抽取。未选位置的键和值仍能通过注意力更新本层的 LoRA 参数。

如果一轮放不下整个答案，每轮都保留预测首个答案词元和 EOS 的位置，再分组轮换中间的预测目标。下图中每轮只有 6 个名额，两轮就能覆盖全部 10 个目标。

![两轮覆盖十个答案目标](docs/rotation.svg)

## 快速验证

在仓库根目录运行，使用 Python 3.11 或更高版本。第一条命令只需 Python 标准库。

```bash
python -m reproduce.coverage --replay
python -m pip install -e ".[train,stats]"
python -m examples.smoke
python -m examples.smoke --family llama
python -m reproduce.paired
python -m unittest discover -s tests -v
```

覆盖率复算使用 2,048 条 OpenCode 样本的长度和标识。10% 预算下，首轮覆盖 42.01%，第三轮还剩 14 个目标，第四轮覆盖全部 5,113,618 个目标。配对检验从数值差和样本计数复算 43 组比较。两个小模型示例都使用随机权重，可加 `--device cuda` 测试 GPU。

## 核心代码

| 入口 | 用途 |
| --- | --- |
| [selection.py](coseltune/selection.py) | 按答案优先原则分配预算，固定首尾预测位置并轮换内部目标 |
| [model.py](coseltune/model.py) | 从 `coseltune_loss` 阅读完整前向、选中状态重计算和损失计算 |
| [adapters.py](coseltune/adapters.py) | 从 `_LocalKV.backward` 查看本层参数梯度和跨层状态梯度如何分开计算 |
| [attention.py](coseltune/attention.py) | 按真实因果位置分块计算注意力梯度，分别处理前缀和后缀查询 |

[主结果表](README.md#paper-results)中的训练时间、显存和迁移分数来自论文原始实验。本仓库提供可移植实现，随附测试使用小模型和归档统计量。
