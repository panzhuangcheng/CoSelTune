# CoSelTune · ICLR 2027

**Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning**

Zhuangcheng Pan¹ · Xinyao Li¹ · Zhifei Liao¹ · Furan Liu² · Jingjing Li¹<br>
¹ University of Electronic Science and Technology of China<br>
² Chengdu University of Information Technology

**[Paper (PDF)](paper/CoSelTune_ICLR2027.pdf)** · [Core code](coseltune/) · [Quick start](#quick-start) · [Training](docs/training.md) · [Reproduction](docs/reproduction.md) · [Citation](#citation) · [中文](README_zh.md)

**CoSelTune can spend its entire backward budget on answer predictions and still learn from the full context.**

![Figure 1 from the paper. Left, CoSelTune prioritizes answer predictions and rotates targets across passes. Right, local K/V updates and cross-layer gradients follow different paths.](docs/method.svg)

- **[Answer-first allocation and rotation](coseltune/selection.py).** At a fixed backward budget, prioritizing answer targets can reverse the ranking of token selectors. CoSelTune keeps all answer predictions when they fit and samples prefix positions uniformly with any slots left after covering the full suffix. If the answer exceeds the budget, each pass anchors the first answer prediction and EOS and rotates through the interior targets until all are covered.

- **[Asymmetric backpropagation](coseltune/adapters.py).** Only selected states pass gradients to earlier layers. Every position a selected query attends to can still contribute local gradients to the layer’s key and value adapters. CoSelTune reduces compute and memory costs through separate backward scans for prefix and suffix queries, low-rank compression of prefix projection inputs, and blockwise prefix FFNs.

## Quick start

Run one training step with Python 3.11+ and a tiny, randomly initialized model.

```bash
git clone https://github.com/panzhuangcheng/CoSelTune.git
cd CoSelTune
python -m pip install -e ".[train]"
python -m examples.smoke
```

Explore the [loss function](coseltune/model.py) and the [attention backward pass](coseltune/attention.py).

## Citation

```bibtex
@inproceedings{pan2027coseltune,
  title     = {{CoSelTune}: Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning},
  author    = {Pan, Zhuangcheng and Li, Xinyao and Liao, Zhifei and Liu, Furan and Li, Jingjing},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://github.com/panzhuangcheng/CoSelTune/blob/main/paper/CoSelTune_ICLR2027.pdf}
}
```
