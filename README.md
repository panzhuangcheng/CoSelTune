# CoSelTune

**CoSelTune: Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning**<br>
Accepted at the International Conference on Learning Representations **(ICLR 2027)**

Zhuangcheng Pan¹ · Xinyao Li¹ · Zhifei Liao¹ · Furan Liu² · Jingjing Li¹

¹ University of Electronic Science and Technology of China<br>
² Chengdu University of Information Technology

[Core code](coseltune/) · [Quick start](#quick-start) · [Reproduction guide](docs/reproduction.md) · [Citation](#citation) · [中文](README_zh.md)

**Which tokens should the model learn to predict? Which gradients need to cross layers?** CoSelTune keeps the full forward context while using a limited backward budget for long-context fine-tuning.

**[Supervision allocation](coseltune/selection.py).** With the same budget, a model can keep learning from one fragment or gradually cover the whole answer. CoSelTune gives answer predictions priority. When a reply exceeds the budget, it keeps the first prediction and EOS, then rotates the interior targets across passes.

**[Asymmetric backpropagation](coseltune/adapters.py).** A token can help predict an answer even when its state gradient stops at the current layer. CoSelTune uses all visible keys and values to update local LoRA adapters. Only selected states pass gradients to earlier layers.

![CoSelTune rotates answer supervision and separates local adapter updates from cross-layer state gradients.](docs/method.svg)

## Quick start

Run a training step on a tiny, randomly initialized model with Python 3.11 or newer.

```bash
git clone https://github.com/panzhuangcheng/CoSelTune.git
cd CoSelTune
python -m pip install -e ".[train]"
python -m examples.smoke
```

Start with [`coseltune_loss`](coseltune/model.py) to see how [selection](coseltune/selection.py), [attention](coseltune/attention.py) and [adapter gradients](coseltune/adapters.py) fit together. The [reproduction guide](docs/reproduction.md) includes paper results, coverage checks and paired tests.

## Citation

```bibtex
@inproceedings{pan2027coseltune,
  title     = {{CoSelTune}: Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning},
  author    = {Pan, Zhuangcheng and Li, Xinyao and Liao, Zhifei and Liu, Furan and Li, Jingjing},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://github.com/panzhuangcheng/CoSelTune}
}
```
