# CoSelTune

**CoSelTune: Co-Designing Token Selection and Backward Computation for Efficient Long-Context Fine-Tuning**<br>
International Conference on Learning Representations **(ICLR 2027)**

Zhuangcheng Pan¹ · Xinyao Li¹ · Zhifei Liao¹ · Furan Liu² · Jingjing Li¹

¹ University of Electronic Science and Technology of China<br>
² Chengdu University of Information Technology

[Core implementation](coseltune/) · [Quick start](#quick-start) · [Paper results](#paper-results) · [Reproduction](docs/reproduction.md) · [Citation](#citation) · [中文](README_zh.md)

CoSelTune keeps the **entire sequence in the forward pass** and limits how many token states carry gradients between layers. It spends the backward budget on answer predictions first. Keys and values outside the selection can still update their local LoRA adapters through attention.

When a reply exceeds the budget, CoSelTune keeps the first prediction and the end-of-sequence (EOS) prediction on every pass. It rotates the remaining slots through groups of interior targets. In the example below, six slots cover all ten targets in two passes.

![Six slots cover ten answer targets over two passes by keeping two anchors and rotating four interior slots.](docs/rotation.svg)

## Quick start

Run from the repository root with Python 3.11 or newer. The selector and coverage audit use only the standard library.

```bash
git clone https://github.com/panzhuangcheng/CoSelTune.git
cd CoSelTune
python -m reproduce.coverage
```

Try the example in the figure. State `j` predicts `labels[j + 1]`. The last prompt token is the first suffix state.

```python
from coseltune import select

labels = [-100] * 50 + [1] * 9 + [2]  # 50 prompt tokens, 9 answer tokens, EOS
for epoch in range(2):
    mask = select(labels, prefix_length=49, example_id="demo", epoch=epoch)
    print(mask.targets)
# (49, 51, 52, 55, 57, 58)
# (49, 50, 53, 54, 56, 58)
```

For an optimizer step on a tiny, randomly initialized model, install PyTorch for your platform and the training dependencies. These examples run offline after installation.

```bash
python -m pip install -e ".[train,stats]"
python -m examples.smoke
python -m examples.smoke --family llama
python -m unittest discover -s tests -v
```

Use `--device cuda` for a BF16 GPU smoke test. See [the complete example](examples/smoke.py) for adapter setup, loss, clipping and the optimizer update.

## Where CoSelTune runs

| Paper component | Implementation | What to look for |
| --- | --- | --- |
| §3.1–3.2 · Answer-first selection | [`select`](coseltune/selection.py) | Split the budget, choose anchors and rotate the interior groups. |
| §3.3 · Asymmetric gradients | [`_LocalKV.backward`](coseltune/adapters.py) | Use all visible K/V rows for adapter gradients and selected rows for input gradients. |
| §3.4 · Attention | [`selected_attention_vjp`](coseltune/attention.py) | Reconstruct causal probabilities in tiles. Skip the prefix query scan when no prefix state survives. |
| §3.4 · Compression | [`_care`](coseltune/adapters.py) | Save low-rank prefix factors and exact suffix inputs. |
| Algorithm 1 · Forward and loss | [`coseltune_loss`](coseltune/model.py) | Combine the full forward pass, selected recomputation and retained next-token labels. |

## Paper results

Qwen3-14B-Base, BF16, RTX PRO 6000. CoSelTune uses a 10% backward budget. Full LoRA uses gradient checkpointing. Each score belongs to its own transfer suite.

| Training corpus | Transfer metric | Full LoRA | CoSelTune | Full LoRA time | CoSelTune time |
| --- | --- | ---: | ---: | ---: | ---: |
| GovReport | Five-task mean | 45.54 | 44.76 | 12.21 h | 5.53 h |
| OpenCode | Three-task macro F1 | 35.77 | 41.82 | 11.20 h | 7.65 h |
| LongAlpaca | Five-task mean | 38.64 | 38.97 | 2,262 s | 1,521 s |

GovReport and OpenCode times cover 256 updates after warm-up. LongAlpaca scores average three seeds and times include warm-up for the reference seed. At 64K tokens, CoSelTune used **59.59 GiB** and **58.37 s/step** on LongAlpaca. Checkpointed Full LoRA used 72.17 GiB and 79.88 s/step. On GovReport, checkpointed Full LoRA used less peak memory (38.72 vs. 41.99 GiB).

These measurements come from Tables 1, 2 and 4. This repository provides a portable implementation. The [reproduction guide](docs/reproduction.md) describes the execution differences and the checks you can run without training.

## Reproduce the paper analyses

```bash
python -m reproduce.coverage --replay
python -m reproduce.paired
```

The first command rebuilds all four passes for 2,048 OpenCode replies. Coverage grows from 2,148,457 targets to all 5,113,618. The second verifies 43 paired contrasts from numeric differences and counts with NumPy. Both work without model weights or dataset text.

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
