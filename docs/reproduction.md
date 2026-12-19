# Reproducing CoSelTune

[Overview](../README.md) · [Selector](../coseltune/selection.py) · [Training step](../examples/smoke.py) · [Local training](training.md)

## Paper results

Qwen3-14B-Base, BF16, RTX PRO 6000. CoSelTune uses a 10% backward budget. Full LoRA uses gradient checkpointing. Each score belongs to its own transfer suite.

| Training corpus | Transfer metric | Full LoRA | CoSelTune | Full LoRA time | CoSelTune time |
| --- | --- | ---: | ---: | ---: | ---: |
| GovReport | Five-task mean | 45.54 | 44.76 | 12.21 h | 5.53 h |
| OpenCode | Three-task macro F1 | 35.77 | 41.82 | 11.20 h | 7.65 h |
| LongAlpaca | Five-task mean | 38.64 | 38.97 | 2,262 s | 1,521 s |

GovReport and OpenCode times cover 256 updates after warm-up. LongAlpaca scores average three seeds and times include warm-up for the reference seed. At 64K tokens, CoSelTune used **59.59 GiB** and **58.37 s/step** on LongAlpaca. Checkpointed Full LoRA used 72.17 GiB and 79.88 s/step. On GovReport, checkpointed Full LoRA used less peak memory (38.72 vs. 41.99 GiB).

See Tables 1, 2 and 4 of the [paper (PDF)](../paper/CoSelTune_ICLR2027.pdf).

The [released selector](../coseltune/selection.py) samples prefix positions uniformly. Appendix H describes the optional BM25 variant and its effect on attention scans. Table 20 compares prefix selectors on LongAlpaca at the reference seed (961800) and excludes warm-up from total time. The BM25 implementation is outside the scope of this code release.

## Checks without training

Run these commands at the repository root. The first two need only Python 3.11+. The paired analysis requires NumPy, tested with 2.5.3.

```bash
python -m reproduce.coverage
python -m reproduce.coverage --replay
python -m pip install -e ".[stats]"
python -m reproduce.paired --out outputs/paired.csv
```

The coverage audit uses [OpenCode metadata](../reproduce/data/opencode.csv) and excludes warm-up and validation rows. Each target is counted within its example, including EOS. The analytical calculation uses Proposition 1 for anchored rotation and the independent-draw expectation for random selection. Replay calls the training selector for each example and pass and checks both cumulative totals and exposure frequencies.

| Pass | Unique supervised targets | Coverage |
| ---: | ---: | ---: |
| 1 | 2,148,457 | 42.0144% |
| 2 | 4,292,818 | 83.9487% |
| 3 | 5,113,604 | 99.9997% |
| 4 | 5,113,618 | 100.0000% |

The [paired analysis](../reproduce/paired.py) reads [numeric arrays](../reproduce/data/paired_input.npz) with object loading disabled. It compares every field to the [reference CSV](../reproduce/data/paired_tests.csv) and optionally writes a new CSV. The output file must be new. The tests use 100,000 two-sided paired randomizations, 10,000 bootstrap replicates and Holm adjustment within each family. Intervals are pointwise and conditional on the trained checkpoints.

- **OpenCode transfer** uses 376 examples for the reported means. Inference uses the 248 with individual scores for every method, with 64 R2E-Gym, 128 CodeScout-Pro and 56 SWE-Next examples. Each task has equal weight. The remaining 128 examples have only aggregate results for some methods.
- **Validation CE** resamples 128 complete replies and weights by target count. Differences are control minus CoSelTune. Positive values indicate lower CE for CoSelTune.
- **CodeScout-Pro** compares continuation F1 at positions 33–128 after supplying 1 or 32 reference tokens. Opening accuracy contrasts vary the Q source, K/V source, update direction and norm.
- **LongAlpaca** uses the BF16 reference seed. Five transfer tasks with a total of 777 examples receive equal weight.

## Inspect the target schedule

![Rotation with six slots and ten targets](rotation.svg)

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

## Numerical checks

```bash
python -m pip install -e ".[train,stats]"
python -m unittest discover -s tests -v
python -m examples.smoke --family qwen3 --device cuda
```

The tests compare the tiled grouped-query backward pass to dense autograd, verify the local adapter and selected input derivatives, and compare the selected forward states to Transformers on tiny Qwen3 and Llama networks. At full budget with exact inputs, the adapter gradients match dense LoRA. Use CPU for the tests and a BF16-capable CUDA device for the last command.

## Scope and controls

The public PyTorch implementation follows Algorithm 1 with one unpadded example at a time. It uses the original rotation seeds, grouped-query backward operator and rank-4 Q/K/V LoRA initialization. Prefix K/V inputs use the CARE-LoRA approximation with ridge 1e-6. Suffix inputs remain exact. To inspect the controls, use `schedule="fixed"`, `"no_anchors"`, `"uniform"`, `"split"` or `"suffix_only"` in `select`. The split control spends one fifth of the budget on the prefix. In `coseltune_loss`, use `symmetric=True` to suppress local K/V updates at unselected positions, `compress=False` to keep exact inputs or `full_backward=True` to differentiate all states on the same retained targets.

The portable code uses a single causal forward attention call, checkpointed selected query and FFN computations, 1,024-token FFN blocks, and chunked vocabulary loss. The original measurements used separate forward regions, specialized kernels and a separate full-suffix fast path. Kernel choice, recomputation, peak memory and timing can differ. The CPU reference is intended for small numerical checks. No weights, raw training text, private run logs or evaluation generations are distributed.
