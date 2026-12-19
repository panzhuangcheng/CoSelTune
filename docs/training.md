# Training CoSelTune

[Core loss](../coseltune/model.py) · [Trainer](../coseltune/train.py) · [Paper checks](reproduction.md)

Use a local dense Qwen3 or Llama causal LM in Transformers format with safetensors weights. The commands assume Linux and a BF16-capable CUDA GPU. Install the corresponding PyTorch build first. The trainer processes one unpadded sequence at a time and accumulates gradients to reach the effective batch size.

```bash
python -m pip install -e ".[train]"
python -m coseltune.train --help
```

## Prepare the paper cohorts

Download the model and dataset files separately from their providers. Follow their access and usage terms. All paths are local. Set `QWEN` to the Qwen3-14B-Base directory. For Llama experiments, set `LLAMA` to Llama-3.1-8B. Run from the repository root. Use a new output filename for each prepared dataset.

| Corpus | Local source | Selection |
| --- | --- | --- |
| [LongAlpaca](https://huggingface.co/datasets/Yukang/LongAlpaca-12k/tree/46dce924ed8786979556018e191c0f557d8f4aa2) | Original LongAlpaca-12k JSON array | [Ordered indices](../reproduce/data/longalpaca.csv) and token counts |
| [OpenCode](https://huggingface.co/datasets/nvidia/Nemotron-SFT-OpenCode-v1/tree/556d5237acff203f3e1a0be49428634c3606cda2) | Original `general/data.jsonl` and `agent_skills/data.jsonl` under one directory | [Byte offsets, record hashes and turns](../reproduce/data/opencode.csv) |
| [GovReport](https://huggingface.co/datasets/ccdv/govreport-summarization/tree/4e21184e01ae8017e2c036e180fe5e541fef60a0) | One directory containing the original train, validation and test Parquet shards | Deterministic Qwen filtering and [training IDs](../reproduce/data/govreport.txt) |

```bash
python -m reproduce.prepare longalpaca --qwen "$QWEN" \
  --source inputs/LongAlpaca-12k.json --output inputs/longalpaca.jsonl
python -m reproduce.prepare opencode --qwen "$QWEN" \
  --source inputs/opencode --output inputs/opencode.jsonl
python -m pip install -e ".[govreport]"
python -m reproduce.prepare govreport --qwen "$QWEN" \
  --source inputs/govreport --output inputs/govreport.jsonl
python -m reproduce.prepare govreport --qwen "$QWEN" --llama "$LLAMA" \
  --source inputs/govreport --output inputs/govreport_llama.jsonl
```

OpenCode preparation reads only messages preceding the chosen assistant turn and the original reply. It treats code as text and excludes validation rows from training. GovReport uses validation and test shards to exclude duplicate documents. The Llama variant retokenizes the same cohort with native BOS and EOS.

## Train and resume

```bash
python -m coseltune.train --config configs/qwen3_longalpaca_bf16.json \
  --model "$QWEN" --data inputs/longalpaca.jsonl --output outputs/longalpaca
```

Swap the config, model, prepared input and output directory together for another run. All [recipes](../configs/) include eight full LoRA warm-up updates followed by selective training. The optimizer is AdamW with learning rate 0.0002, weight decay 0.01 and gradient norm clipping at 1. The loss is the mean over retained targets in one example, then averaged across examples in the batch.

| Config | Post-warm-up examples | Epochs | Effective batch | Post-warm-up updates |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3 · LongAlpaca BF16](../configs/qwen3_longalpaca_bf16.json) | 128 | 1 | 1 | 128 |
| [Qwen3 · LongAlpaca NF4](../configs/qwen3_longalpaca_nf4.json) | 128 | 1 | 1 | 128 |
| [Qwen3 · OpenCode](../configs/qwen3_opencode_bf16.json) | 2,048 | 4 | 32 | 256 |
| [Qwen3 · GovReport](../configs/qwen3_govreport_bf16.json) | 1,024 | 8 | 32 | 256 |
| [Llama · GovReport](../configs/llama_govreport_bf16.json) | 1,024 | 8 | 32 | 256 |

The optional NF4 recipe requires `python -m pip install -e ".[nf4]"` and a single visible CUDA GPU. It has not been validated in the portable release. For the other two LongAlpaca BF16 initialization seeds, set `seed` to 710167783 or 1740061989 and keep `selection_seed` unchanged. The reference seeds are 961800 for BF16 and 20260917 for NF4.

- Start with an empty directory. The trainer writes `run.json`, `latest.pt` and `adapter.safetensors`. A full hash of the input, model config and weight files guards against resuming on changed inputs.
- Use `--stop-after 10` to stop after warm-up and two updates. To continue, repeat the same command with `--resume` and omit `--stop-after`. The default checkpoint interval is eight optimizer steps. Override it with `--save-every`.
- To run a control, copy a config and set `method` to `full` or `symmetric`. To vary selection, change `schedule` as described in [Scope and controls](reproduction.md#scope-and-controls). Use separate output directories. These runs recompute warm-up from the same seed.

Load the exported adapter with its original model for ordinary full-context generation. The adapter uses this repository's Q/K/V factor names.

```python
from coseltune.train import load_trained
from transformers import AutoTokenizer
import os

base = os.environ["QWEN"]
model = load_trained(base, "outputs/longalpaca")
tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
inputs = tokenizer("The main finding is", return_tensors="pt").to("cuda")
tokens = model.generate(**inputs, do_sample=False, max_new_tokens=64)
print(tokenizer.decode(tokens[0], skip_special_tokens=True))
```

## Bring your own examples

Use one JSON object per line. Each row needs a stable unique string `id`, a `prefix_length`, and equal-length integer lists `input_ids` and `labels`. Labels are unshifted. Ignore prompt tokens with -100 and retain the reply tokens including EOS. The first answer prediction is the last prompt state, so the prefix must end before it. Keep each sequence within the model context window. An overflowing answer needs at least three suffix slots.

```python
row = {
    "id": "document-001",
    "prefix_length": len(prompt_ids) - 1,
    "input_ids": prompt_ids + answer_ids,  # answer_ids already includes EOS
    "labels": [-100] * len(prompt_ids) + answer_ids,
}
```

Set `warmup` to the number of initial rows reserved for warm-up, and `examples` to the remaining row count. Use complete batches. Use `precision="fp32"` with `--device cpu` for small local checks. The paper measurements used the original research runtime. The portable trainer does not reproduce all historical baseline drivers, transfer evaluation pipelines or GPU timings.
