"""Train CoSelTune from local model weights and unpadded JSONL examples."""

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from .adapters import add_adapters, trainable
from .model import coseltune_loss
from .selection import select


@dataclass(frozen=True)
class Config:
    family: str
    examples: int
    epochs: int
    batch_size: int
    warmup: int = 8
    ordered_first_epoch: bool = True
    budget: float = 0.1
    seed: int = 961800
    selection_seed: int = 734003
    rank: int = 4
    scale: float = 2.0
    learning_rate: float = 2e-4
    precision: str = "bf16"
    method: str = "coseltune"
    schedule: str = "rotate"

    def __post_init__(self):
        if self.family not in {"qwen3", "llama"} or self.precision not in {"bf16", "fp32", "nf4"}:
            raise ValueError("Unsupported family or precision")
        if self.method not in {"coseltune", "symmetric", "full"}:
            raise ValueError("Expected coseltune, symmetric or full")
        if min(self.epochs, self.examples, self.batch_size, self.rank) < 1 or self.warmup < 0:
            raise ValueError("Invalid training dimensions")
        if self.examples % self.batch_size or not 0 < self.budget <= 1:
            raise ValueError("Use complete batches and a budget in (0, 1]")

    @property
    def steps(self):
        return self.warmup + self.epochs * (self.examples // self.batch_size)


def batches(cfg):
    for i in range(cfg.warmup):
        yield -1, [i]
    for epoch in range(cfg.epochs):
        order = list(range(cfg.warmup, cfg.warmup + cfg.examples))
        if epoch or not cfg.ordered_first_epoch:
            random.Random(cfg.seed + epoch).shuffle(order)
        for start in range(0, len(order), cfg.batch_size):
            yield epoch, order[start:start + cfg.batch_size]


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _model_id(path):
    files = [path / "config.json", *sorted(path.glob("*.safetensors*"))]
    if len(files) == 1:
        raise ValueError("Expected local safetensors weights")
    return {p.name: _hash(p) for p in files}


def _load_backbone(path, cfg, device):
    if device == "cpu" and cfg.precision != "fp32":
        raise ValueError("Use fp32 for small CPU runs. The paper recipes require CUDA.")
    options = {"dtype": torch.float32 if cfg.precision == "fp32" else torch.bfloat16}
    if cfg.precision == "nf4":
        from transformers import BitsAndBytesConfig
        options.update(
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
    model = AutoModelForCausalLM.from_pretrained(
        path, attn_implementation="sdpa", local_files_only=True, use_safetensors=True, **options
    )
    if model.config.model_type != cfg.family:
        raise ValueError("Model family differs from config")
    if cfg.precision != "nf4":
        model.to(device)
    return add_adapters(model, rank=cfg.rank, scale=cfg.scale, seed=cfg.seed)


def _restore(params, saved):
    if saved.keys() != params.keys():
        raise ValueError("Adapter parameter names differ")
    with torch.no_grad():
        for name, value in params.items():
            if saved[name].shape != value.shape:
                raise ValueError(f"Shape mismatch for {name}")
            value.copy_(saved[name])


def load_trained(model_path, run_dir, device="cuda"):
    """Load an exported adapter on its original backbone for model.generate()."""
    run_dir, model_path = Path(run_dir), Path(model_path)
    identity = json.loads((run_dir / "run.json").read_text())
    if identity["model"] != _model_id(model_path):
        raise ValueError("Base weights or model configuration changed")
    model = _load_backbone(model_path, Config(**identity["config"]), device)
    _restore(trainable(model), load_file(run_dir / "adapter.safetensors"))
    model.config.use_cache = True
    return model.eval()


def _index(data, cfg):
    offsets, seen = [], set()
    while True:
        offset = data.tell()
        line = data.readline()
        if not line:
            break
        row = json.loads(line)
        key, ids, labels = row["id"], row["input_ids"], row["labels"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Expected unique nonempty string id at line {len(offsets) + 1}")
        if len(ids) != len(labels) or any(y != -100 and y != x for x, y in zip(ids, labels)):
            raise ValueError(f"{key}: expected unshifted causal labels with -100 for ignored tokens")
        warmup = len(offsets) < cfg.warmup
        if row.get("split", "warmup" if warmup else "train") != ("warmup" if warmup else "train"):
            raise ValueError(f"{key}: unexpected split or warm-up order")
        dense = warmup or cfg.method == "full"
        select(labels, row["prefix_length"], example_id=key, budget=1 if dense else cfg.budget,
               schedule="rotate" if dense else cfg.schedule, seed=cfg.selection_seed)
        seen.add(key)
        offsets.append(offset)
    if len(offsets) != cfg.warmup + cfg.examples:
        raise ValueError(f"Expected {cfg.warmup} warm-up + {cfg.examples} training rows, got {len(offsets)}")
    return offsets


def _save(out, identity, step, params, optimizer):
    tensors = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    state = dict(identity=identity, step=step, adapters=tensors, optimizer=optimizer.state_dict(),
                 rng=torch.get_rng_state())
    if identity["device"] == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state()
    tmp = out / "latest.tmp"
    torch.save(state, tmp)
    tmp.replace(out / "latest.pt")
    save_file(tensors, out / "adapter.tmp")
    (out / "adapter.tmp").replace(out / "adapter.safetensors")


def train(cfg, model_path, data_path, output, *, device="cuda", resume=False,
          stop_after=None, save_every=8):
    """Each completed step is a full warm-up update or a gradient-accumulated batch."""
    stop = cfg.steps if stop_after is None else stop_after
    if not 1 <= stop <= cfg.steps or save_every < 1:
        raise ValueError("Invalid step limit or checkpoint interval")
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory or --resume")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu with a small fp32 model.")
    with data_path.open("rb") as data:
        offsets = _index(data, cfg)
        identity = dict(config=asdict(cfg), data=_hash(data_path), model=_model_id(model_path),
                        device=device)
        start = 0
        if resume:
            state = torch.load(output / "latest.pt", weights_only=True, map_location="cpu")
            if state["identity"] != identity:
                raise ValueError("Data, model, device or config changed since checkpoint")
            start = state["step"]
            if start >= stop:
                raise ValueError("Checkpoint already reached the requested step")
        torch.manual_seed(cfg.seed)
        model = _load_backbone(model_path, cfg, device).train()
        params = trainable(model)
        opt = torch.optim.AdamW(params.values(), lr=cfg.learning_rate, weight_decay=0.01,
                                foreach=False, fused=False)
        if resume:
            _restore(params, state["adapters"])
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            if device == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"])
            del state
        else:
            output.mkdir(parents=True, exist_ok=True)
            (output / "run.json").write_text(json.dumps(identity, indent=2) + "\n")

        dense_before = None
        for step, (epoch, indices) in enumerate(batches(cfg), 1):
            if step <= start:
                continue
            dense = epoch < 0 or cfg.method == "full"
            if dense != dense_before:
                if dense:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                else:
                    model.gradient_checkpointing_disable()
                dense_before = dense
            opt.zero_grad(set_to_none=True)
            loss_sum, targets, selected = 0.0, 0, 0
            for index in indices:
                data.seek(offsets[index])
                row = json.loads(data.readline())
                d = row["prefix_length"]
                mask = select(row["labels"], d, example_id=row["id"], seed=cfg.selection_seed,
                              epoch=max(epoch, 0), budget=1 if dense else cfg.budget,
                              schedule="rotate" if dense else cfg.schedule)
                ids = torch.tensor(row["input_ids"], device=device, dtype=torch.long)
                labels = torch.tensor(row["labels"], device=device, dtype=torch.long)
                loss = coseltune_loss(model, ids, labels, d, mask, full_backward=dense,
                                      symmetric=cfg.method == "symmetric")
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss for {row['id']}")
                (loss / len(indices)).backward()
                loss_sum += loss.item()
                targets += len(mask.targets)
                selected += len(mask.positions)
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            opt.step()
            print(json.dumps(dict(step=step, epoch=epoch, loss=loss_sum / len(indices),
                                  grad_norm=norm.item(), targets=targets, states=selected)), flush=True)
            if step % save_every == 0 or step in (cfg.warmup, stop):
                _save(output, identity, step, params, opt)
            if step == stop:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "model", "data", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Absolute step including warm-up")
    parser.add_argument("--save-every", type=int, default=8)
    args = parser.parse_args()
    cfg = Config(**json.loads(args.config.read_text()))
    train(cfg, args.model, args.data, args.output, device=args.device,
          resume=args.resume, stop_after=args.stop_after, save_every=args.save_every)


if __name__ == "__main__":
    main()
