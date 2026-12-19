"""One offline optimizer step with a randomly initialized Qwen3 or Llama."""

import argparse

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from coseltune import select
from coseltune.adapters import add_adapters, trainable
from coseltune.model import coseltune_loss


def tiny_model(family="qwen3", device="cpu", seed=961800):
    torch.manual_seed(seed)
    config, cls = {
        "qwen3": (Qwen3Config, Qwen3ForCausalLM),
        "llama": (LlamaConfig, LlamaForCausalLM),
    }[family]
    spec = config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  head_dim=16, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=2048, eos_token_id=2, attention_dropout=0.0)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = cls(spec).to(device=device, dtype=dtype)
    return add_adapters(model, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--family", choices=["qwen3", "llama"], default="qwen3")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = tiny_model(args.family, args.device)
    params = trainable(model)
    opt = torch.optim.AdamW(params.values(), lr=2e-4)
    ids = [3 + i % 120 for i in range(79)] + [2]
    labels = [-100] * 60 + ids[60:]
    mask = select(labels, 59, example_id="demo")
    loss = coseltune_loss(
        model, torch.tensor(ids, device=args.device), torch.tensor(labels, device=args.device),
        59, mask,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
    opt.step()
    for name, p in params.items():
        if name.endswith(".B") and p.count_nonzero() == 0:
            raise RuntimeError(f"No update for {name}")
    print(f"{args.family} on {args.device}: {len(ids)} forward states, "
          f"{len(mask.positions)} backward states, loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
