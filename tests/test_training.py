import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from coseltune.train import Config, batches, load_trained, train


class TrainingTests(unittest.TestCase):
    def test_recipes(self):
        for path in (Path(__file__).parents[1] / "configs").glob("*.json"):
            cfg = Config(**json.loads(path.read_text()))
            plan = list(batches(cfg))
            self.assertEqual(len(plan), 136 if "longalpaca" in path.name else 264)
            self.assertEqual(len(plan), cfg.steps)
            self.assertEqual(plan[7], (-1, [7]))
            for epoch in range(cfg.epochs):
                seen = [i for e, batch in plan if e == epoch for i in batch]
                self.assertEqual(sorted(seen), list(range(8, 8 + cfg.examples)))

    def test_resume_and_export(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, data = root / "base", root / "tiny.jsonl"
            spec = Qwen3Config(
                vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                max_position_embeddings=256, eos_token_id=2, bos_token_id=1,
            )
            Qwen3ForCausalLM(spec).save_pretrained(model)
            rows = []
            for i, (cut, prompt) in enumerate([(54, 60), (59, 60), (76, 77)]):
                ids = [i + 4 + j for j in range(79)] + [2]
                rows.append(dict(id=str(i), prefix_length=cut, input_ids=ids,
                                 labels=[-100] * prompt + ids[prompt:]))
            data.write_text("".join(json.dumps(row) + "\n" for row in rows))
            cfg = Config("qwen3", 2, epochs=2, batch_size=2, warmup=1, precision="fp32")
            a, b = root / "a", root / "b"
            train(cfg, model, data, a, device="cpu")
            train(cfg, model, data, b, device="cpu", stop_after=2)
            train(cfg, model, data, b, device="cpu", resume=True)
            original, resumed = [load_file(p / "adapter.safetensors") for p in (a, b)]
            torch.testing.assert_close(original, resumed, atol=0, rtol=0)
            opt_a, opt_b = [torch.load(p / "latest.pt", weights_only=True)["optimizer"] for p in (a, b)]
            torch.testing.assert_close(opt_a, opt_b, atol=0, rtol=0)
            loaded = load_trained(model, b, "cpu")
            out = loaded.generate(torch.tensor([[1, 2, 3]]), do_sample=False, max_new_tokens=2,
                                  pad_token_id=2)
            self.assertGreater(out.shape[1], 3)
            with self.assertRaises(FileExistsError):
                train(cfg, model, data, a, device="cpu")
            data.write_text(data.read_text().replace('"id": "2"', '"id": "changed"'))
            with self.assertRaisesRegex(ValueError, "changed since checkpoint"):
                train(cfg, model, data, a, device="cpu", resume=True)


if __name__ == "__main__":
    unittest.main()
