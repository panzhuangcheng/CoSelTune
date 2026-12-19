import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer, models, pre_tokenizers

from reproduce.prepare import _body, _encode, opencode, write_rows


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer(models.WordLevel(
            {"[UNK]": 0, "input": 1, "reply": 2, "later": 3, "<|endoftext|>": 4},
            unk_token="[UNK]",
        ))
        self.tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

    def test_prediction_boundary(self):
        class Wrapper:
            backend_tokenizer = self.tok
            bos_token_id = 5
            eos_token_id = 4

        for llama in (False, True):
            p, y, d = _encode(Wrapper(), "input", "input question", "reply", llama=llama)
            self.assertEqual(p, [5, 1, 0] if llama else [1, 0])
            self.assertEqual(y, [2, 4])
            self.assertEqual(d, len(p) - 1)

    def test_trajectory_ends_at_selected_turn(self):
        messages = [{"role": "user", "content": "input"},
                    {"role": "assistant", "content": "reply"},
                    {"role": "user", "content": "later"}]
        self.assertEqual(_body({"role": "user", "content": "input", "z": 1, "a": 2}),
                         'input\n{"a":2,"z":1}')
        line = (json.dumps({"messages": messages}) + "\n").encode()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("general", "agent_skills"):
                (root / name).mkdir()
                (root / name / "data.jsonl").write_bytes(b"{}\n" + line)
            meta = dict(id="test", split="train", source="1", turn="1", byte_offset="3",
                        line_sha256=hashlib.sha256(line).hexdigest(), tokens="5", targets="2")
            out = root / "prepared.jsonl"
            with patch("reproduce.prepare._manifest", return_value=[meta]):
                write_rows(opencode(root, self.tok), out)
                row = json.loads(out.read_text())
                self.assertEqual(row["labels"], [-100, -100, -100, 2, 4])
                self.assertEqual(row["prefix_length"], 2)
                self.assertNotIn(3, row["input_ids"])
                meta["line_sha256"] = "changed"
                with self.assertRaisesRegex(ValueError, "source line changed"):
                    list(opencode(root, self.tok))
