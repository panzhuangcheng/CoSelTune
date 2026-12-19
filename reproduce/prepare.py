"""Build unpadded training rows from locally downloaded, unmodified public datasets."""

import argparse
import csv
import hashlib
import json
import random
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path(__file__).parent / "data"
HEADER = ("Below is an instruction that describes a task. Write a response that "
          "appropriately completes the request.\n\n### Instruction:\n")
RESPONSE = "\n\n### Response:"
QUESTION = "\n\nQuestion: Summarize the report in detail, covering its main findings and conclusions."
END = re.compile(r"(?im)^[ \t]*(?:Now[ \t]+)?the[ \t]+(?:paper|book|document|text|article|passage|material)[ \t]+ends[.!]?[ \t]*")


def example(key, split, prompt, answer, d):
    if not answer or not 0 < d < len(prompt):
        raise ValueError(f"{key}: invalid answer or prefix boundary")
    return dict(id=key, split=split, prefix_length=d, input_ids=prompt + answer,
                labels=[-100] * len(prompt) + answer)


def _checked(row, meta):
    actual = (len(row["input_ids"]), sum(y != -100 for y in row["labels"]))
    if actual != (int(meta["tokens"]), int(meta["targets"])):
        raise ValueError(f"{row['id']}: token counts differ from the paper. Check tokenizer and source.")
    return row


def _manifest(name):
    with (DATA / name).open(encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def _body(message):
    def compact(value):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    value = message.get("content") or ""
    text = value if isinstance(value, str) else compact(value)
    extra = {k: v for k, v in message.items() if k not in ("role", "content")}
    return text + ("\n" + compact(extra) if extra else "")


def opencode(source, tok):
    """Seek directly to frozen assistant turns. Never execute transcript contents."""
    with ExitStack() as stack:
        files = [stack.enter_context((source / name / "data.jsonl").open("rb"))
                 for name in ("general", "agent_skills")]
        eos = tok.token_to_id("<|endoftext|>")
        if eos is None:
            raise ValueError("Use the Qwen3 base tokenizer")
        for meta in _manifest("opencode.csv"):
            if meta["split"] == "validation":
                continue
            f = files[int(meta["source"])]
            f.seek(int(meta["byte_offset"]))
            line = f.readline()
            if hashlib.sha256(line).hexdigest() != meta["line_sha256"]:
                raise ValueError(f"{meta['id']}: source line changed. Check revision and line endings.")
            messages = json.loads(line)["messages"]
            turn = int(meta["turn"])
            if messages[turn]["role"] != "assistant":
                raise ValueError("Expected an assistant reply")
            prompt = []
            for m in messages[:turn]:
                rendered = f"<|im_start|>{m['role']}\n{_body(m)}<|im_end|>\n"
                prompt.extend(tok.encode(rendered, add_special_tokens=False).ids)
            prompt.extend(tok.encode("<|im_start|>assistant\n", add_special_tokens=False).ids)
            targets = tok.encode(_body(messages[turn]), add_special_tokens=False).ids + [eos]
            row = example(meta["id"], meta["split"], prompt, targets, len(prompt) - 1)
            yield _checked(row, meta)


def _encode(tok, prefix, prompt, answer, *, llama=False):
    backend = tok.backend_tokenizer
    encoded = backend.encode(prompt, add_special_tokens=False)
    cut = sum(end <= len(prefix) for _, end in encoded.offsets)
    if llama:
        prompt_ids = [tok.bos_token_id, *encoded.ids]
        targets = backend.encode(" " + answer, add_special_tokens=False).ids
        cut += 1
    else:
        prompt_ids = encoded.ids
        ids = backend.encode(prompt + " " + answer, add_special_tokens=False).ids
        if ids[:len(prompt_ids)] != prompt_ids:
            return None
        targets = ids[len(prompt_ids):]
    return prompt_ids, targets + [tok.eos_token_id], cut


def longalpaca(source, tok):
    data = json.loads(source.read_text(encoding="utf-8"))
    for meta in _manifest("longalpaca.csv"):
        item = data[int(meta["index"])]
        instruction = item["instruction"]
        marker = list(END.finditer(instruction))[-1]
        prefix, prompt = HEADER + instruction[:marker.end()], HEADER + instruction + RESPONSE
        tokens = _encode(tok, prefix, prompt, item["output"].strip())
        if tokens is None or tokens[2] != int(meta["prefix_length"]):
            raise ValueError(f"{meta['id']}: unexpected source text or tokenizer")
        yield _checked(example(meta["id"], meta["split"], *tokens), meta)


def govreport(source, tok, llama_tok=None):
    """Filter in the original Qwen order. Retokenize the same reports for Llama."""
    import pyarrow.parquet as pq

    seen = set()
    training = (DATA / "govreport.txt").read_text().splitlines()
    for i, (split, count) in enumerate((("validation", 8), ("test", 16), ("train", 1032)), 1):
        parts = sorted(source.glob(f"{split}-*.parquet"))
        if not parts:
            raise FileNotFoundError(f"No {split} parquet shards in {source}")
        table = pq.read_table(parts, columns=["report", "summary"])
        order = list(range(len(table)))
        random.Random(961800 + i).shuffle(order)
        kept = 0
        for index in order:
            report = table["report"][index].as_py().strip()
            answer = table["summary"][index].as_py().strip()
            digest = hashlib.sha256(" ".join(report.split()).encode()).hexdigest()
            if digest in seen:
                continue
            prefix = HEADER + "Report:\n" + report + "\n\nThe report ends."
            prompt = prefix + QUESTION + RESPONSE
            encoded = _encode(tok, prefix, prompt, answer)
            if encoded is None:
                continue
            p, targets, d = encoded
            n = len(p) + len(targets)
            u = n - d
            if not (8192 <= n <= 16384 and .05 <= u / n < .10 and n // 10 > u
                    and 1 <= len(targets) <= 2048):
                continue
            seen.add(digest)
            if split == "train":
                key = "govreport_train_" + digest[:16]
                if kept >= 8 and key != training[kept - 8]:
                    raise ValueError(f"Different GovReport cohort at {key}. Check shards and tokenizer.")
                if llama_tok is not None:
                    encoded = _encode(llama_tok, prefix, prompt, answer, llama=True)
                yield example(key, "warmup" if kept < 8 else "train", *encoded)
            kept += 1
            if kept == count:
                break
        if kept != count:
            raise ValueError(f"Insufficient eligible examples in {split}")


def write_rows(rows, path):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    count = targets = tokens = 0
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as out:
        tmp = Path(out.name)
        try:
            for row in rows:
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                count += 1
                if row["split"] == "train":
                    tokens += len(row["labels"])
                    targets += sum(y != -100 for y in row["labels"])
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Wrote {count} rows including warm-up. Training tokens {tokens:,}, targets {targets:,}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["longalpaca", "opencode", "govreport"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True, help="Local Qwen3 base tokenizer")
    parser.add_argument("--llama", type=Path, help="Retokenize GovReport with a local Llama tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.llama and args.corpus != "govreport":
        parser.error("--llama applies only to GovReport")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True)
    if args.corpus == "opencode":
        rows = opencode(args.source, tok.backend_tokenizer)
    elif args.corpus == "govreport":
        llama = AutoTokenizer.from_pretrained(args.llama, local_files_only=True) if args.llama else None
        rows = govreport(args.source, tok, llama)
    else:
        rows = longalpaca(args.source, tok)
    write_rows(rows, args.output)


if __name__ == "__main__":
    main()
