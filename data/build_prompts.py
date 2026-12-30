"""Build data/prompts.json from five public test sets: reports, encyclopedia, mathematics, code and chat.

Documents of one set are joined until a prompt is long enough; every document is used at most once. The file is not stored in
the repository because the texts keep their own licenses. Usage: python data/build_prompts.py   (needs the datasets package)
"""
import json, random
from pathlib import Path

from datasets import load_dataset

CHARS, PER_SET = 42000, 60                                                   # enough text for about 8,000 tokens


def chat():
    rows = {r["message_id"]: r for r in load_dataset("OpenAssistant/oasst1", split="validation") if r["lang"] == "en"}
    for r in rows.values():
        if r["role"] == "assistant" and r["parent_id"] in rows: yield f"User: {rows[r['parent_id']]['text']}\nAssistant: {r['text']}\n\n"


sets = dict(report=lambda: (r["report"] for r in load_dataset("ccdv/govreport-summarization", "document", split="test")),
            wiki=lambda: iter(["".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])]),
            math=lambda: (f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in load_dataset("openai/gsm8k", "main", split="train")),
            code=lambda: (f"# {r['text']}\n{r['code']}\n" + "\n".join(r["test_list"]) + "\n\n" for r in load_dataset("google-research-datasets/mbpp", "full", split="train+test+validation")),
            chat=chat)
out = {}
for name, make in sets.items():
    docs = list(make()); random.Random(0).shuffle(docs); text = "".join(docs); size = min(CHARS, len(text) // PER_SET)
    out[name] = [text[i * size:(i + 1) * size] for i in range(PER_SET)]; print(name, len(docs), "documents,", PER_SET, "prompts of", size, "characters")
Path(__file__).with_name("prompts.json").write_text(json.dumps(out), encoding="utf-8")
