"""The prompts `hf_reference.py` / `compare_hf.py` / `check_engine.py` use, as token ids:
`python make_align_prompts.py CHECKPOINT > align_prompts.json` (needs transformers)."""

import json
import sys

from transformers import AutoTokenizer

TEXTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Question: What is 17 times 23? Answer:",
    "In 1969, the Apollo 11 mission landed the first humans on the Moon. The commander of the mission was",
    # 103 tokens: prefilled in two steps (checkpoint stride 64)
    "The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable "
    "metal type, oil-based ink and a wooden press adapted from wine making. Before that, books in Europe were copied "
    "by hand, usually by monks, and a single Bible could take years to finish. Gutenberg printed about 180 copies of "
    "his Bible around 1455. Within fifty years printing shops had spread to more than two hundred cities, and "
    "millions of books had been produced. The consequences were enormous:",
]

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    json.dump([tok(t)["input_ids"] for t in TEXTS], sys.stdout)
