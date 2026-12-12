"""Reference outputs of HuggingFace transformers for the Qwen3.5 tokenizer and chat template.

    python make_qwen3_5.py CHECKPOINT OUT_DIR

Writes `qwen3_5_chat.json` (conversations rendered with `apply_chat_template`: the text and its
token ids, or the template's error) and `qwen3_5_text.json` (texts with their token ids, and id
sequences with their decoded text, special tokens skipped or not). Run once with the transformers
version named in the files; the Rust tests compare against them byte for byte.
"""

import json
import sys

import transformers
from transformers import AutoTokenizer

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询某个城市的天气 (weather lookup)",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                "days": {"type": "integer", "minimum": 1},
            },
            "required": ["city"],
        },
    },
}

CHATS = [
    {"name": "single_user", "messages": [{"role": "user", "content": "Hello! What is 2+2?"}]},
    {"name": "thinking_off", "messages": [{"role": "user", "content": "Hi"}],
     "kwargs": {"enable_thinking": False}},
    {"name": "no_generation_prompt", "add_generation_prompt": False,
     "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]},
    {"name": "system_multi_turn", "messages": [
        {"role": "system", "content": "You are a helpful assistant.\n"},
        {"role": "user", "content": "Name a prime."},
        {"role": "assistant", "content": "<think>\nSmall primes: 2, 3.\n</think>\n\n2 is prime."},
        {"role": "user", "content": "And an even one?"},
        {"role": "assistant", "content": "2.", "reasoning_content": "The only even prime is 2."},
        {"role": "user", "content": "谢谢！🙂 再来一个奇数的。"},
    ]},
    {"name": "content_parts", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}]},
    ]},
    {"name": "tools", "tools": [WEATHER], "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "北京和上海明天天气怎么样？"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "北京", "days": 1}}},
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "上海", "unit": "celsius"}}},
        ]},
        {"role": "tool", "content": "{\"city\": \"北京\", \"temp\": 3}"},
        {"role": "tool", "content": "{\"city\": \"上海\", \"temp\": 9}"},
        {"role": "assistant", "content": "北京 3°C，上海 9°C。"},
        {"role": "user", "content": "Thanks"},
    ]},
    {"name": "tools_no_system", "tools": [WEATHER], "messages": [{"role": "user", "content": "Weather in Paris?"}]},
    {"name": "error_no_user", "messages": [{"role": "system", "content": "x"}]},
    {"name": "error_system_not_first", "messages": [
        {"role": "user", "content": "a"}, {"role": "system", "content": "b"}]},
    {"name": "error_bad_role", "messages": [{"role": "user", "content": "a"}, {"role": "robot", "content": "b"}]},
]

TEXTS = [
    "Hello, world!",
    "  leading and trailing spaces  ",
    "def f(x):\n    return x * 2\n\n\nprint(f(3))\t# tab",
    "中文测试：你好，世界。日本語のテキスト。한국어.",
    "emoji 🙂👍🏽👨‍👩‍👧 and math ∑∫√ and accents café naïve",
    "It's we're they've I'd don't 1234567 3.14159",
    "<|im_start|>user\nspecial tokens in text<|im_end|>\n<think>\nx\n</think>",
    " non-breaking thin　ideographic",
    "a" * 300,
]


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    tok = AutoTokenizer.from_pretrained(ckpt)
    chats = []
    for c in CHATS:
        entry = dict(c)
        try:
            text = tok.apply_chat_template(
                c["messages"], tools=c.get("tools"), tokenize=False,
                add_generation_prompt=c.get("add_generation_prompt", True), **c.get("kwargs", {}))
            entry["text"] = text
            entry["ids"] = tok(text, add_special_tokens=False)["input_ids"]
        except Exception as e:  # the template raised
            entry["error"] = str(e)
        chats.append(entry)
    texts = [{"text": t, "ids": tok(t, add_special_tokens=False)["input_ids"]} for t in TEXTS]
    decodes = []
    for t in texts:
        ids = t["ids"]
        decodes.append({"ids": ids, "skip_special": tok.decode(ids, skip_special_tokens=True),
                        "keep_special": tok.decode(ids, skip_special_tokens=False)})
    # a generated-looking stream: reasoning, the closing tag, content with multi-byte text, EOS
    gen = tok("Let me think: 2+2=4.\n</think>\n\n答案是 4 🙂", add_special_tokens=False)["input_ids"]
    gen.append(tok.convert_tokens_to_ids("<|im_end|>"))
    decodes.append({"ids": gen, "skip_special": tok.decode(gen, skip_special_tokens=True),
                    "keep_special": tok.decode(gen, skip_special_tokens=False)})
    meta = {"transformers": transformers.__version__}
    json.dump({**meta, "chats": chats}, open(f"{out}/qwen3_5_chat.json", "w"), ensure_ascii=False, indent=1)
    json.dump({**meta, "texts": texts, "decodes": decodes}, open(f"{out}/qwen3_5_text.json", "w"),
              ensure_ascii=False, indent=1)
    print(f"{len(chats)} chats, {len(texts)} texts, {len(decodes)} decodes")


if __name__ == "__main__":
    main()
