"""Prefix-cache hits through the whole serving path: multi-turn chats over HTTP against a running
`Engine.serve()` server (one of the model entry files), greedy decoding.

    python check_prefix_serving.py first  [--url http://localhost:8000]   # right after a restart
    python check_prefix_serving.py second [--url ...]                    # after another restart
    python check_prefix_serving.py ttft   [--url ...]                    # cold time to first token

`first` runs on an empty cache: it sends a two-turn conversation (turn 2 contains turn 1's reply),
each request twice, then streaming; then concurrent requests sharing the system prompt (they must
hit the checkpoint at its end) and the same questions one at a time (hitting the same checkpoint,
so only batching differs); then a multi-turn conversation in thinking mode. `second`, on a fresh
server (empty cache again), sends the turn-2 conversation first so it is computed without any cache
hit, and compares it with the reply `first` got with a hit. Where replies differ, the first
differing token, the top-2 logprob gap there and the largest logprob difference before it are
printed. `ttft` measures the time to the first token of prompts with fresh ~540-token system
prompts (no cache hits).
"""

import argparse
import json
import threading
import time
import urllib.error
import urllib.request

SYSTEM = "你是一家虚构公司“星河物流”的客服助手。以下是公司的服务条款，回答问题时必须严格依据条款：\n" + "\n".join(
    f"第{i}条：{text}" for i, text in enumerate([
        "普通快递在下单后 48 小时内揽收，偏远地区（新疆、西藏、青海）为 72 小时。",
        "同城件当日达的截单时间是下午 3 点，超过 3 点下单的次日送达。",
        "易碎品必须使用公司提供的防震包装，费用为每件 12 元，否则破损不予赔偿。",
        "保价服务按声明价值的 0.5% 收费，最低 2 元，最高声明价值 5 万元。",
        "未保价物品丢失按运费的 3 倍赔偿，最高不超过 500 元。",
        "签收后 24 小时内发现破损可以申请理赔，需要提供开箱视频。",
        "冷链件全程 2 到 8 摄氏度，仅限省内，每公斤加收 6 元。",
        "大件（单边超过 1.2 米或重量超过 30 公斤）需要提前一天预约上门。",
        "会员分为银卡、金卡、钻石卡三级，月寄件数分别达到 10、30、100 件即可升级。",
        "金卡会员享受运费九折，钻石卡会员享受八折并免费保价 2000 元以内的物品。",
        "国际件目前只发往日本、韩国、新加坡，清关时间 3 到 5 个工作日。",
        "禁止寄送锂电池单独包装、液体超过 100 毫升、现金及有价证券。",
        "退货件由收件人承担运费，但商品质量问题的退货由商家承担。",
        "节假日（春节前后 7 天）暂停偏远地区收件，其他地区时效顺延 2 天。",
        "投诉电话 400-800-1234，工作时间每天 8 点到 22 点，投诉 48 小时内必须答复。",
        "电子面单打印失败可以到任意网点免费补打，最多补打 3 次。",
    ], start=1))


def post(url, body, stream=False):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode()}") from None
    with resp:
        if not stream:
            return json.load(resp)
        text, usage = [], None
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for c in chunk["choices"]:
                text.append(c["delta"].get("content") or "")
            usage = chunk.get("usage") or usage
        return "".join(text), usage


def chat(url, messages, think=False, max_tokens=160, stream=False, logprobs=False):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": think}}
    if logprobs:
        body.update(logprobs=True, top_logprobs=5)
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
        return post(url, body, stream=True)
    r = post(url, body)
    m = r["choices"][0]["message"]
    if logprobs:
        m["logprobs"] = r["choices"][0]["logprobs"]["content"]
    return m, r["usage"]


FAILED = []


def check(name, cond):
    if not cond:
        FAILED.append(name)
        print(f"  check failed: {name}")


def divergence(mine, other):
    """First token where two logprob lists differ (None if they agree), the two tokens there, how
    far apart the two choices are in each run's own distribution (logprob of its choice minus
    logprob of the other run's choice; None if not in its top 5), and the largest difference of
    the chosen tokens' logprobs before it (how far apart the computations are while they agree)."""
    n = min(len(mine), len(other))
    d = next((k for k in range(n) if mine[k]["token"] != other[k]["token"]), None)
    drift = max((abs(mine[k]["logprob"] - other[k]["logprob"]) for k in range(d if d is not None else n)), default=0.0)
    if d is None and len(mine) != len(other):
        # one run stopped here (its EOS has no logprob record) while the other went on
        token = lambda run: run[n]["token"] if n < len(run) else STOP
        return (n, token(mine), token(other), None, None), drift
    if d is None:
        return None, drift

    def margin(run, rival):
        top = {t["token"]: t["logprob"] for t in run[d]["top_logprobs"]}
        return run[d]["logprob"] - top[rival] if rival in top else None

    return (d, mine[d]["token"], other[d]["token"], margin(mine, other[d]["token"]),
            margin(other, mine[d]["token"])), drift


STOP = "<stop>"


def describe(result):
    d, drift = result
    agree = f"max |logprob diff| while equal {drift:.4f}"
    if d is None:
        return f"equal ({agree})"
    if STOP in (d[1], d[2]):
        return f"differs at token {d[0]}: {d[1]!r} vs {d[2]!r} ({agree})"
    fmt = lambda m: "not in top 5" if m is None else f"{m:.3f}"
    return (f"differs at token {d[0]}: {d[1]!r} vs {d[2]!r}, margin between the two choices "
            f"{fmt(d[3])} / {fmt(d[4])} ({agree})")


def cached(usage):
    return usage["prompt_tokens_details"]["cached_tokens"]


def show(name, usage, text):
    print(f"{name:34s} prompt {usage['prompt_tokens']:4d}  cached {cached(usage):4d}  | {(text or '')[:60]!r}")


QUESTIONS = ["冷链件可以寄到外省吗？", "钻石卡怎么升级？", "可以寄现金吗？", "国际件能发美国吗？"]


def ask(question):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def turn1():
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "我寄一个易碎的花瓶，声明价值 3000 元，要付哪些额外费用？"}]


def first(url):
    saved = {}
    m1, u = chat(url, turn1(), logprobs=True)
    show("turn 1", u, m1["content"])
    check("turn 1 misses", cached(u) == 0)
    m1b, u = chat(url, turn1(), logprobs=True)
    show("turn 1 again", u, m1b["content"])
    check("turn 1 again hits", cached(u) > 0)
    print(f"{'':34s} vs turn 1: " + describe(divergence(m1b["logprobs"], m1["logprobs"])))

    conv2 = turn1() + [{"role": "assistant", "content": m1["content"]},
                       {"role": "user", "content": "如果我是金卡会员呢？另外签收后多久内能申请理赔？"}]
    m2, u2 = chat(url, conv2, logprobs=True)
    show("turn 2 (hits turn 1)", u2, m2["content"])
    check("turn 2 hits turn 1", cached(u2) > 0)
    m2b, u = chat(url, conv2, logprobs=True)
    show("turn 2 again", u, m2b["content"])
    check("turn 2 again hits more", cached(u) > cached(u2))
    print(f"{'':34s} vs turn 2: " + describe(divergence(m2b["logprobs"], m2["logprobs"])))
    saved["conv2"], saved["reply2"] = conv2, m2["logprobs"]

    text, u = chat(url, conv2, stream=True)
    show("turn 2 streamed", u, text)
    check("turn 2 streamed hits", cached(u) > 0)
    check("turn 2 streamed equal to non-streamed", text == m2b["content"])

    # concurrent requests sharing the system prompt, each a different question
    results = [None] * len(QUESTIONS)

    def run(i):
        results[i] = chat(url, ask(QUESTIONS[i]), logprobs=True)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(QUESTIONS))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for q, (m, u) in zip(QUESTIONS, results):
        show(f"concurrent: {q}", u, m["content"])
        check(f"concurrent hits the system prompt: {q}", cached(u) > 0)
    for q, (m, _) in zip(QUESTIONS, results):
        alone, u = chat(url, ask(q), logprobs=True)
        check(f"one at a time hits: {q}", cached(u) > 0)
        print(f"one at a time vs concurrent: {q}  cached {cached(u)}  "
              + describe(divergence(alone["logprobs"], m["logprobs"])))
    json.dump(saved, open("prefix_serving.json", "w"), ensure_ascii=False)

    # thinking mode over three turns
    conv = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "大件怎么寄？"}]
    for k, follow in enumerate(["那冷链件呢？", "两个一起寄有优惠吗？", None]):
        m, u = chat(url, conv, think=True, max_tokens=3000)
        reasoning = m.get("reasoning_content") or ""
        show(f"thinking turn {k + 1}", u, m["content"])
        print(f"{'':34s} reasoning {len(reasoning)} chars, content {len(m['content'])} chars")
        check(f"thinking turn {k + 1} has content", bool(m["content"]))
        check(f"thinking turn {k + 1} hits", k == 0 or cached(u) > 0)
        if follow is None:
            break
        conv += [{"role": "assistant", "content": m["content"], "reasoning_content": reasoning},
                 {"role": "user", "content": follow}]

    print("first: " + ("ok" if not FAILED else f"FAILED {FAILED}"))


def second(url):
    saved = json.load(open("prefix_serving.json"))
    m, u = chat(url, saved["conv2"], logprobs=True)
    show("turn 2 on an empty cache", u, m["content"])
    check("turn 2 misses on a fresh server", cached(u) == 0)
    print(f"{'':34s} vs with a hit: " + describe(divergence(m["logprobs"], saved["reply2"])))
    print("second: " + ("ok" if not FAILED else f"FAILED {FAILED}"))


def ttft(url):
    times = []
    for i in range(6):
        system = SYSTEM.replace("星河物流", f"星河物流第{i}分公司")  # a new prefix each time
        t = time.perf_counter()
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": QUESTIONS[0]}],
                "temperature": 0, "max_tokens": 1, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                if line.startswith(b"data: {") and b'"content"' in line:
                    break
        times.append(time.perf_counter() - t)
    times = sorted(times[1:])  # the first one warms up
    print(f"ttft over {len(times)} cold prompts: median {times[len(times) // 2] * 1000:.0f} ms, "
          f"min {times[0] * 1000:.0f} ms, max {times[-1] * 1000:.0f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["first", "second", "ttft"])
    ap.add_argument("--url", default="http://localhost:8000")
    a = ap.parse_args()
    {"first": first, "second": second, "ttft": ttft}[a.phase](a.url)
