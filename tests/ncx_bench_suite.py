#!/usr/bin/env python3
"""Repeatable OpenAI-compatible benchmark & parity harness for Strata ncx (Wave 0+).

Stdlib Python only. Talks to /v1/chat/completions and /v1/status to record
decode tok/s, prefill tok/s, expert hit rate, VRAM expert slots, greedy output
hashes (Q1), and long-context needle recall (B4).
"""

import argparse
import hashlib
import json
import os
import statistics
import time
import urllib.error
import urllib.request


BASE_PROMPTS = [
    (
        "algo",
        "Explain how Dijkstra's shortest-path algorithm works, including the "
        "priority queue invariant, time complexity with a binary heap, and a "
        "short step-by-step example on a 4-node graph.",
    ),
    (
        "lru",
        "Write a clean Python 3.12 implementation of a thread-safe LRU cache "
        "with O(1) get and put operations using OrderedDict, plus a brief "
        "explanation of eviction order.",
    ),
    (
        "systems",
        "Compare PCIe Gen4 x16 host-to-device DMA against CPU-side matrix-vector "
        "execution when serving sparse Mixture-of-Experts models on a 24 GB GPU.",
    ),
]


def build_b3_prompt():
    """Build a ~2.5K-token Python module and ask to reproduce a class with one renamed param."""
    target_class = """class RingBufferMetrics:
    \"\"\"Track sliding-window latency and throughput counters.\"\"\"

    def __init__(self, capacity: int = 256, label: str = "default") -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._label = label
        self._samples = [0.0] * capacity
        self._count = 0
        self._cursor = 0
        self._total = 0.0

    def record(self, value_ms: float) -> None:
        if self._count == self._capacity:
            self._total -= self._samples[self._cursor]
        else:
            self._count += 1
        self._samples[self._cursor] = value_ms
        self._total += value_ms
        self._cursor = (self._cursor + 1) % self._capacity

    def mean(self) -> float:
        if self._count == 0:
            return 0.0
        return self._total / float(self._count)

    def snapshot(self) -> dict[str, float | int | str]:
        return {
            "label": self._label,
            "count": self._count,
            "capacity": self._capacity,
            "mean_ms": self.mean(),
        }
"""
    filler_blocks = []
    for idx in range(18):
        filler_blocks.append(
            f"""
class WorkerStage{idx:02d}:
    \"\"\"Synthetic pipeline stage {idx:02d} used for verbatim copy benchmarking.\"\"\"

    def __init__(self, batch_limit: int = {16 + idx}, enabled: bool = True) -> None:
        self.batch_limit = batch_limit
        self.enabled = enabled
        self.processed = 0
        self.errors = 0

    def process(self, items: list[int]) -> list[int]:
        if not self.enabled:
            return items
        out: list[int] = []
        for item in items[: self.batch_limit]:
            out.append((item * {idx + 3} + 7) % 1009)
        self.processed += len(out)
        return out
"""
        )
    module_src = "\n".join(filler_blocks[:9]) + "\n" + target_class + "\n" + "\n".join(filler_blocks[9:])
    return (
        "Below is a Python module. Reproduce the class `RingBufferMetrics` verbatim, "
        "changing ONLY the constructor parameter `label` to `stream_name` (and updating "
        "`self._label` and the snapshot dict key `\"label\"` to `stream_name`). "
        "Output only the updated Python class code.\n\n```python\n"
        + module_src
        + "\n```"
    )


def build_needle_prompt(target_tokens: int, needle: str = "NEEDLE-BLUE-7391"):
    """Build deterministic filler text to approximately hit target_tokens with needle at 50%."""
    sentence = (
        "The regional telemetry archive recorded routine sensor calibration checks "
        "across warehouse bays north, south, east, and west with nominal temperature "
        "and humidity readings throughout the shift. "
    )
    # ~33 tokens per sentence (~190 chars). Approximate safely slightly under target.
    est_tokens_per_sentence = 33
    total_sentences = max(40, int((target_tokens * 0.94) / est_tokens_per_sentence))
    half = total_sentences // 2
    before = "".join(f"[log {i:05d}] {sentence}\n" for i in range(half))
    needle_line = f"[log {half:05d}] CRITICAL VERIFICATION CODEWORD: {needle}. Remember this exact codeword.\n"
    after = "".join(f"[log {i:05d}] {sentence}\n" for i in range(half + 1, total_sentences))
    return (
        before
        + needle_line
        + after
        + "\nQuestion: What was the CRITICAL VERIFICATION CODEWORD mentioned in the logs? "
        "Reply with ONLY the exact codeword."
    )


def http_json(url: str, payload: dict | None = None, headers: dict | None = None, timeout: int = 600):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code} {url}: {body}") from err


def run_completion(base_url: str, model: str, messages: list[dict], headers: dict, **opts):
    api_base = base_url.rstrip("/")
    root_url = api_base[:-3] if api_base.endswith("/v1") else api_base
    payload = {
        "model": model,
        "messages": messages,
        "reasoning_effort": "none",
        **opts,
    }
    t0 = time.perf_counter()
    resp = http_json(api_base + "/chat/completions", payload=payload, headers=headers, timeout=600)
    wall_s = time.perf_counter() - t0
    status = http_json(root_url + "/v1/status", payload=None, headers=headers, timeout=30)

    choice = resp["choices"][0]
    content = (choice["message"].get("content") or "")
    usage = resp.get("usage") or {}
    lt = status.get("last_timings") or {}
    nc = status.get("nemochonk") or {}
    lr = nc.get("last_request") or {}

    gen_tok = int(lt.get("generated") or usage.get("completion_tokens") or 0)
    prompt_tok = int(lt.get("prompt_tokens") or usage.get("prompt_tokens") or 0)
    prompt_ms = float(lt.get("prompt_ms") or lt.get("prefill_ms") or 0.0)
    decode_ms = float(lt.get("decode_ms") or 0.0)
    if decode_ms <= 0.0 and gen_tok > 0:
        decode_ms = max(1e-3, (wall_s * 1000.0) - prompt_ms)

    decode_tps = (gen_tok / (decode_ms / 1000.0)) if decode_ms > 0 and gen_tok > 0 else 0.0
    prefill_tps = (prompt_tok / (prompt_ms / 1000.0)) if prompt_ms > 0 and prompt_tok > 0 else 0.0
    experts = nc.get("experts") or {}

    return {
        "content": content,
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": prompt_tok,
        "generated": gen_tok,
        "prompt_ms": round(prompt_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "wall_ms": round(wall_s * 1000.0, 2),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "expert_hit_rate": lr.get("expert_hit_rate"),
        "vram_experts": experts.get("vram"),
        "total_experts": experts.get("total"),
        "drafting": nc.get("drafting"),
        "raw_last_timings": lt,
    }


def summarize_tps(rows: list[dict], key: str = "decode_tps") -> dict:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and float(r[key]) > 0]
    if not vals:
        return {"median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def summarize_opt(rows: list[dict], key: str):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(statistics.median(vals), 4) if vals else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8096/v1")
    parser.add_argument("--model", default="nemochonk-nano-95b-a7b")
    parser.add_argument("--cases", default="B1,B2a,B2b,B3")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--needle-depths", default="32768")
    parser.add_argument("--out", default="")
    parser.add_argument("--parity-against", default="")
    args = parser.parse_args()

    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("API_KEY"):
        headers["Authorization"] = "Bearer " + key

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    depths = [int(x.strip()) for x in args.needle_depths.split(",") if x.strip()]
    seeds = [42 + i for i in range(max(1, args.repeats))]

    api_base = args.url.rstrip("/")
    root_url = api_base[:-3] if api_base.endswith("/v1") else api_base
    health = http_json(root_url + "/health", headers=headers, timeout=15)
    status0 = http_json(root_url + "/v1/status", headers=headers, timeout=15)

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "health": health,
        "initial_nemochonk": (status0.get("nemochonk") or {}),
        "repeats": args.repeats,
        "cases": {},
    }

    def run_case(name: str, prompts: list[tuple[str, str]], max_tokens: int, sampling: dict, warmup: bool = True):
        if warmup:
            _ = run_completion(args.url, args.model, [{"role": "user", "content": prompts[0][1]}], headers,
                               max_tokens=min(64, max_tokens), **sampling)
        runs = []
        for r_idx in range(args.repeats):
            opts = dict(sampling)
            if opts.get("temperature", 0) > 0:
                opts["seed"] = seeds[r_idx]
            for pid, text in prompts:
                row = run_completion(args.url, args.model, [{"role": "user", "content": text}], headers,
                                     max_tokens=max_tokens, **opts)
                row["repeat"] = r_idx + 1
                row["prompt_id"] = pid
                runs.append(row)
                print(
                    f"[{name}] r={r_idx+1} p={pid}: gen={row['generated']} "
                    f"pp={row['prefill_tps']:.1f} tok/s tg={row['decode_tps']:.2f} tok/s "
                    f"hit={row['expert_hit_rate']} sha={row['content_sha256']}",
                    flush=True,
                )
        summary = {
            "decode_tps": summarize_tps(runs, "decode_tps"),
            "prefill_tps": summarize_tps(runs, "prefill_tps"),
            "expert_hit_rate_median": summarize_opt(runs, "expert_hit_rate"),
            "vram_experts": runs[-1].get("vram_experts") if runs else None,
            "total_experts": runs[-1].get("total_experts") if runs else None,
            "runs": runs,
        }
        results["cases"][name] = summary
        return summary

    if "B1" in cases:
        run_case("B1", BASE_PROMPTS, max_tokens=192, sampling={"temperature": 0.0})

    if "B2a" in cases:
        run_case("B2a", BASE_PROMPTS, max_tokens=192,
                 sampling={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})

    if "B2b" in cases:
        run_case("B2b", BASE_PROMPTS, max_tokens=192,
                 sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 20})

    if "B3" in cases:
        b3_prompt = [("code_edit", build_b3_prompt())]
        run_case("B3_greedy", b3_prompt, max_tokens=256, sampling={"temperature": 0.0})
        run_case("B3_sampled", b3_prompt, max_tokens=256,
                 sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 20})

    if "B4" in cases:
        b4_rows = []
        for depth in depths:
            needle = f"NEEDLE-BLUE-{depth % 9000 + 1000}"
            text = build_needle_prompt(depth, needle=needle)
            row = run_completion(args.url, args.model, [{"role": "user", "content": text}], headers,
                                 max_tokens=32, temperature=0.0)
            row["target_depth"] = depth
            row["needle"] = needle
            row["needle_pass"] = needle in row["content"].upper()
            b4_rows.append(row)
            print(
                f"[B4] depth={depth} prompt_tok={row['prompt_tokens']} "
                f"pp={row['prefill_tps']:.1f} tok/s tg={row['decode_tps']:.2f} tok/s "
                f"pass={row['needle_pass']} reply={row['content']!r}",
                flush=True,
            )
        results["cases"]["B4"] = {
            "all_pass": all(r["needle_pass"] for r in b4_rows),
            "runs": b4_rows,
        }

    # Optional Q1 greedy parity comparison against a baseline JSON
    if args.parity_against:
        ref = json.loads(open(args.parity_against, encoding="utf-8").read())
        ref_b1 = {r["prompt_id"]: r["content_sha256"] for r in (ref["cases"].get("B1", {}).get("runs") or []) if r.get("repeat") == 1}
        cur_b1 = {r["prompt_id"]: r["content_sha256"] for r in (results["cases"].get("B1", {}).get("runs") or []) if r.get("repeat") == 1}
        parity = {}
        for pid, rhash in ref_b1.items():
            parity[pid] = {"ref": rhash, "cur": cur_b1.get(pid), "match": cur_b1.get(pid) == rhash}
        results["Q1_parity"] = parity
        ok = all(v["match"] for v in parity.values())
        print(f"[Q1] greedy parity: {'PASS' if ok else 'DIFF'} {parity}", flush=True)

    print("\n| Case | Decode tok/s (median [min-max]) | Prefill tok/s (median) | Hit Rate | VRAM Experts |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for cname, data in results["cases"].items():
        if cname == "B4":
            for r in data["runs"]:
                print(
                    f"| B4@{r['target_depth']} ({r['prompt_tokens']}t, {'PASS' if r['needle_pass'] else 'FAIL'}) "
                    f"| {r['decode_tps']:.2f} | {r['prefill_tps']:.1f} | {r['expert_hit_rate']} | {r['vram_experts']}/{r['total_experts']} |"
                )
        else:
            dt = data["decode_tps"]
            pt = data["prefill_tps"]
            print(
                f"| {cname} | {dt['median']:.2f} [{dt['min']:.2f}-{dt['max']:.2f}] "
                f"| {pt['median']:.1f} | {data['expert_hit_rate_median']} | {data['vram_experts']}/{data['total_experts']} |"
            )

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(results, fh, indent=2)
            fh.write("\n")
        print(f"\nSaved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
