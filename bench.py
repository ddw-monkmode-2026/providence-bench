#!/usr/bin/env python3
"""
LLM inference benchmarking tool.
"""

import argparse
import json
import os
import sys
import time
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from openai import OpenAI

PROMPTS = {
    "short": "Count from 1 to 20, one number per line.",
    "medium": "Write a detailed explanation of how a combustion engine works, covering the four-stroke cycle, fuel injection, and exhaust. Be thorough.",
    "long": "Write a comprehensive essay on the history of mathematics from ancient Babylon through the development of calculus. Cover major civilizations, key figures, and breakthrough discoveries.",
}

def make_context_prompt(target_tokens):
    base = "The following is background context for a question. Please read carefully.\n\n"
    filler = "In the study of complex systems, researchers have found that emergent properties arise from the interactions of simpler components, leading to behaviors that cannot be predicted from individual elements alone. "
    n = max(1, (target_tokens * 4 - len(base)) // len(filler))
    return base + filler * n + "\n\nBased on the above context, provide a brief 2-sentence summary of the key theme."


class BenchmarkResult:
    def __init__(self, name, params):
        self.name = name
        self.params = params
        self.measurements = []

    def add(self, prompt_tokens, completion_tokens, total_time, ttft=None):
        self.measurements.append({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_time": total_time,
            "ttft": ttft,
            "tokens_per_second": completion_tokens / total_time if total_time > 0 else 0,
        })

    def summary(self):
        if not self.measurements:
            return {"name": self.name, "params": self.params, "error": "no measurements"}
        tps = [m["tokens_per_second"] for m in self.measurements]
        ttft_vals = [m["ttft"] for m in self.measurements if m["ttft"] is not None]
        times = [m["total_time"] for m in self.measurements]
        result = {
            "name": self.name, "params": self.params,
            "iterations": len(self.measurements),
            "throughput_tps": {
                "mean": statistics.mean(tps), "median": statistics.median(tps),
                "min": min(tps), "max": max(tps),
                "stdev": statistics.stdev(tps) if len(tps) > 1 else 0,
            },
            "total_time_s": {"mean": statistics.mean(times), "median": statistics.median(times)},
        }
        if ttft_vals:
            result["ttft_s"] = {
                "mean": statistics.mean(ttft_vals), "median": statistics.median(ttft_vals),
                "min": min(ttft_vals), "max": max(ttft_vals),
            }
        return result


class LLMBenchmark:
    def __init__(self, base_url, model, api_key="not-needed"):
        self.base_url = base_url
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        try:
            models = self.client.models.list()
            print(f"Connected to: {base_url}")
            print(f"Model: {model}")
        except Exception as e:
            print(f"ERROR: Cannot connect to {base_url}: {e}")
            sys.exit(1)

    def _timed_completion(self, prompt, max_tokens, temperature=0.1):
        start = time.perf_counter()
        ttft = None
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=temperature,
            stream=True, stream_options={"include_usage": True},
        )
        completion_tokens = 0
        prompt_tokens = 0
        for chunk in stream:
            if ttft is None and chunk.choices and chunk.choices[0].delta.content:
                ttft = time.perf_counter() - start
            if chunk.usage:
                prompt_tokens = chunk.usage.prompt_tokens
                completion_tokens = chunk.usage.completion_tokens
        total_time = time.perf_counter() - start
        return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "total_time": total_time, "ttft": ttft}

    def _warmup(self):
        print("  Warming up...", end=" ", flush=True)
        self._timed_completion("Say hello.", max_tokens=10)
        print("done")

    def bench_throughput(self, iterations=3):
        print("\n--- Throughput vs Output Length ---")
        self._warmup()
        output_lengths = [50, 100, 200, 400, 700]
        results = []
        for max_tokens in output_lengths:
            bench = BenchmarkResult(f"throughput_{max_tokens}tok", {"max_tokens": max_tokens})
            print(f"\n  max_tokens={max_tokens}:")
            for i in range(iterations):
                r = self._timed_completion(PROMPTS["medium"], max_tokens=max_tokens)
                bench.add(**r)
                tps = r["completion_tokens"] / r["total_time"]
                print(f"    [{i+1}/{iterations}] {r['completion_tokens']} tok in {r['total_time']:.2f}s = {tps:.1f} tok/s (TTFT: {r['ttft']:.3f}s)")
            s = bench.summary()
            results.append(s)
            print(f"  -> Mean: {s['throughput_tps']['mean']:.1f} tok/s")
        return results

    def bench_context_scaling(self, iterations=2):
        print("\n--- Throughput vs Context Length ---")
        self._warmup()
        context_sizes = [64, 256, 512, 1024, 2048, 3072]
        results = []
        for ctx in context_sizes:
            prompt = make_context_prompt(ctx)
            bench = BenchmarkResult(f"context_{ctx}tok", {"context_tokens": ctx, "max_tokens": 100})
            print(f"\n  context~{ctx} tokens:")
            for i in range(iterations):
                r = self._timed_completion(prompt, max_tokens=100)
                bench.add(**r)
                tps = r["completion_tokens"] / r["total_time"]
                print(f"    [{i+1}/{iterations}] {r['prompt_tokens']} in / {r['completion_tokens']} out = {tps:.1f} tok/s (TTFT: {r['ttft']:.3f}s)")
            s = bench.summary()
            results.append(s)
            print(f"  -> Mean: {s['throughput_tps']['mean']:.1f} tok/s, TTFT: {s['ttft_s']['mean']:.3f}s")
        return results

    def bench_concurrency(self, iterations=2):
        print("\n--- Concurrency Scaling ---")
        self._warmup()
        levels = [1, 2, 4, 8, 16]
        results = []
        for n in levels:
            bench = BenchmarkResult(f"concurrent_{n}", {"concurrent_requests": n, "max_tokens": 200})
            print(f"\n  concurrent={n}:")
            for it in range(iterations):
                start = time.perf_counter()
                rr = []
                with ThreadPoolExecutor(max_workers=n) as ex:
                    futures = [ex.submit(self._timed_completion, PROMPTS["medium"], 200) for _ in range(n)]
                    for f in as_completed(futures):
                        rr.append(f.result())
                wall = time.perf_counter() - start
                total_tok = sum(r["completion_tokens"] for r in rr)
                agg_tps = total_tok / wall
                bench.add(
                    prompt_tokens=sum(r["prompt_tokens"] for r in rr),
                    completion_tokens=total_tok, total_time=wall,
                    ttft=max(r["ttft"] for r in rr if r["ttft"]),
                )
                print(f"    [{it+1}/{iterations}] {total_tok} tok in {wall:.2f}s = {agg_tps:.1f} agg tok/s")
            s = bench.summary()
            results.append(s)
            print(f"  -> Aggregate: {s['throughput_tps']['mean']:.1f} tok/s")
        return results

    def bench_ttft(self, iterations=5):
        print("\n--- Time to First Token ---")
        self._warmup()
        sizes = [64, 256, 512, 1024, 2048]
        results = []
        for ctx in sizes:
            prompt = make_context_prompt(ctx)
            bench = BenchmarkResult(f"ttft_{ctx}tok", {"context_tokens": ctx, "max_tokens": 10})
            print(f"\n  context~{ctx} tokens:")
            for i in range(iterations):
                r = self._timed_completion(prompt, max_tokens=10)
                bench.add(**r)
                if r["ttft"]:
                    print(f"    [{i+1}/{iterations}] TTFT: {r['ttft']*1000:.1f}ms (prompt: {r['prompt_tokens']} tok)")
            s = bench.summary()
            results.append(s)
            if "ttft_s" in s:
                print(f"  -> Median TTFT: {s['ttft_s']['median']*1000:.1f}ms")
        return results


def get_system_info():
    import subprocess
    info = {"timestamp": datetime.now().isoformat()}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            parts = r.stdout.strip().split(", ")
            info["gpu"] = {"name": parts[0], "vram_mb": int(parts[1]), "driver": parts[2]}
    except Exception:
        info["gpu"] = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    info["cpu"] = line.split(":")[1].strip()
                    break
    except Exception:
        info["cpu"] = "unknown"
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if "MemTotal" in line:
                    info["ram_gb"] = round(int(line.split()[1]) / 1024 / 1024, 1)
                    break
    except Exception:
        pass
    return info


def main():
    parser = argparse.ArgumentParser(description="LLM inference benchmark")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", "-o", type=str, default=None)
    parser.add_argument("--tests", nargs="+",
                        choices=["throughput", "context", "concurrency", "ttft"],
                        default=["throughput", "context", "concurrency", "ttft"])
    args = parser.parse_args()

    iters = 2 if args.quick else 3
    ttft_iters = 3 if args.quick else 5

    print("=" * 50)
    print("  providence-bench: LLM Inference Benchmark")
    print("=" * 50)

    sysinfo = get_system_info()
    print(f"  GPU: {sysinfo.get('gpu', {}).get('name', '?')}")
    print(f"  CPU: {sysinfo.get('cpu', '?')}")
    print(f"  RAM: {sysinfo.get('ram_gb', '?')} GB")

    b = LLMBenchmark(args.base_url, args.model)
    all_results = []

    if "throughput" in args.tests:
        all_results.extend(b.bench_throughput(iterations=iters))
    if "context" in args.tests:
        all_results.extend(b.bench_context_scaling(iterations=iters))
    if "concurrency" in args.tests:
        all_results.extend(b.bench_concurrency(iterations=iters))
    if "ttft" in args.tests:
        all_results.extend(b.bench_ttft(iterations=ttft_iters))

    print("\n" + "=" * 50)
    print("  RESULTS SUMMARY")
    print("=" * 50)
    for r in all_results:
        if "error" in r:
            continue
        t = r["throughput_tps"]
        line = f"  {r['name']:30s}  {t['mean']:7.1f} tok/s (+-{t['stdev']:.1f})"
        if "ttft_s" in r:
            line += f"  TTFT: {r['ttft_s']['median']*1000:.0f}ms"
        print(line)

    output_data = {"system": sysinfo, "model": args.model, "results": all_results}
    if args.output:
        outfile = args.output
    else:
        outfile = f"bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(outfile, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nResults saved to {outfile}")


if __name__ == "__main__":
    main()
