"""H2.3. Numerical controls around the two real MOSS text blocks, no image blocks."""

from __future__ import annotations

import statistics
import time
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy

import torch

import moss_downstream as gd

MODES = ("bf16", "fp32_same", "fp32_raw", "rounded", "fp16_same")
GIB = 2**30


@contextmanager
def ieee():
    # Only inside this independent process. SDPA receives the actual tensor dtype.
    if not torch.cuda.is_available():
        yield
        return
    backend = torch.backends.cuda.matmul
    before = backend.fp32_precision
    conv = torch.backends.cudnn.conv
    saved = conv.fp32_precision
    try:
        backend.fp32_precision = "ieee"
        conv.fp32_precision = "ieee"
        with torch.autocast("cuda", enabled=False):
            yield
    finally:
        conv.fp32_precision = saved
        backend.fp32_precision = before


def measure(fn, n=8):
    # Include input copy and output clone. Timing never contributes predictions.
    for _ in range(3):
        fn()
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000 / n)
    return statistics.median(times)


class Replay:
    """A fixed-shape CUDA graph. Clone the output before advancing the graph."""

    def __init__(self, fn, x):
        self.x = x.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(self.x)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.y = fn(self.x)

    def __call__(self, x):
        self.x.copy_(x)
        self.graph.replay()
        return self.y.clone()


class Reader:
    def __init__(self, text, rope, *, auto=True, reserve=10, hot=()):
        self.modules = {
            torch.bfloat16: text,
            torch.float32: deepcopy(text).float(),
            torch.float16: deepcopy(text).half(),
        }
        self.rope, self.auto, self.reserve = rope, auto, reserve
        self.rope_cache, self.paths, self.stats = {}, {}, []
        self.hot = set(hot)
        self.counts = Counter()
        self.ngraphs = 0
        self.rejections = []

    def position(self, n, device):
        if n not in self.rope_cache:
            _, _, h, w = gd._shape()
            raw = self.rope(h, w, n, device)[:, h * w :].clone()
            if raw.dtype != torch.float32:
                raise RuntimeError("Expected original FP32 RoPE, received " + str(raw.dtype))
            self.rope_cache[n] = raw
        return self.rope_cache[n]

    def _input(self, x, mode):
        pos = self.position(x.shape[1], x.device)
        if mode == "fp32_raw":
            return x.float(), pos
        dtype = {"bf16": torch.bfloat16, "fp16_same": torch.float16, "fp32_same": torch.float32}[mode]
        # Match H2 before comparing arithmetic paths, including BF16 RoPE rounding.
        return x.bfloat16().to(dtype), pos.bfloat16().to(dtype)

    def plain(self, x, mode):
        t, pos = self._input(x, mode)
        return self.modules[t.dtype](t, pos).float()

    def _free(self):
        return torch.cuda.mem_get_info()[0] / GIB

    def _tune(self, mode, x):
        # Never pad or join sentence dimensions. The benchmark samples true reference inputs.
        n = x.shape[1]
        base = lambda v: self.plain(v, mode)
        count, method, call = 1, "single", base
        if (
            not self.auto
            or not x.is_cuda
            or n not in self.hot
            or len(x) < 8
            or self._free() < self.reserve + 1
        ):
            return count, method, call
        a = x[:8].contiguous()
        ref = torch.cat([base(v[None]) for v in a])
        serial = measure(lambda: base(a[:1]))
        best = serial
        record = dict(mode=mode, tokens=n, serial_ms=serial, candidates=[])

        def consider(k, tag, runner):
            nonlocal best, method, call, count
            r = dict(name=tag, batch=k)
            record["candidates"].append(r)
            try:
                fn = runner()
                y = torch.cat([fn(chunk) for chunk in a.split(k)])
                r["exact"] = torch.equal(ref, y) and torch.equal(fn(a[-k:]), ref[-k:])
                if not r["exact"]:
                    return
                ms = measure(lambda: fn(a[:k])) / k
                r.update(ms_per_sentence=ms, free_gib=self._free())
                if r["free_gib"] >= self.reserve and ms < best and ms < serial * 0.95:
                    count, method, call, best = k, tag, fn, ms
            except (RuntimeError, ValueError) as exc:
                r["error"] = str(exc)[:260]
                torch.cuda.empty_cache()

        for k in (8, 4):
            consider(k, "batch", lambda: base)
        if self.ngraphs < 18 and self._free() > self.reserve + 2:
            k = count
            consider(k, "graph", lambda: Replay(base, a[:k]))
            self.ngraphs += int(method == "graph")
        record.update(selected=method, batch=count, selected_ms=best)
        self.stats.append(record)
        print(f"  {mode} L={n} · {method} B={count}, {serial:.3f} → {best:.3f} ms/句", flush=True)
        return count, method, call

    def same_length(self, x, mode):
        # One independently checked sentinel on each invocation in addition to tuning.
        key = (mode, x.shape[1])
        single = lambda v: self.plain(v, mode)
        if key not in self.paths:
            self.paths[key] = self._tune(mode, x)
        k, method, fn = self.paths[key]
        if method != "single":
            try:
                if self._free() < self.reserve:
                    raise ValueError("free memory below reserve")
                values = [
                    fn(chunk) if len(chunk) == k else torch.cat([single(t[None]) for t in chunk])
                    for chunk in x.split(k)
                ]
                y = torch.cat(values)
                if not torch.equal(y[:1], single(x[:1])):
                    raise ValueError("sentinel mismatch")
                self.counts[method] += len(x) // k * k
                self.counts["single"] += len(x) % k
                return y
            except (RuntimeError, ValueError) as exc:
                self.paths[key] = (1, "single", single)
                self.rejections.append(dict(mode=mode, n=x.shape[1], reason=str(exc)[:260]))
                print(f"  {mode} L={x.shape[1]} 降级逐句，当前桶重算", flush=True)
        self.counts["single"] += len(x)
        return torch.cat([single(t[None]) for t in x])

    def execute(self, x):
        out = {m: self.same_length(x, m) for m in ("bf16", "fp32_same", "fp32_raw", "fp16_same")}
        out["rounded"] = out["fp32_same"].bfloat16().float()
        return out


def build(exp, **kwargs):
    dit = gd._component(exp, "transformer")
    text, rope = dit.text_embedder, dit.rope
    if text.proj.weight.dtype != torch.bfloat16 or len(text.blocks) != 2:
        raise RuntimeError("Refiner 版本或权重精度不符")
    del dit
    gd._release(torch)
    return Reader(text, rope, **kwargs)
