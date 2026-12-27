"""Protocol tests with real BF16 buffers and an in-memory receiver. No server or GPU required."""

from __future__ import annotations

import argparse
import mmap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import sample_conditioning as client
import torch
from safetensors.torch import load_file, save_file


class Receiver:
    def __init__(self):
        self.calls = []
        self.regions = {}
        self.payloads = []

    def allocate(self, server, size):
        assert server is self
        name = str(len(self.regions))
        region = client.Region.__new__(client.Region)
        region.payload = 64
        region.info = {"name": name}
        region.map = mmap.mmap(-1, 64 + size)
        self.regions[name] = region
        return region

    def call(self, method, params):
        self.calls.append((method, params))
        if method == "encode_text":
            return {"conditionings": [{"id": "enc-" + s} for s in params["prompts"]]}
        if method != "conditioning_import":
            raise AssertionError(method)
        region = self.regions[params["shm"]]
        self.payloads.append(
            region.read(region.payload, len(region.map) - region.payload)
        )
        return {"id": len(self.payloads), "tokens": params["shape"][0]}


def exercise(path):
    ref = load_file(str(path))
    server = Receiver()
    with patch.object(client, "scratch", server.allocate):
        out = client.conditions(server, NS(conditioning_pair=str(path)))
    if [k for k, v in server.calls] != ["conditioning_import"] * 2:
        raise AssertionError("unexpected encoder use")
    for i, key in enumerate(("positive", "negative")):
        target = ref[key]
        request = server.calls[i][1]
        assert request == dict(shm=str(i), dtype="bf16", shape=list(target.shape))
        assert out[i] == {"id": i + 1, "tokens": len(target)}
        assert server.regions[str(i)].map.closed
        assert (
            server.payloads[i]
            == target.contiguous().view(torch.uint8).numpy().tobytes()
        )
    return [len(x) for x in server.payloads]


class TestConditioning(unittest.TestCase):
    def test_pair(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "pair.safetensors"
            save_file(
                {
                    "positive": torch.randn(11, 4096).bfloat16(),
                    "negative": torch.randn(10, 4096).bfloat16(),
                },
                str(path),
            )
            self.assertEqual(exercise(path), [11 * 8192, 10 * 8192])

    def test_reject(self):
        server = Receiver()
        for bad in (
            torch.zeros(10, 4096),
            torch.zeros(10, 1).bfloat16(),
            torch.zeros(0, 4096).bfloat16(),
            torch.full((10, 4096), float("nan")).bfloat16(),
        ):
            with self.assertRaises(ValueError):
                client.import_tensor(server, bad)
        with (
            patch.object(
                client, "load_file", return_value={"conditioning": torch.zeros(1, 4096)}
            ),
            self.assertRaises(ValueError),
        ):
            client.conditions(server, NS(conditioning_pair="bad"))
        self.assertFalse(server.calls)

    def test_previous_modes(self):
        server = Receiver()
        ns = NS(
            conditioning_pair=None, conditioning=None, engine_prompt="a", negative=None
        )
        self.assertEqual(
            client.conditions(server, ns), ({"id": "enc-a"}, {"id": "enc-"})
        )
        ns.conditioning = "file"
        ns.negative = "n"
        with (
            patch.object(client, "scratch", server.allocate),
            patch.object(
                client,
                "load_file",
                return_value={"conditioning": torch.randn(20, 4096).bfloat16()},
            ),
        ):
            self.assertEqual(
                client.conditions(server, ns),
                ({"id": 1, "tokens": 20}, {"id": "enc-n"}),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path)
    a = p.parse_args()
    if a.file:
        print("Actual external tensor bytes:", exercise(a.file))
    unittest.main(argv=["test_conditioning_pair"])
