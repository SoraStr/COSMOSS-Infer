"""Paired, local interventions on frozen MOSS. Only the positive pass is hooked."""

import time
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from safetensors.torch import load_file

from moss_h4_data import HERE, cell, gd, require, restore, runtime, sha
from moss_h4_infer import negative, teacher_conditions
from moss_h4_render import (
    archive,
    check_job,
    checks,
    jobs,
    record,
    spec_for,
    tensor_sha,
)
from moss_h4_score import Judge, evaluate, judge
from moss_h6b import CHECKPOINT
from moss_h9 import base, batch
from moss_h9_grid import grid
from moss_h10_model import TAGS, Controller
from moss_ops4_probe import differences

SEED = 9511
STARTS = [0, 12, 16, 28, 32, 44, 48, 60]
REGIONS = ["number", "noun", "tail", "prefix"]
MASKS = [*REGIONS, "phrases", "suffix"]
LEVELS = ["raw", "ref", "kv"]
H6 = "H6-key"
Q = "Qwen"


def masks(lab):
    owner = lab[:, 0]
    a, b = [torch.where(owner == i)[0].tolist() for i in [1, 2]]
    end = b[-1]
    idx = dict(
        number=[a[0], b[0]],
        noun=[a[-1], b[-1]],
        tail=[end + 2, end + 3],
        prefix=[3, 4],
        phrases=a + b,
        suffix=list(range(end + 2, len(lab) - 7)),
    )
    require(
        idx["tail"] == idx["suffix"][:2]
        and len(set(sum([idx[k] for k in REGIONS], []))) == 8
        and max(idx["prefix"]) < a[0],
        "region overlap",
    )
    return idx


def mix(x, y, ids):
    require(
        x.shape == y.shape and x.dtype == y.dtype and x.device == y.device,
        "swap mismatch",
    )
    z = x.clone()
    z[:, ids] = y[:, ids]
    return z


def forward(net, x, t, cond, *, capture=None, patch=None):
    # K is captured at k_norm, V at its projection, both before image/text mixing.
    offset = x.shape[-2] * x.shape[-1]
    mods = {
        "ref": net.text_embedder,
        "k": net.layers[0].k_norm,
        "v": net.layers[0].proj["v"],
    }
    visits = []

    def hook(name):
        def act(_module, _args, y):
            start = 0 if name == "ref" else offset
            require(y.shape[:2] == (1, start + cond.size(1)), name + " grid")
            visits.append(name)
            if capture is not None:
                capture[name] = y[:, start:].clone()
            if patch is not None and name in patch:
                val = patch[name]
                require(
                    val.shape == y[:, start:].shape and val.dtype == y.dtype,
                    "patch shape",
                )
                return torch.cat((y[:, :start], val), 1) if start else val

        return act

    names = list(mods if capture is not None else patch or {})
    handles = []
    try:
        for name in names:
            handles.append(mods[name].register_forward_hook(hook(name)))
        v = net(x, t, cond).sample.float()
        require(sorted(visits) == sorted(names), "missing/duplicate hook")
        return v
    finally:
        for handle in handles:
            handle.remove()


def moments(pred, ref):
    s = pred.double().flatten(1)
    t = ref.double().flatten(1)
    b = torch.stack(
        [
            t.square().mean(1),
            s.square().mean(1),
            (s * t).mean(1),
            (s - t).square().mean(1),
        ],
        -1,
    )
    require(torch.isfinite(b).all().item(), "non-finite")
    return b.tolist()


def cross_scene(vel):
    result = []
    for lang in ("zh", "en"):
        qs = [v for l, v in vel if l == lang]
        for key in qs[0]:
            z = torch.stack([v[key] for v in qs]).double()
            t = torch.stack([v[Q] for v in qs]).double()
            delta = z - t
            total = delta.square().mean((0, 2))
            common = delta.mean(0).square().mean(1)
            resid = (delta - delta.mean(0)).square().mean((0, 2))
            torch.testing.assert_close(total, common + resid, rtol=1e-9, atol=1e-14)
            result.append(
                dict(
                    lang=lang,
                    arm=key,
                    n=len(qs),
                    total=total.tolist(),
                    common=common.tolist(),
                    residual=resid.tolist(),
                    target=t.square().mean((0, 2)).tolist(),
                )
            )
    return result


def assay(net, x, t, states, regions):
    captures = {}
    v = {}
    for tag, c in states.items():
        d = {"raw": c}
        v[tag] = forward(net, x, t, c, capture=d)
        captures[tag] = d
    for src, dst, direction in [(H6, Q, "toQ"), (Q, H6, "toH")]:
        a, b = captures[src], captures[dst]
        for who in (src, dst):
            check = forward(net, x, t, a["raw"], patch={"ref": captures[who]["ref"]})
            require(torch.equal(v[who], check), "full refiner control")
        check = forward(net, x, t, a["raw"], patch={k: a[k] for k in ("k", "v")})
        require(torch.equal(v[src], check), "self KV control")
        for name, ids in regions.items():
            for level in LEVELS:
                raw = mix(a["raw"], b["raw"], ids) if level == "raw" else a["raw"]
                keys = {"ref": ["ref"], "kv": ["k", "v"], "raw": []}[level]
                patch = {k: mix(a[k], b[k], ids) for k in keys}
                v[direction + "/" + level + "/" + name] = forward(
                    net, x, t, raw, patch=patch
                )
    return captures, v


def quad(net, x, t, states, mask):
    results = [assay(net, x, t, s, mask) for s in states]
    reads = {}
    for name in ("raw", "ref", "k", "v"):
        values = {
            k: differences(
                torch.cat([c[k][name] for c, _ in results]).float().flatten(1)
            )
            for k in states[0]
        }
        reads[name] = {k: moments(v, values[Q]) for k, v in values.items()}
    vel = {
        k: differences(torch.cat([v[k] for _, v in results]).float().flatten(1))
        for k in results[0][1]
    }
    reads["velocity"] = {k: moments(v, vel[Q]) for k, v in vel.items()}
    return reads, {
        k: v for k, v in vel.items() if k in states[0] or k.startswith("toQ/ref/")
    }


def pack(dest, files):
    def write(tmp):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.name)
        with ZipFile(tmp) as z:
            require(
                not z.testzip()
                and len(files) == len(set(z.namelist())) == len(z.namelist()),
                "bad zip",
            )

    cell.atomic(dest, write)


@torch.no_grad()
def conditions(study, root, rows, locks):
    bank = base(study, root, rows)
    gd._release(torch)
    values = {}
    regions = {}
    for r in rows:
        k = r["id"]
        val = bank[k][1]
        require(
            tensor_sha(val) == locks["conditions"][k][H6]
            and tensor_sha(val.bfloat16()) == locks["bf16"][k],
            "H6 input drift " + k,
        )
        values[k] = {H6: val.bfloat16()[None]}
        regions[k] = masks(bank[k][-1])
    for tag in TAGS:
        path = root / "h10-v1" / locks["run"] / tag / "final.safetensors"
        require(gd._digest(path) == locks["weights"][tag], "checkpoint " + tag)
        model = Controller(tag).eval().cuda()
        model.load_state_dict(load_file(str(path)))
        for i in range(0, len(rows), 4):
            q = rows[i : i + 4]
            y = model(*batch(bank, q)[:3])[0].bfloat16()
            for j, row in enumerate(q):
                k = row["id"]
                require(
                    tensor_sha(y[j]) == locks["conditions"][k][tag],
                    "replay " + k + " " + tag,
                )
                values[k][tag] = y[j : j + 1]
        del model
    del bank
    gd._release(torch)
    print("H11 student digests verified, encoding teacher", flush=True)
    targets = teacher_conditions(study, rows)
    for k, y in targets.items():
        require(tensor_sha(y) == locks["conditions"][k][Q], "teacher drift")
        values[k][Q] = y[None].to(study.ctx.DEVICE)
    gd._release(torch)
    return values, regions


def sample(exp, net, noise, raw, ref, neg):
    sched = gd._schedule(exp)
    x = noise.clone()
    for t in sched.timesteps:
        pos = forward(net, x, t, raw, patch={"ref": ref})
        baseline = net(
            x, t, neg, skip_layers=gd.SETTINGS["skip_negative"]
        ).sample.float()
        x = sched.step(
            baseline + gd.SETTINGS["cfg"] * (pos - baseline), t, x, return_dict=False
        )[0]
    return gd._validate(torch, x, gd._shape(), "latent").float().cpu().contiguous()


def extras(imgs, scores, net, rows):
    import random

    path = scores / "extra.json"
    saved = gd._read(path) if path.exists() else {}
    todo = [[], []]
    obj = {r["id"]: r["objects"] for r in rows}
    keys = set()
    for k, r, _, _ in jobs(rows, REGIONS, [SEED]):
        a, b = obj[r]
        keys.add(k)
        row = saved.setdefault(k, {})
        for j, n in enumerate((a, b)):
            if str(j) not in row:
                todo[1].append(
                    (
                        k,
                        str(j),
                        f"How many {n} are visible in this picture? Count each distinct object once. Respond with only a nonnegative integer in digits.",
                    )
                )
        if "order" not in row:
            todo[0].append(
                (
                    k,
                    "order",
                    judge.ASK
                    + f"There are two distinct rows. All {a} occupy the top row, and all {b} occupy the bottom row.",
                )
            )
    for mode, pending in enumerate(todo):
        if pending and net is None:
            net = Judge()
        random.Random(88372 + mode).shuffle(pending)
        for i in range(0, len(pending), 32):
            sub = pending[i : i + 32]
            ans = net.batch(
                [(imgs / "images" / (k + ".png"), q) for k, _, q in sub], ocr=bool(mode)
            )
            for (k, j, _), v in zip(sub, ans, strict=True):
                saved[k][j] = v
            cell.record(path, saved)
            print(
                "order" if not mode else "free",
                i + len(sub),
                "/",
                len(pending),
                flush=True,
            )
    require(
        set(saved) == keys
        and all(set(r) == {"0", "1", "order"} for r in saved.values()),
        "extra counts",
    )
    return path


def execute(exp, root, net, noise, neg, values, regions, rows, info, folder, local):
    probes = folder / "probe.json"
    if not probes.exists():
        records = []
        vel = []
        for i in range(0, len(rows), 4):
            q = rows[i : i + 4]
            r = q[0]
            mask = regions[r["id"]]
            require(all(regions[item["id"]] == mask for item in q), "unstable mask")
            raw, part = quad(
                net,
                noise,
                gd._schedule(exp).timesteps[0],
                [values[item["id"]] for item in q],
                mask,
            )
            records.append(
                dict(
                    id=r["id"], lang=r["lang"], form=r["form"], masks=mask, measure=raw
                )
            )
            vel.append((r["lang"], part))
            print("H11 probe", len(records), "/", len(rows) // 4, flush=True)
        cell.record(probes, dict(spec=info, records=records, scene=cross_scene(vel)))
        del vel
    doc = gd._read(probes)
    require(
        doc["spec"] == info and len(doc["records"]) == len(rows) // 4, "bad probe cache"
    )
    dest = local / "H11-probe.json"
    cell.atomic(dest, lambda tmp: tmp.write_bytes(probes.read_bytes()))
    print("H11_PROBE", gd._digest(dest), flush=True)
    subset = [rows[i + j] for i in STARTS for j in range(4)]
    patched = {}
    for r in subset:
        k = r["id"]
        src = gd._refine(net, values[k][H6])
        donor = gd._refine(net, values[k][Q])
        patched[k] = {a: mix(src, donor, regions[k][a])[0] for a in REGIONS}
    opts = NS(seeds=[SEED], split="dev")
    labels = {
        a: dict(
            experiment=folder.name,
            region=a,
            interface="refiner",
            probe=gd._digest(probes),
        )
        for a in REGIONS
    }
    spec = spec_for(exp, subset, labels, patched, neg, opts)
    require(spec["schedule"] == info["schedule"], "schedule mismatch")
    run = cell.signature(spec)
    imgs = root / spec["version"] / run
    sub = imgs / "images"
    sub.mkdir(parents=True, exist_ok=True)
    record(imgs / "manifest.json", spec)
    files = jobs(subset, REGIONS, [SEED])
    nonce = tensor_sha(noise)
    pending = [j for j in files if not check_job(sub, j[0], run, nonce)]
    print("H11 images pending", len(pending), "/", len(files), flush=True)
    if pending:
        vae = gd._component(exp, "vae")
        for idx, (key, k, seed, arm) in enumerate(pending, 1):
            start = time.monotonic()
            z = sample(exp, net, noise, values[k][H6], patched[k][arm][None], neg)
            im = gd._decode(exp, vae, z).convert("RGB")
            path = sub / (key + ".png")
            cell.atomic(
                path, lambda tmp, im=im: im.save(tmp, format="PNG", compress_level=2)
            )
            cell.record(
                sub / (key + ".json"),
                dict(
                    key=key,
                    run=run,
                    id=k,
                    seed=seed,
                    arm=arm,
                    noise=nonce,
                    latent=tensor_sha(z),
                    sha=gd._digest(path),
                    seconds=time.monotonic() - start,
                ),
            )
            if idx == 1 or idx % 4 == 0 or idx == len(pending):
                print("H11 images", idx, "/", len(pending), flush=True)
    require(all(check_job(sub, k, run, nonce) for k, *_ in files), "incomplete renders")
    images = local / f"H4-dev-{run[:10]}.zip"
    archive(imgs, files, images)
    return imgs, images, subset, probes


@torch.no_grad()
def main(args, extra):
    require(not extra, "unexpected args")
    proto = gd._read(HERE / "h11protocol.json")
    locks = proto["locks"]
    root = args.root
    local = Path("/content")
    study = restore(root)
    exp = study.run_h1.exp
    rows = grid(False)
    checks(rows, study, root)
    require(sha(rows) == locks["dev"] and len(rows) == 64, "wrong grid")
    exp.manifest = locks["schedule"]
    schedule = gd._schedule(exp)
    require(
        float(schedule.timesteps[0]) == 1000.0 and len(schedule.timesteps) == 20,
        "unexpected schedule",
    )
    device = exp.ctx.DEVICE
    noise = torch.randn(
        gd._shape(),
        device="cpu",
        generator=torch.Generator(device="cpu").manual_seed(SEED),
        dtype=torch.float32,
    ).to(device)
    neg = negative(root)[None].to(device)
    require(
        tensor_sha(noise) == locks["noise"] and tensor_sha(neg) == locks["empty"],
        "H9 input mismatch",
    )
    info = dict(
        version="h11-execution-v2",
        code={p.name: gd._digest(p) for p in HERE.glob("moss_*.py")},
        protocol=proto["sha"],
        locks=sha(locks),
        runtime=runtime(),
        seed=SEED,
        schedule=exp.manifest,
        pipeline=gd.PIPELINE_SHA256,
        noise=locks["noise"],
        empty=locks["empty"],
        checkpoint=CHECKPOINT,
    )
    folder = root / info["version"] / cell.signature(info)
    folder.mkdir(parents=True, exist_ok=True)
    record(folder / "manifest.json", info)
    print("H11", folder.name, "checking inputs", flush=True)
    values, regions = conditions(study, root, rows, locks)
    print("H11 all conditions checked", flush=True)
    net = gd._component(exp, "transformer")
    imgs, images, subset, probes = execute(
        exp, root, net, noise, neg, values, regions, rows, info, folder, local
    )
    del net, values
    gd._release(torch)
    scores, judge_net = evaluate(root, imgs.name, 16)
    counts = extras(imgs, scores, judge_net, subset)
    rating = scores / f"H4-scores-{scores.name[:10]}.zip"
    dest = local / "H11-execution.zip"
    pack(dest, [probes, images, rating, counts])
    cell.atomic(folder / dest.name, lambda tmp: tmp.write_bytes(dest.read_bytes()))
    require(
        gd._digest(folder / dest.name) == gd._digest(dest), "Drive archive mismatch"
    )
    print("H11_RESULT", gd._digest(dest), imgs.name, scores.name, flush=True)
