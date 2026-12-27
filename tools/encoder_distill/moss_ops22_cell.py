"""Snapshot of inference definitions from moss_encoder_distill.ipynb, without setup or training."""

ALLOW_LIQUID_CODE = False
MAX_TOKENS = 4096

import json


from pathlib import Path

PREFIX = '<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n'


def moss_text(prompt):
    # Matches src/tokenizer/qwen_bpe.cpp:format_moss_prompt, including negative prompts.
    text = prompt.strip()
    if text.startswith('<tool_response>') and text.endswith('</tool_response>'):
        raise ValueError('MOSS rejects a tool response as the only user prompt')
    return PREFIX + text + SUFFIX


def checked_offsets(text, spans):
    offsets = [tuple(span) for span in spans]
    for a, b in offsets:
        if not 0 <= a <= b <= len(text):
            raise ValueError('Expected offsets in Unicode characters, not bytes')
    return offsets


def token_links(text, target, source):
    """Sparse character overlap, one normalized row per MOSS token, no teacher hidden states."""
    # Byte-fallback tokens can share spans. Ignore added BOS/EOS with empty offsets.
    by_char = [[] for _ in text]
    valid = []
    for j, (a, b) in enumerate(checked_offsets(text, source)):
        if b > a:
            valid.append(j)
            for k in range(a, b):
                by_char[k].append(j)
    if not valid:
        raise ValueError('No usable student offsets')
    links = []
    for i, (a, b) in enumerate(checked_offsets(text, target)):
        if a == b:
            raise ValueError('Unexpected zero-length MOSS token; check add_special_tokens=False')
        weights = {}
        for k in range(a, b):
            ids = by_char[k]
            if not ids and not text[k].isspace():
                raise ValueError(f'Student tokenizer lost non-whitespace at character {k}')
            for j in ids:
                weights[j] = weights.get(j, 0.0) + 1 / len(ids)
        if not weights:
            # A tokenizer may trim an entire whitespace-only token.
            nearest = min(valid, key=lambda j: max(source[j][0]-b, a-source[j][1], 0))
            weights[nearest] = 1.0
        mass = sum(weights.values())
        links.extend((i, j, w / mass) for j, w in weights.items())
    return links


import hashlib
import os


import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tqdm.auto import tqdm

MODELS = {
    'teacher': ('OpenMOSS-Team/MOSS-Image-Base', '85975793d8b3d432f1b6e27f352abaa4c2a4c0d3', 4096),
    'liquid230': ('LiquidAI/LFM2.5-Encoder-230M', '0b649ad0c684378b03d4d8304f7577a662ab89bc', 1024),
    'liquid350': ('LiquidAI/LFM2.5-Encoder-350M', 'b886781f7c6f10ca9b7096e21b83e30a073c2f39', 1024),
    'gemma2': ('google/embeddinggemma-2', 'f9972ac22e696a105c482202646979e33e4b5a1e', 768),
}
# Change when changing tokenization, feature extraction or overlap semantics.
FEATURE_VERSION = 'moss-offset-v1'
ADAPTER_VERSION = 'residual-v1'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def atomic(path, write):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + '.part')
    write(temp)
    os.replace(temp, path)


def record(path, value):
    atomic(path, lambda p: p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8'))


def dump_tensors(path, tensors, metadata=None):
    atomic(path, lambda p: save_file(tensors, str(p), metadata=metadata))


def model_spec(name):
    repo, revision, dim = MODELS[name]
    return dict(name=name, repo=repo, revision=revision, dim=dim)


def model_args(name):
    spec = model_spec(name)
    remote = name.startswith('liquid')
    if remote and not ALLOW_LIQUID_CODE:
        raise PermissionError('Loading Liquid requires consent to execute the pinned modeling code')
    return dict(revision=spec['revision'], trust_remote_code=remote)


def load_tokenizer(name):
    from transformers import AutoTokenizer
    kwargs = model_args(name)
    if name == 'teacher':
        kwargs['subfolder'] = 'tokenizer'
    tok = AutoTokenizer.from_pretrained(MODELS[name][0], use_fast=True, **kwargs)
    if not tok.is_fast:
        raise RuntimeError(f'{name} needs a fast tokenizer with character offsets')
    return tok


def load_encoder(name):
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM
    repo = MODELS[name][0]
    kwargs = model_args(name)
    if name == 'teacher':
        kwargs['subfolder'] = 'text_encoder'
    if name == 'gemma2':
        cfg = AutoConfig.from_pretrained(repo, **kwargs)
        cfg.audio_config = cfg.vision_config = None
        kwargs['config'] = cfg
    # Liquid stores tensors under lfm2.*, not the Transformers base-class prefix model.*.
    # Load the exact checkpoint class and discard its tied MLM head before inference.
    loader = AutoModelForMaskedLM if name.startswith('liquid') else AutoModel
    model, info = loader.from_pretrained(repo, dtype=torch.bfloat16, device_map={'': DEVICE},
                                         output_loading_info=True, **kwargs)
    if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
        raise RuntimeError(f'{name}: incomplete pretrained weights: {str(info)[:500]}')
    if name.startswith('liquid'):
        model = model.lfm2
    elif name == 'gemma2':
        model = model.language_model
    return model.eval().requires_grad_(False)


def tokenize(tok, name, text):
    result = tok(text, add_special_tokens=name != 'teacher', return_offsets_mapping=True, truncation=False)
    ids = result['input_ids']
    if not 0 < len(ids) <= MAX_TOKENS:
        raise ValueError(f'{name}: got {len(ids)} tokens; shorten the prompt instead of silently truncating')
    return ids, checked_offsets(text, result['offset_mapping'])


def encode_row(model, name, ids):
    x = torch.tensor([ids], device=DEVICE, dtype=torch.long)
    kwargs = {} if name == 'gemma2' else {'use_cache': False}
    with torch.no_grad():
        row = model(input_ids=x, attention_mask=torch.ones_like(x), **kwargs).last_hidden_state[0]
    if row.shape != (len(ids), MODELS[name][2]) or not torch.isfinite(row).all():
        raise ValueError(f'{name}: invalid feature tensor {tuple(row.shape)}')
    return row.to('cpu', dtype=torch.bfloat16).contiguous()


def resample(row, links, length):
    # Combine repeated byte pieces in FP32; keep the output on the teacher token grid.
    i, j, weights = zip(*links)
    out = torch.zeros(length, row.size(1), dtype=torch.float32)
    out.index_add_(0, torch.tensor(i), row[list(j)].float() * torch.tensor(weights)[:, None])
    return out.to(row.dtype)


VARIANTS = ('dense', 'moe', 'ngram', 'moe-ngram')


def ffn(width, inner):
    return nn.Sequential(nn.Linear(width, inner, bias=False), nn.SiLU(), nn.Linear(inner, width, bias=False))


class RoutedBlock(nn.Module):
    def __init__(self, width, count, k):
        super().__init__()
        self.router = nn.Linear(width, count, bias=False)
        self.shared = ffn(width, width)
        self.experts = nn.ModuleList(ffn(width, width) for _ in range(count))
        self.k = k

    def forward(self, x):
        prob = self.router(x).float().softmax(-1)
        weights, ids = prob.topk(self.k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        result = self.shared(x)
        # Gather only selected tokens; the auxiliary loss keeps cold experts trainable.
        for index, expert in enumerate(self.experts):
            token, slot = (ids == index).nonzero(as_tuple=True)
            if token.numel():
                update = expert(x[token]) * weights[token, slot, None]
                result = result.index_add(0, token, update)
        load = F.one_hot(ids, len(self.experts)).float().mean((0, 1))
        balance = len(self.experts) * (load * prob.mean(0)).sum()
        return result, balance, load


class Adapter(nn.Module):
    """One residual block, with matched active FFN width (one shared + k routed)."""
    def __init__(self, cfg):
        super().__init__()
        if cfg['version'] != ADAPTER_VERSION or cfg['variant'] not in VARIANTS:
            raise ValueError('Unknown adapter architecture')
        w, k = cfg['width'], cfg['k']
        self.moe = 'moe' in cfg['variant']
        self.stem = nn.Sequential(nn.LayerNorm(cfg['in_dim']), nn.Linear(cfg['in_dim'], w))
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, cfg['out_dim'])
        self.block = RoutedBlock(w, cfg['experts'], k) if self.moe else ffn(w, w*(k+1))
        self.grams = None
        if 'ngram' in cfg['variant']:
            self.grams = nn.Embedding(cfg['buckets']+1, 64, padding_idx=0)
            self.gram_proj = nn.Linear(128, w, bias=False)

    def forward(self, x, grams):
        h = self.stem(x.float())
        if self.grams is not None:
            h = h + self.gram_proj(self.grams(grams).flatten(1))
        if self.moe:
            delta, balance, load = self.block(self.norm(h))
        else:
            delta, balance, load = self.block(self.norm(h)), h.new_zeros(()), None
        return self.head(h + delta), balance, load
