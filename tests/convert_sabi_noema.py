#!/usr/bin/env python3
"""sabicap/sabi-noema-1.5 (Qwen3.8-27B + LoopRes R=2) bf16 -> an MLX pack in
mlx-lm's qwen3_5 layout with `loopres_adapter/` preserved unquantized.

    model.language_model.*            -> language_model.model.*
    lm_head.weight                    -> language_model.lm_head.weight
    linear_attn.conv1d.weight [C,1,K] -> [C,K,1]
    model.visual.*                    -> vision_tower.* (dense; patch_embed.proj as OTHWC)
    loopres_adapter/*                 -> copied verbatim (23 FP32-at-load router tensors)

The trunk's Gemma-style RMSNorms compute `x * (1 + w)`, so `+1.0` is folded into the stored
weights (`linear_attn.norm.weight` is a plain weight and left untouched). Every 2-D language
model weight whose input dimension is a multiple of `--group-size` is affine-quantized at
`--bits` (default 8, group 64); `--bits 16` writes a bf16 MLX pack.

    python3 tests/convert_sabi_noema.py \
        --src ~/.models/sabicap/sabi-noema-1.5 \
        --dst ~/.models/sabicap/sabi-noema-1.5-MLX-8bit [--bits 8] [--group-size 64]
"""

import argparse
import json
import os
import shutil
import sys

import mlx.core as mx

SHARD_BYTES = 5 * 1024 ** 3
COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "LICENSE",
)
NORM_FOLD_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "language_model.model.norm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
)


def rename(key: str) -> str:
    if key.startswith("model.language_model."):
        return "language_model.model." + key[len("model.language_model.") :]
    if key == "lm_head.weight":
        return "language_model.lm_head.weight"
    if key.startswith("model.visual."):
        return "vision_tower." + key[len("model.visual.") :]
    raise SystemExit(f"unexpected tensor {key}")


def convert_tensor(key: str, arr: mx.array) -> tuple[str, mx.array]:
    name = rename(key)
    if name.startswith("language_model.") and arr.dtype == mx.float32:
        arr = arr.astype(mx.bfloat16)
    if name.endswith("linear_attn.conv1d.weight") and arr.ndim == 3 and arr.shape[1] == 1:
        return name, arr.transpose(0, 2, 1)
    if name.endswith(NORM_FOLD_SUFFIXES) and arr.ndim == 1:
        return name, (arr.astype(mx.float32) + 1.0).astype(mx.bfloat16)
    if name == "vision_tower.patch_embed.proj.weight" and arr.ndim == 5 and arr.shape[1] == 3:
        return name, arr.transpose(0, 2, 3, 4, 1)
    return name, arr


def bits_for(name: str, arr: mx.array, args: argparse.Namespace) -> int | None:
    if args.bits >= 16 or name.startswith("vision_tower."):
        return None
    if arr.ndim < 2 or not name.endswith(".weight") or arr.shape[-1] % args.group_size != 0:
        return None
    return args.bits


def derive_full_attention_interval(text_cfg: dict) -> int | None:
    if "full_attention_interval" in text_cfg and text_cfg["full_attention_interval"]:
        return int(text_cfg["full_attention_interval"])
    lt = text_cfg.get("layer_types")
    if not isinstance(lt, list) or not lt:
        return None
    period = next((i + 1 for i, t in enumerate(lt) if t == "full_attention"), None)
    if period is None:
        return None
    for i, t in enumerate(lt):
        if (t == "full_attention") != ((i + 1) % period == 0):
            return None
    return period


class ShardWriter:
    def __init__(self, dst: str) -> None:
        self.dst = dst
        self.pending: dict[str, mx.array] = {}
        self.pending_bytes = 0
        self.files: list[str] = []
        self.weight_map: dict[str, str] = {}

    def add(self, name: str, arr: mx.array) -> None:
        self.pending[name] = arr
        self.pending_bytes += arr.nbytes
        if self.pending_bytes >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        tmp = f"model-part-{len(self.files):05d}.safetensors"
        mx.eval(list(self.pending.values()))
        mx.save_safetensors(os.path.join(self.dst, tmp), self.pending, metadata={"format": "mlx"})
        for name in self.pending:
            self.weight_map[name] = tmp
        self.files.append(tmp)
        self.pending = {}
        self.pending_bytes = 0

    def finish(self) -> None:
        self.flush()
        total = len(self.files)
        names = {tmp: f"model-{i + 1:05d}-of-{total:05d}.safetensors" for i, tmp in enumerate(self.files)}
        for tmp, final in names.items():
            os.rename(os.path.join(self.dst, tmp), os.path.join(self.dst, final))
        size = sum(os.path.getsize(os.path.join(self.dst, f)) for f in names.values())
        index = {
            "metadata": {"total_size": size},
            "weight_map": {k: names[v] for k, v in sorted(self.weight_map.items())},
        }
        with open(os.path.join(self.dst, "model.safetensors.index.json"), "w") as f:
            json.dump(index, f, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--bits", type=int, default=8, choices=(2, 3, 4, 5, 6, 8, 16))
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()

    src = os.path.expanduser(args.src)
    dst = os.path.expanduser(args.dst)
    if os.path.exists(dst) and os.listdir(dst):
        raise SystemExit(f"{dst} is not empty")

    adapter_src = os.path.join(src, "loopres_adapter")
    for req in ("adapter_config.json", "adapter.safetensors"):
        if not os.path.isfile(os.path.join(adapter_src, req)):
            raise SystemExit(f"missing {os.path.join(adapter_src, req)}")

    index = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    shards = sorted(set(index.values()))
    for s in shards:
        if not os.path.exists(os.path.join(src, s)):
            raise SystemExit(f"missing shard {s}: the download is incomplete")

    os.makedirs(dst, exist_ok=True)
    writer = ShardWriter(dst)
    for n, shard in enumerate(shards):
        print(f"[{n + 1}/{len(shards)}] {shard}", flush=True)
        for key, arr in mx.load(os.path.join(src, shard)).items():
            name, out = convert_tensor(key, arr)
            bits = bits_for(name, out, args)
            if bits is None:
                writer.add(name, out)
                continue
            wq, scales, biases = mx.quantize(out, group_size=args.group_size, bits=bits)
            stem = name[: -len(".weight")]
            writer.add(name, wq)
            writer.add(stem + ".scales", scales)
            writer.add(stem + ".biases", biases)
    writer.finish()

    cfg = json.load(open(os.path.join(src, "config.json")))
    text_cfg = cfg.get("text_config", cfg)
    interval = derive_full_attention_interval(text_cfg)
    if interval is not None and "full_attention_interval" not in text_cfg:
        text_cfg["full_attention_interval"] = interval
    if args.bits < 16:
        q = {"group_size": args.group_size, "bits": args.bits, "mode": "affine"}
        cfg["quantization"] = cfg["quantization_config"] = q
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    for name in COPY_FILES:
        p = os.path.join(src, name)
        if os.path.exists(p):
            shutil.copy(p, dst)

    adapter_dst = os.path.join(dst, "loopres_adapter")
    os.makedirs(adapter_dst, exist_ok=True)
    for name in ("adapter_config.json", "adapter.safetensors"):
        shutil.copy(os.path.join(adapter_src, name), adapter_dst)

    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
