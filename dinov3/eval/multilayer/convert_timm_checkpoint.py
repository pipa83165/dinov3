# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Converts a timm DINOv3 checkpoint to the original facebookresearch/dinov3 format.

timm (e.g. hf.co/timm/vit_large_patch16_dinov3.lvd1689m) stores DINOv3 ViTs in
its Eva architecture: keys are renamed and some original tensors are dropped
(the all-zero k bias, mask_token, rope periods, the k-bias mask buffer). This
script inverts timm's renames, re-synthesizes the dropped tensors, verifies
the result with a strict load into this repo's ViT, and can optionally check
numerical parity against the timm model.

Usage:
    PYTHONPATH=. python -m dinov3.eval.multilayer.convert_timm_checkpoint \
        --timm-checkpoint /path/to/model.safetensors \
        --hub-model dinov3_vitl16 \
        --output dinov3_vitl16_from_timm-timmconv.pth \
        --parity-check  # optional, requires `pip install timm`

The output filename must end in '-<8 chars>.pth': several hub entrypoints
(e.g. dinov3_vitl16) sniff the official checkpoints' hash suffix from custom
weight paths and reject names without one. Avoid the reserved hashes
('8aa4cbdd', 'eadcf0ff', ...) - they select architecture variants.

Scope: covers the plain-MLP ViTs (S/S+/B/L). The H+/7B variants use untied
CLS/patch norms whose tensors timm drops entirely; conversion then fails
fast with a missing-target-keys error rather than producing bad weights.

The output file works with both loading paths of this repo:
  - hub entrypoints / multilayer CLIs: `--weights dinov3_vitl16_from_timm.pth`
  - eval configs: `model.config_file=... model.pretrained_weights=<output>`
"""

import argparse
import re
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]

# Inverse of the DINOv3 branch of timm's checkpoint_filter_fn (timm/models/eva.py)
RENAME_RULES = [
    (re.compile(r"^reg_token$"), "storage_tokens"),
    (re.compile(r"^blocks\.(\d+)\.gamma_1$"), r"blocks.\1.ls1.gamma"),
    (re.compile(r"^blocks\.(\d+)\.gamma_2$"), r"blocks.\1.ls2.gamma"),
    (re.compile(r"^blocks\.(\d+)\.attn\.norm\."), r"blocks.\1.attn.inner_attn_ln."),
    (re.compile(r"^blocks\.(\d+)\.mlp\.norm\."), r"blocks.\1.mlp.ffn_ln."),
    (re.compile(r"^blocks\.(\d+)\.mlp\.fc1_g\."), r"blocks.\1.mlp.w1."),
    (re.compile(r"^blocks\.(\d+)\.mlp\.fc1_x\."), r"blocks.\1.mlp.w2."),
]
# timm keys that have no counterpart in the original format (rope has no state
# in the original model; q/k/v biases are handled separately below)
SKIP_PATTERN = re.compile(r"^rope\.|^blocks\.\d+\.attn\.(q_bias|k_bias|v_bias)$")


def load_timm_state_dict(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model"):
        if key in checkpoint:
            return checkpoint[key]
    return checkpoint


def convert(timm_state: dict, target_state: dict) -> dict:
    converted = {}
    unused = []
    for key, value in timm_state.items():
        if SKIP_PATTERN.search(key):
            continue
        new_key = key
        for pattern, replacement in RENAME_RULES:
            if pattern.search(key):
                new_key = pattern.sub(replacement, key)
                break
        # fc1/fc2 keep their names in the plain-MLP variants but map to the
        # SwiGLU w12/w3 names when the target model uses them
        match = re.match(r"^blocks\.(\d+)\.mlp\.fc1\.(weight|bias)$", new_key)
        if match and f"blocks.{match.group(1)}.mlp.w12.{match.group(2)}" in target_state:
            new_key = f"blocks.{match.group(1)}.mlp.w12.{match.group(2)}"
        match = re.match(r"^blocks\.(\d+)\.mlp\.fc2\.(weight|bias)$", new_key)
        if match and f"blocks.{match.group(1)}.mlp.w3.{match.group(2)}" in target_state:
            new_key = f"blocks.{match.group(1)}.mlp.w3.{match.group(2)}"
        if new_key in target_state:
            converted[new_key] = value
        else:
            unused.append(key)
    if unused:
        print(f"WARNING: {len(unused)} timm key(s) had no target counterpart and were dropped: {unused}")

    # Re-synthesize tensors that timm drops from the original checkpoints
    for key, reference in target_state.items():
        if key in converted:
            continue
        block_bias = re.match(r"^blocks\.(\d+)\.attn\.qkv\.bias$", key)
        if block_bias is not None:
            # timm splits qkv.bias into q/k/v and drops the all-zero parts
            i, dim = block_bias.group(1), reference.shape[0] // 3
            parts = []
            for name in ("q_bias", "k_bias", "v_bias"):
                part = timm_state.get(f"blocks.{i}.attn.{name}")
                parts.append(reference.new_zeros(dim) if part is None else part.to(reference.dtype))
            converted[key] = torch.cat(parts)
        elif re.match(r"^blocks\.\d+\.attn\.qkv\.bias_mask$", key):
            # LinearKMaskedBias buffer: ones everywhere except the k third
            dim = reference.shape[0] // 3
            mask = torch.ones_like(reference)
            mask[dim : 2 * dim] = 0
            converted[key] = mask
        elif key == "mask_token" or key.startswith("rope_embed."):
            # mask_token is zero-init and unused at inference; rope periods are
            # recomputed deterministically from the config at init time
            converted[key] = reference.clone()
    return converted


def parity_check(model, timm_model_name: str, timm_checkpoint: str) -> None:
    import timm

    timm_model = timm.create_model(timm_model_name, pretrained=False, num_classes=0)
    timm.models.load_checkpoint(timm_model, timm_checkpoint)
    timm_model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        timm_tokens = timm_model.forward_features(x)  # (B, prefix + N, D)
        ours = model.forward_features(x)
    cls_cos = torch.nn.functional.cosine_similarity(timm_tokens[:, 0], ours["x_norm_clstoken"], dim=-1)
    patch_cos = torch.nn.functional.cosine_similarity(
        timm_tokens[:, timm_model.num_prefix_tokens :], ours["x_norm_patchtokens"], dim=-1
    )
    print(f"parity: CLS cosine {cls_cos.mean().item():.6f}, patch cosine {patch_cos.mean().item():.6f}")
    if cls_cos.mean().item() < 0.999 or patch_cos.mean().item() < 0.999:
        print(
            "WARNING: cosine similarity below 0.999 - inspect before using the converted weights. "
            "(Small deviations can come from the bf16 norm layers of the original implementation.)"
        )


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timm-checkpoint", required=True, help="model.safetensors (or .pth/.bin) from the timm repo")
    parser.add_argument("--hub-model", default="dinov3_vitl16", help="matching hubconf.py entrypoint of this repo")
    parser.add_argument("--timm-model", default="vit_large_patch16_dinov3.lvd1689m", help="timm model name for --parity-check")
    parser.add_argument("--output", required=True, help="output .pth path in original dinov3 format")
    parser.add_argument("--parity-check", action="store_true", help="compare outputs against the timm model")
    return parser


def main(args):
    if not re.search(r"-.{8}\.pth$", args.output):
        raise SystemExit(
            f"--output must end in '-<8 chars>.pth' (e.g. {Path(args.output).stem}-timmconv.pth): "
            "hub entrypoints such as dinov3_vitl16 parse that suffix from custom weight paths "
            "and raise ValueError otherwise."
        )
    model = torch.hub.load(str(REPO_ROOT), args.hub_model, source="local", pretrained=False)
    model.eval()
    target_state = model.state_dict()
    timm_state = load_timm_state_dict(args.timm_checkpoint)
    converted = convert(timm_state, target_state)

    missing = sorted(set(target_state) - set(converted))
    if missing:
        raise RuntimeError(f"conversion incomplete, missing target keys: {missing}")
    model.load_state_dict(converted, strict=True)
    print(f"strict load into {args.hub_model} OK ({len(converted)} tensors)")

    if args.parity_check:
        parity_check(model, args.timm_model, args.timm_checkpoint)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main(get_args_parser().parse_args())
