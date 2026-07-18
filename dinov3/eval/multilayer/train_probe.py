# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Jointly trains the stats-driven layer weighter and a linear segmentation probe (C5).

The backbone stays frozen; only the weighter (<10K parameters) and the linear
head are trained. Single-process skeleton — for the per-layer oracle sweep use
the standard segmentation pipeline with `decoder_head.backbone_out_layers=[i]`.

Example:
    python -m dinov3.eval.multilayer.train_probe \
        --hub-model dinov3_vitl16 --weights /checkpoints/dinov3_vitl16.pth \
        --stats-file stats_vitl16_ade20k.pt --layers all \
        --dataset-root /datasets/ade20k --output-dir ./probe_out
"""

import argparse
import contextlib
import logging
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from dinov3.data import DatasetWithEnumeratedTargets, SamplerType, make_data_loader, make_dataset
from dinov3.eval.multilayer.weighter import StatsLayerWeighter, WeightedFusionBackbone
from dinov3.eval.segmentation.config import DEFAULT_MEAN, DEFAULT_STD
from dinov3.eval.segmentation.eval import evaluate_segmentation_model
from dinov3.eval.segmentation.models import FeatureDecoder
from dinov3.eval.segmentation.models.heads.linear_head import LinearHead
from dinov3.eval.segmentation.transforms import (
    make_segmentation_eval_transforms,
    make_segmentation_train_transforms,
)
from dinov3.logging import setup_logging

REPO_ROOT = Path(__file__).resolve().parents[3]


class _DDPShim(torch.nn.Module):
    """evaluate_segmentation_model expects a DDP-style wrapper exposing `.module`."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x):
        return self.module(x)


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hub-model", default="dinov3_vitl16", help="hubconf.py entrypoint name")
    parser.add_argument("--weights", default=None, help="local path or URL of the backbone checkpoint")
    parser.add_argument("--stats-file", required=True, help=".pt file produced by extract_stats.py")
    parser.add_argument("--layers", default="all", help='"all" or comma-separated candidate layer indices')
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--train-dataset", default="ADE20K:split=TRAIN")
    parser.add_argument("--val-dataset", default="ADE20K:split=VAL")
    parser.add_argument("--num-classes", type=int, default=150)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--eval-stride", type=int, default=341)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--total-iters", type=int, default=40_000)
    parser.add_argument("--eval-interval", type=int, default=5_000)
    parser.add_argument("--val-subset", type=int, default=0, help="evaluate on only the first N val images (0 = all)")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=1.0, help="softmax temperature of the weighter")
    parser.add_argument("--weighter-hidden-dim", type=int, default=32)
    parser.add_argument("--output-dir", required=True)
    return parser


def load_layer_stats(stats_file: str, layers: str):
    payload = torch.load(stats_file, map_location="cpu")
    all_indices = list(payload["layer_indices"])
    if layers == "all":
        layer_indices = all_indices
    else:
        layer_indices = [int(s) for s in layers.split(",")]
    rows = [all_indices.index(i) for i in layer_indices]
    return layer_indices, payload["stats"][rows], payload


def main(args):
    # The reused segmentation eval helpers report progress through the "dinov3"
    # logger; without handlers a full validation pass looks like a hang.
    setup_logging(level=logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1- frozen backbone + weighter + linear head
    hub_kwargs = {"weights": args.weights} if args.weights else {}
    backbone = torch.hub.load(str(REPO_ROOT), args.hub_model, source="local", **hub_kwargs)
    layer_indices, layer_stats, stats_payload = load_layer_stats(args.stats_file, args.layers)
    use_backbone_norm = stats_payload.get("use_backbone_norm", True)
    weighter = StatsLayerWeighter(
        n_stats=layer_stats.shape[1],
        hidden_dim=args.weighter_hidden_dim,
        temperature=args.temperature,
    )
    print(f"candidate layers: {layer_indices}")
    print(f"weighter parameters: {sum(p.numel() for p in weighter.parameters())}")
    fusion_backbone = WeightedFusionBackbone(
        backbone, layer_indices, layer_stats, weighter, norm=use_backbone_norm
    )
    head = LinearHead(in_channels=[backbone.embed_dim], n_output_channels=args.num_classes, dropout=0.1)
    if device.type == "cuda":
        autocast_ctx = partial(torch.autocast, device_type="cuda", enabled=True, dtype=torch.float32)
    else:
        autocast_ctx = contextlib.nullcontext
    segmentation_model = FeatureDecoder(
        torch.nn.ModuleList([fusion_backbone, head]), autocast_ctx=autocast_ctx
    ).to(device)

    # 2- data
    train_transforms = make_segmentation_train_transforms(
        img_size=args.img_size,
        random_img_size_ratio_range=(0.5, 2.0),
        crop_size=(args.img_size, args.img_size),
        flip_prob=0.5,
        reduce_zero_label=True,
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
    )
    val_transforms = make_segmentation_eval_transforms(
        img_size=args.img_size,
        inference_mode="slide",
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
    )
    train_dataset = DatasetWithEnumeratedTargets(
        make_dataset(dataset_str=f"{args.train_dataset}:root={args.dataset_root}", transforms=train_transforms)
    )
    val_base = make_dataset(dataset_str=f"{args.val_dataset}:root={args.dataset_root}", transforms=val_transforms)
    if args.val_subset:
        val_base = torch.utils.data.Subset(val_base, range(min(args.val_subset, len(val_base))))
    val_dataset = DatasetWithEnumeratedTargets(val_base)
    # The infinite sampler shuffles; a plain DataLoader via sampler_type=None
    # would silently iterate in dataset order (make_data_loader only applies
    # `shuffle` to samplers)
    train_dataloader = make_data_loader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler_type=SamplerType.INFINITE,
        shuffle=True,
        seed=0,
        drop_last=True,
    )
    val_dataloader = make_data_loader(
        dataset=val_dataset,
        batch_size=1,
        num_workers=args.num_workers,
        sampler_type=None,
        shuffle=False,
        drop_last=False,
    )

    # 3- optimization (weighter + head only; the backbone is frozen)
    trainable_params = list(head.parameters()) + list(weighter.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.total_iters, pct_start=0.05
    )

    def validate(step: int, best: float) -> float:
        metrics = evaluate_segmentation_model(
            segmentation_model=_DDPShim(segmentation_model),
            test_dataloader=val_dataloader,
            device=device,
            eval_res=args.img_size,
            eval_stride=args.eval_stride,
            decoder_head_type="linear",
            num_classes=args.num_classes,
            autocast_dtype=torch.float32,
        )
        miou = metrics["mIoU"]
        print(f"step {step}: {metrics}, layer weights {fusion_backbone.layer_weights().detach().cpu().tolist()}")
        if miou > best:
            torch.save(
                {
                    "head": head.state_dict(),
                    "weighter": weighter.state_dict(),
                    "layer_indices": layer_indices,
                    "layer_weights": fusion_backbone.layer_weights().detach().cpu(),
                    "stat_names": stats_payload["stat_names"],
                    "mIoU": miou,
                    "step": step,
                },
                output_dir / "best.pt",
            )
            best = miou
        segmentation_model.train()  # WeightedFusionBackbone keeps the backbone in eval mode
        return best

    # 4- training loop
    segmentation_model.train()
    best_miou = 0.0
    for step, (batch_img, (_, gt)) in zip(range(1, args.total_iters + 1), train_dataloader):
        batch_img = batch_img.to(device)
        gt = gt.to(device).squeeze(1).long()
        optimizer.zero_grad(set_to_none=True)
        pred = segmentation_model(batch_img)
        if gt.shape[-2:] != pred.shape[-2:]:
            pred = F.interpolate(pred, size=gt.shape[-2:], mode="bilinear", align_corners=False)
        loss = F.cross_entropy(pred, gt, ignore_index=255)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % args.log_interval == 0:
            weights = fusion_backbone.layer_weights().detach().cpu()
            top = torch.topk(weights, k=min(4, weights.numel()))
            top_layers = {layer_indices[i]: round(w, 3) for w, i in zip(top.values.tolist(), top.indices.tolist())}
            print(f"step {step}: loss {loss.item():.4f}, lr {scheduler.get_last_lr()[0]:.2e}, top layers {top_layers}")
        if step % args.eval_interval == 0:
            best_miou = validate(step, best_miou)

    if args.total_iters % args.eval_interval != 0:
        best_miou = validate(args.total_iters, best_miou)
    print(f"done, best mIoU {best_miou}")


if __name__ == "__main__":
    main(get_args_parser().parse_args())
