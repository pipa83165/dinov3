# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Stats-driven layer weighting over a frozen backbone (C5).

StatsLayerWeighter maps the (L, k) label-free statistics matrix produced by
`dinov3.eval.multilayer.extract_stats` to a convex combination over layers;
WeightedFusionBackbone applies it on top of a frozen backbone and exposes a
`get_intermediate_layers`-compatible interface, so it can drop into the
existing dense probes (e.g. `build_segmentation_decoder` with
`backbone_out_layers=[0]`).
"""

from typing import Sequence

import torch
import torch.nn as nn


def normalize_stats(stats: torch.Tensor) -> torch.Tensor:
    """Z-scores each statistic across layers; raw statistics live on very different scales."""
    return (stats - stats.mean(dim=0, keepdim=True)) / stats.std(dim=0, keepdim=True).clamp_min(1e-6)


class StatsLayerWeighter(nn.Module):
    """Predicts per-layer fusion weights from label-free layer statistics.

    The MLP is applied to each layer's k-dim statistics vector independently
    (parameters are shared across layers), so the module stays under 10K
    parameters and transfers across backbones of different depths.
    """

    def __init__(self, n_stats: int, hidden_dim: int = 32, temperature: float = 1.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_stats, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.temperature = temperature

    def forward(self, stats: torch.Tensor) -> torch.Tensor:
        """(L, k) statistics -> (L,) softmax weights."""
        logits = self.mlp(stats).squeeze(-1)
        return torch.softmax(logits / self.temperature, dim=0)


class WeightedFusionBackbone(nn.Module):
    """Frozen backbone + stats-predicted convex combination over candidate layers.

    The backbone runs under no_grad (never inference_mode, so the fused output
    can enter the autograd graph through the weights). Memory scales with the
    number of candidate layers; restrict `layer_indices` on small GPUs.
    """

    def __init__(
        self,
        backbone: nn.Module,
        layer_indices: Sequence[int],
        layer_stats: torch.Tensor,  # (L, k), raw (un-normalized) statistics
        weighter: StatsLayerWeighter,
        norm: bool = True,
    ):
        super().__init__()
        assert len(layer_indices) == layer_stats.shape[0], "one statistics row per candidate layer"
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.layer_indices = list(layer_indices)
        self.register_buffer("layer_stats", normalize_stats(layer_stats.float()))
        self.weighter = weighter
        self.norm = norm
        self.embed_dim = backbone.embed_dim
        self.patch_size = backbone.patch_size
        self.n_blocks = 1  # presents itself as a single-layer feature extractor

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # the backbone always stays frozen in eval mode
        return self

    def layer_weights(self) -> torch.Tensor:
        return self.weighter(self.layer_stats)

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n=1,  # ignored: always returns the single fused feature map
        reshape: bool = True,
        return_class_token: bool = False,
        norm: bool = True,  # ignored: the constructor's `norm` applies to the wrapped backbone
    ):
        with torch.no_grad():
            outputs = self.backbone.get_intermediate_layers(
                x,
                n=self.layer_indices,
                reshape=reshape,
                return_class_token=return_class_token,
                norm=self.norm,
            )
        weights = self.layer_weights()
        if return_class_token:
            patches = torch.stack([out[0] for out in outputs])
            cls_tokens = torch.stack([out[1] for out in outputs])
            fused_patches = (patches * weights.view(-1, *([1] * (patches.dim() - 1)))).sum(0)
            fused_cls = (cls_tokens * weights.view(-1, 1, 1)).sum(0)
            return ((fused_patches, fused_cls),)
        features = torch.stack(list(outputs))
        fused = (features * weights.view(-1, *([1] * (features.dim() - 1)))).sum(0)
        return (fused,)

    def forward(self, x: torch.Tensor):
        return self.get_intermediate_layers(x, reshape=True)
