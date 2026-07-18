# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from dinov3.eval.multilayer.stats import STAT_NAMES, RunningLayerStats, compute_layer_stats
from dinov3.eval.multilayer.weighter import StatsLayerWeighter, WeightedFusionBackbone
