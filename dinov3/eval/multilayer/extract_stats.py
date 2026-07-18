# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Computes the (L, k) label-free layer-statistics matrix of a frozen backbone.

Runs on a small unlabeled image subset (~1K images); the only artifact written
to disk is the tiny statistics matrix, not the features.

Example:
    python -m dinov3.eval.multilayer.extract_stats \
        --hub-model dinov3_vitl16 --weights /checkpoints/dinov3_vitl16.pth \
        --image-dir /datasets/ade20k/images/training --n-images 1000 \
        --img-size 512 --batch-size 8 --output stats_vitl16_ade20k.pt

For very deep/wide backbones (e.g. dinov3_vit7b16), pass --layer-chunk-size 8
to extract layers in groups over several forward passes.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T

from dinov3.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from dinov3.eval.multilayer.stats import RunningLayerStats, compute_layer_stats

REPO_ROOT = Path(__file__).resolve().parents[3]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class TwoViewImageDataset(torch.utils.data.Dataset):
    """Yields two views of each image: identical geometry, photometric jitter on the second."""

    def __init__(self, files, img_size: int):
        self.files = files
        self.geometric = T.Compose(
            [
                T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(img_size),
            ]
        )
        self.photometric = T.Compose(
            [
                T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
                T.RandomGrayscale(p=0.2),
            ]
        )
        self.to_tensor = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
            ]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image = Image.open(self.files[index]).convert("RGB")
        image = self.geometric(image)
        return self.to_tensor(image), self.to_tensor(self.photometric(image))


def list_images(image_dir: str, n_images: int):
    files = sorted(p for p in Path(image_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"no images found under {image_dir}")
    if len(files) > n_images:  # evenly-strided deterministic subset
        stride = len(files) / n_images
        files = [files[int(i * stride)] for i in range(n_images)]
    return files


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hub-model", default="dinov3_vitl16", help="hubconf.py entrypoint name")
    parser.add_argument("--weights", default=None, help="local path or URL of the backbone checkpoint")
    parser.add_argument("--image-dir", required=True, help="directory of unlabeled images (searched recursively)")
    parser.add_argument("--n-images", type=int, default=1000)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--layer-chunk-size", type=int, default=0, help="layers per forward pass; 0 = all at once")
    parser.add_argument("--no-backbone-norm", action="store_true", help="extract pre-norm features")
    parser.add_argument("--bf16", action="store_true", help="run the backbone under bfloat16 autocast")
    parser.add_argument("--output", required=True, help="output .pt path for the statistics matrix")
    return parser


def main(args):
    torch.manual_seed(0)  # the spectral/Gram statistics subsample patches with randperm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hub_kwargs = {"weights": args.weights} if args.weights else {}
    model = torch.hub.load(str(REPO_ROOT), args.hub_model, source="local", **hub_kwargs)
    model = model.to(device).eval()

    n_blocks = model.n_blocks
    chunk_size = args.layer_chunk_size or n_blocks
    layer_chunks = [list(range(start, min(start + chunk_size, n_blocks))) for start in range(0, n_blocks, chunk_size)]
    grid = args.img_size // model.patch_size
    use_norm = not args.no_backbone_norm

    files = list_images(args.image_dir, args.n_images)
    print(f"{len(files)} images, {n_blocks} layers in {len(layer_chunks)} chunk(s), device={device}")
    loader = torch.utils.data.DataLoader(
        TwoViewImageDataset(files, args.img_size),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
    )

    running = RunningLayerStats(range(n_blocks))

    def autocast_ctx():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    with torch.no_grad():
        for batch_index, (view_a, view_b) in enumerate(loader):
            view_a, view_b = view_a.to(device), view_b.to(device)
            for chunk in layer_chunks:
                with autocast_ctx():
                    outputs_a = model.get_intermediate_layers(
                        view_a, n=chunk, reshape=False, return_class_token=True, norm=use_norm
                    )
                    outputs_b = model.get_intermediate_layers(
                        view_b, n=chunk, reshape=False, return_class_token=True, norm=use_norm
                    )
                for layer_index, (patches_a, cls_a), (patches_b, _) in zip(chunk, outputs_a, outputs_b):
                    running.update(
                        layer_index,
                        compute_layer_stats(patches_a, cls_a, (grid, grid), feats_alt=patches_b),
                    )
            if (batch_index + 1) % 10 == 0:
                print(f"batch {batch_index + 1}/{len(loader)}")

    stats, stat_names = running.to_tensor()
    payload = {
        "stats": stats,  # (L, k)
        "stat_names": stat_names,
        "layer_indices": list(range(n_blocks)),
        "hub_model": args.hub_model,
        "img_size": args.img_size,
        "use_backbone_norm": use_norm,
        "n_images": len(files),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"saved {tuple(stats.shape)} statistics matrix to {args.output}")
    for name, column in zip(stat_names, stats.T):
        print(f"{name:>20}: " + " ".join(f"{v:.3f}" for v in column.tolist()))


if __name__ == "__main__":
    main(get_args_parser().parse_args())
