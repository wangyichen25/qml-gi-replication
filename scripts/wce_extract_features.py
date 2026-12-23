"""Extract frozen MobileNetV2 + EfficientNetB0 features for the WCE dataset.

Mirrors the stated preprocessing of Marzoug et al. (BioMedInformatics 2025):
ImageNet-pretrained backbones, all layers frozen, classifier replaced by
identity; eval transform = resize 256, center crop 224, ImageNet norm.

Both the paper's quantum model and every comparator head share these exact
features, so any performance difference is attributable to the head alone.
Features are extracted once with the deterministic eval transform (no
augmentation): all heads are trained on identical inputs. This is the
matched-comparator design, not a replication of the paper's augmentation
schedule (the paper augments backbone inputs during training; with frozen
backbones the effect is secondary and it would not change the head-vs-head
comparison, which is the question under test).

Usage: python wce_extract_features.py <dataset_root> <out_npz>
The dataset root should contain train/val/test (or similar) class folders.
"""
from __future__ import annotations

import sys
from pathlib import Path

try:  # corporate TLS proxy: trust the system store for weight downloads
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import numpy as np
import torch
import torchvision
from torchvision import transforms
from PIL import Image

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_backbones():
    mnv2 = torchvision.models.mobilenet_v2(weights="IMAGENET1K_V1")
    mnv2.classifier = torch.nn.Identity()
    effb0 = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")
    effb0.classifier = torch.nn.Identity()
    for m in (mnv2, effb0):
        m.eval().to(DEVICE)
        for p in m.parameters():
            p.requires_grad_(False)
    return mnv2, effb0


def list_images(root: Path):
    """Return (paths, labels, class_names, split_names) walking root.

    Handles both  root/<split>/<class>/img  and  root/<class>/img  layouts.
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths, labels, splits = [], [], []
    subdirs = sorted([d for d in root.iterdir() if d.is_dir()])
    split_like = {"train", "val", "valid", "validation", "test"}
    if subdirs and all(d.name.lower() in split_like for d in subdirs):
        class_names = sorted({c.name for d in subdirs for c in d.iterdir() if c.is_dir()})
        cidx = {c: i for i, c in enumerate(class_names)}
        for d in subdirs:
            for c in sorted(d.iterdir()):
                if not c.is_dir():
                    continue
                for f in sorted(c.rglob("*")):
                    if f.suffix.lower() in exts:
                        paths.append(f); labels.append(cidx[c.name]); splits.append(d.name.lower())
    else:
        class_names = [d.name for d in subdirs]
        cidx = {c: i for i, c in enumerate(class_names)}
        for c in subdirs:
            for f in sorted(c.rglob("*")):
                if f.suffix.lower() in exts:
                    paths.append(f); labels.append(cidx[c.name]); splits.append("all")
    return paths, np.array(labels), class_names, np.array(splits)


@torch.no_grad()
def extract(paths, batch=64):
    mnv2, effb0 = build_backbones()
    f1, f2 = [], []
    buf = []
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        buf.append(EVAL_TF(img))
        if len(buf) == batch or i == len(paths) - 1:
            x = torch.stack(buf).to(DEVICE)
            f1.append(mnv2(x).cpu().numpy())
            f2.append(effb0(x).cpu().numpy())
            buf = []
            if (i + 1) % 1024 < batch:
                print(f"  {i+1}/{len(paths)}", flush=True)
    return np.concatenate(f1), np.concatenate(f2)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    paths, labels, class_names, splits = list_images(root)
    print(f"{len(paths)} images, classes={class_names}, device={DEVICE}")
    from collections import Counter
    print("split x class:", Counter(zip(splits.tolist(), labels.tolist())))
    f_mnv2, f_effb0 = extract(paths)
    np.savez_compressed(
        out,
        mobilenetv2=f_mnv2.astype(np.float32),
        efficientnetb0=f_effb0.astype(np.float32),
        labels=labels,
        splits=splits,
        class_names=np.array(class_names),
        paths=np.array([str(p) for p in paths]),
    )
    print("saved", out, f_mnv2.shape, f_effb0.shape)


if __name__ == "__main__":
    main()
