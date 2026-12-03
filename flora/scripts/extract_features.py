"""Turn every image into a feature vector, as the paper does with DeCAF (Section 6.2.1).

Models (not fine-tuned), chosen by the first argument:
  * resnet50 (default): torchvision ResNet-50 pretrained on ImageNet, final layer removed;
    2048-d global-average-pool output, the modern equivalent of the paper's DeCAF features.
  * dinov2_s: DINOv2 ViT-S/14 (self-supervised, timm "vit_small_patch14_dinov2.lvd142m"),
    run at 224 x 224; 384-d class-token output.

Inputs
  * web images in flora/data/web/<source>/<species>/ (from download_web.py)
  * Lebanon images in flora/data/lebanon/<train or test folder>/<species>/, the selected species
    copied from the professor's dataset (train and test splits)
Output: flora/data/features/resnet50.npz with
  X (n x 2048, float32), domain, split, species, path
"""
import csv
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models

HERE = Path(__file__).resolve().parents[1]  # the flora/ folder (this script is in flora/scripts/)
WEB = HERE / "data" / "web"
LEBANON = HERE / "data" / "lebanon"  # the 20 species from the professor's dataset
MODEL = sys.argv[1] if len(sys.argv) > 1 else "resnet50"  # "resnet50" or "dinov2_s"
OUT = HERE / "data" / "features" / f"{MODEL}.npz"  # dinov2_s.npz holds 384-d vectors
BATCH = 64  # images per forward pass


def image_list(species):
    """Every image to embed, as (domain, split, species, file, loader); loader() returns the raw bytes."""
    items, seen = [], set()  # (domain, split, species, file, loader)
    # Web images: domain is the source ("inaturalist" or "plantnet"), split is "all".
    for row in csv.DictReader(open(WEB / "metadata.csv", encoding="utf-8")):
        if row["species"] in species and row["file"] not in seen:  # a photo can appear twice
            seen.add(row["file"])
            path = WEB / row["file"]
            # p=path binds the current path; a plain closure would see only the last one.
            items.append((row["source"], "all", row["species"], row["file"], lambda p=path: p.read_bytes()))
    # Lebanon images: paths look like "<train or test folder>/<species>/<file>" under LEBANON.
    # files.txt lists them in the order of the professor's original zip, so the rows of X
    # (and the photos each seed draws) are the same as in the saved feature files.
    for name in (LEBANON / "files.txt").read_text(encoding="utf-8").splitlines():
        path = LEBANON / name
        parts = name.split("/")
        if parts[1] in species:
            split = "train" if parts[0].startswith("train") else "test"
            items.append(("lebanon", split, parts[1], name, lambda p=path: p.read_bytes()))
    return items


def load_model(name):
    """Return the pretrained network in eval mode (no classification head) and its preprocessing."""
    if name == "resnet50":  # ImageNet CNN, 2048-d pooled features (DeCAF-like)
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        net = models.resnet50(weights=weights)
        net.fc = torch.nn.Identity()
        preprocess = weights.transforms()  # resize 232, center crop 224, ImageNet normalization
    elif name == "dinov2_s":  # self-supervised ViT-S/14, 384-d class-token features
        import timm
        net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                num_classes=0, img_size=224)
        cfg = timm.data.resolve_data_config({}, model=net)
        cfg["input_size"] = (3, 224, 224)  # the pretrained default is 518; 224 matches ResNet-50 and is faster
        preprocess = timm.data.create_transform(**cfg)
    else:
        raise ValueError(name)
    return net.eval(), preprocess


def main():
    """Embed every image of the selected species in batches and save the vectors with their metadata."""
    species = {row["folder"] for row in csv.DictReader(open(HERE / "data" / "species_selected.csv", encoding="utf-8"))}
    items = image_list(species)
    print(len(items), "images", flush=True)

    net, preprocess = load_model(MODEL)
    torch.set_num_threads(16)

    feats, keep = [], []  # keep[i] is the (domain, split, species, file) of row i of X
    start = time.perf_counter()
    for i in range(0, len(items), BATCH):
        batch, ok = [], []
        for item in items[i:i + BATCH]:
            try:
                img = Image.open(io.BytesIO(item[4]())).convert("RGB")
            except Exception:  # unreadable file: skip it
                continue
            batch.append(preprocess(img))
            ok.append(item[:4])
        with torch.inference_mode():
            # One vector per image: (batch, 2048) for ResNet-50, (batch, 384) for DINOv2-S.
            feats.append(net(torch.stack(batch)).numpy().astype(np.float32))
        keep += ok
        if (i // BATCH) % 20 == 0:  # progress every 20 batches
            done = i + len(batch)
            print(f"{done}/{len(items)}  {done / (time.perf_counter() - start):.1f} img/s", flush=True)

    # Vectors are saved as they come out of the network; the OT code L2-normalizes them later.
    X = np.concatenate(feats)
    domain, split, sp, files = map(np.array, zip(*keep))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, X=X, domain=domain, split=split, species=sp, path=files)  # "file" is reserved by numpy
    print("saved", OUT, X.shape, f"{(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
