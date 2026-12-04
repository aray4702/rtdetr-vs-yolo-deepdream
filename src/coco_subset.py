"""Download a reproducible random subset of COCO val2017.

Produces:
  data/instances_val2017.json            full val annotations (kept for re-sampling)
  data/coco_val_subset/images/*.jpg      sampled images
  data/coco_val_subset/annotations.json  annotations filtered to the sample
"""
import argparse
import json
import random
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests
from tqdm import tqdm

from common import DATA, SUBSET

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{}"


def download(url, dest, desc=None):
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc, disable=desc is None) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
        tmp.rename(dest)


def full_annotations():
    full = DATA / "instances_val2017.json"
    if full.exists():
        return full
    DATA.mkdir(parents=True, exist_ok=True)
    zpath = DATA / "annotations_trainval2017.zip"
    if not zpath.exists():
        download(ANN_URL, zpath, desc="annotations (241MB)")
    with zipfile.ZipFile(zpath) as z, z.open("annotations/instances_val2017.json") as src, open(full, "wb") as dst:
        shutil.copyfileobj(src, dst)
    zpath.unlink()
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="number of val2017 images to sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gt = json.loads(full_annotations().read_text())
    images = sorted(gt["images"], key=lambda im: im["id"])
    sample = random.Random(args.seed).sample(images, args.n)
    ids = {im["id"] for im in sample}

    img_dir = SUBSET / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    todo = [im["file_name"] for im in sample if not (img_dir / im["file_name"]).exists()]
    with ThreadPoolExecutor(16) as pool:
        jobs = pool.map(lambda fn: download(IMG_URL.format(fn), img_dir / fn), todo)
        list(tqdm(jobs, total=len(todo), desc="images"))

    subset = {
        "info": gt.get("info", {}),
        "licenses": gt.get("licenses", []),
        "categories": gt["categories"],
        "images": sorted(sample, key=lambda im: im["id"]),
        "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
    }
    (SUBSET / "annotations.json").write_text(json.dumps(subset))
    print(f"{len(subset['images'])} images, {len(subset['annotations'])} boxes -> {SUBSET}")


if __name__ == "__main__":
    main()
