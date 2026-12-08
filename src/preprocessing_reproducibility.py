"""Deterministic preprocessing utilities for PneumoniaMNIST."""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
METHODS = ("original", "clahe", "hist_eq")

def preprocess_image(image: np.ndarray, method: str) -> np.ndarray:
    image = np.asarray(image)
    if method not in METHODS: raise ValueError(f"method must be one of {METHODS}")
    if image.ndim != 2: raise ValueError(f"expected 2-D grayscale image, got {image.shape}")
    if image.dtype != np.uint8: raise TypeError(f"expected uint8, got {image.dtype}")
    if method == "original": return image.copy()
    if method == "hist_eq": return cv2.equalizeHist(image)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4)).apply(image)

def preprocess_split(images: np.ndarray, method: str) -> np.ndarray:
    images = np.asarray(images)
    if images.ndim != 3 or images.dtype != np.uint8: raise ValueError("expected uint8 array shaped (N,H,W)")
    if method not in METHODS: raise ValueError(f"method must be one of {METHODS}")
    if method == "original": return images.copy()
    return np.stack([preprocess_image(im, method) for im in images])

def process_archive(input_npz: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(input_npz) as data:
        required = {f"{s}_{k}" for s in ("train","val","test") for k in ("images","labels")}
        missing = required - set(data.files)
        if missing: raise ValueError(f"archive missing keys: {sorted(missing)}")
        for method in METHODS:
            payload = {}
            for split in ("train","val","test"):
                payload[f"{split}_images"] = preprocess_split(data[f"{split}_images"], method)
                payload[f"{split}_labels"] = data[f"{split}_labels"].copy()
            out = output_dir / f"pneumoniamnist_{method}.npz"
            np.savez_compressed(out, **payload)
            print(f"Saved {out}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("data/raw/pneumoniamnist.npz"))
    p.add_argument("--output-dir",type=Path,default=Path("data/processed"))
    a=p.parse_args(); process_archive(a.input,a.output_dir)
if __name__ == "__main__": main()
