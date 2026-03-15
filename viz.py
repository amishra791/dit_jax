import numpy as np
from PIL import Image
import os
import jax.numpy as jnp
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm
import math

def save_batch_png(images_bhwc, folder):
    """
    images_bhwc: (B, H, W, C) floats in [0,1]
    """
    os.makedirs(folder, exist_ok=True)

    imgs = np.asarray(images_bhwc)
    imgs = np.clip(imgs, 0.0, 1.0)
    imgs = (imgs * 255).round().astype(np.uint8)

    B = imgs.shape[0]

    for i in range(B):
        img = imgs[i]

        if img.shape[-1] == 1:
            img = img[..., 0]  # PIL expects (H,W) for grayscale

        Image.fromarray(img).save(f"{folder}/sample_{i}.png")

def save_grid_png(
    images_bhwc: jnp.ndarray,
    epoch_num: int,
    folder: str,
    nrow: int = 8,
    pad: int = 2,
    pad_val: float = 0.0,
):
    """
    images_bhwc: (B,H,W,C) floats in [0,1]
    """
    os.makedirs(folder, exist_ok=True)

    x = np.asarray(images_bhwc)

    B, H, W, C = x.shape
    nrow = min(nrow, B)
    ncol = math.ceil(B / nrow)

    grid_h = ncol * H + (ncol - 1) * pad
    grid_w = nrow * W + (nrow - 1) * pad

    grid = np.full((grid_h, grid_w, C), pad_val, dtype=np.float32)

    for i in range(B):
        r, c = divmod(i, nrow)

        y0 = r * (H + pad)
        x0 = c * (W + pad)

        grid[y0:y0 + H, x0:x0 + W] = x[i]

    grid = np.clip(grid, 0.0, 1.0)
    grid = (grid * 255).round().astype(np.uint8)

    if C == 1:
        grid = grid[..., 0]

    Image.fromarray(grid).save(f"{folder}/sample_grid_{epoch_num}.png")