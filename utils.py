import math
import torch
import numpy as np
from PIL import Image


def comfy_images_to_pil(tensor):
    """Convert ComfyUI image tensor [B,H,W,C] float32 [0,1] to list of PIL RGB images."""
    images = []
    for i in range(tensor.shape[0]):
        img_np = (tensor[i].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        images.append(Image.fromarray(img_np, "RGB"))
    return images


def pil_to_comfy_images(images):
    """Convert list of PIL images to ComfyUI tensor [B,H,W,C] float32 [0,1]."""
    tensors = []
    for img in images:
        img = img.convert("RGB")
        img_np = np.array(img).astype(np.float32) / 255.0
        tensors.append(torch.from_numpy(img_np))
    return torch.stack(tensors)


def snap_to_multiple(value, multiple=16):
    """Round to nearest multiple (minimum = multiple)."""
    return max(multiple, round(value / multiple) * multiple)


def auto_resolution(width, height, target_pixels=1048576):
    """Preserve aspect ratio, target total pixels, snap to 16."""
    aspect = width / height
    new_height = math.sqrt(target_pixels / aspect)
    new_width = new_height * aspect
    return snap_to_multiple(new_width, 16), snap_to_multiple(new_height, 16)


def make_step_callback(progress_bar):
    """Return a diffusers callback_on_step_end that updates a ComfyUI progress bar."""
    def callback(pipe, step_index, timestep, callback_kwargs):
        progress_bar.update(1)
        return callback_kwargs
    return callback
