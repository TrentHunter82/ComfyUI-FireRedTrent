import gc
import torch
from PIL import Image

import comfy.model_management as mm
import comfy.utils

from .utils import comfy_images_to_pil, pil_to_comfy_images, auto_resolution, make_step_callback
from . import nodes_loader as _loader_module


class FireRedSampler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "firered_pipe": ("FIRERED_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 40, "min": 1, "max": 200}),
                "true_cfg_scale": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 20.0, "step": 0.1}),
            },
            "optional": {
                "image1": ("IMAGE", {"tooltip": "Referenced as 'Picture 1' in prompt"}),
                "image2": ("IMAGE", {"tooltip": "Referenced as 'Picture 2' in prompt"}),
                "image3": ("IMAGE", {"tooltip": "Referenced as 'Picture 3' in prompt"}),
                "negative_prompt": ("STRING", {"multiline": True, "default": " "}),
                "width": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 16,
                                  "tooltip": "0 = auto from image1 aspect ratio"}),
                "height": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 16,
                                   "tooltip": "0 = auto from image1 aspect ratio"}),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 4}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "FireRedEdit"
    DESCRIPTION = (
        "Unified sampler for FireRed-Image-Edit: single-image edit, multi-image composition, "
        "and text-to-image (when no images connected). Connect images to image1/2/3 and reference "
        "them as 'Picture 1', 'Picture 2', 'Picture 3' in the prompt."
    )

    def generate(self, firered_pipe, prompt, seed, steps, true_cfg_scale,
                 image1=None, image2=None, image3=None,
                 negative_prompt=" ", width=0, height=0, num_images=1):

        pipe = firered_pipe["pipeline"]

        # Collect connected images
        image_inputs = [image1, image2, image3]
        pil_images = []
        for img_tensor in image_inputs:
            if img_tensor is not None:
                pil_images.append(comfy_images_to_pil(img_tensor)[0])

        # Determine output dimensions
        if pil_images:
            if width == 0 or height == 0:
                ref = pil_images[0]
                width, height = auto_resolution(ref.width, ref.height)
            image_arg = pil_images if len(pil_images) > 1 else pil_images[0]
        else:
            # Text-to-image mode: pipeline requires an image (accesses .size
            # before the None check), so provide a blank white image.
            if width == 0:
                width = 1024
            if height == 0:
                height = 1024
            image_arg = Image.new("RGB", (width, height), (255, 255, 255))

        # Create generator for reproducibility
        device = mm.get_torch_device()
        generator = torch.Generator(device="cpu").manual_seed(seed)

        # Progress bar
        pbar = comfy.utils.ProgressBar(steps)
        callback = make_step_callback(pbar)

        print(f"[FireRedEdit] Generating {width}x{height}, steps={steps}, cfg={true_cfg_scale}, "
              f"images={len(pil_images)}, seed={seed}")

        with torch.no_grad():
            result = pipe(
                image=image_arg,
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=steps,
                true_cfg_scale=true_cfg_scale,
                generator=generator,
                num_images_per_prompt=num_images,
                callback_on_step_end=callback,
            )

        output_images = result.images
        output_tensor = pil_to_comfy_images(output_images)

        return (output_tensor,)


class FireRedUnloader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "firered_pipe": ("FIRERED_PIPE",),
            },
        }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "unload"
    CATEGORY = "FireRedEdit"
    DESCRIPTION = "Explicitly frees the FireRed pipeline from memory."

    def unload(self, firered_pipe):
        pipe = firered_pipe["pipeline"]

        try:
            pipe.remove_all_hooks()
        except Exception:
            pass

        # Clear the module-level cache
        _loader_module._cached_pipe = None
        _loader_module._cached_key = None

        del pipe
        del firered_pipe

        gc.collect()
        mm.soft_empty_cache()

        print("[FireRedEdit] Pipeline unloaded and memory freed.")
        return ()


NODE_CLASS_MAPPINGS = {
    "Trent_FireRedSampler": FireRedSampler,
    "Trent_FireRedUnloader": FireRedUnloader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Trent_FireRedSampler": "FireRed Sampler (Trent)",
    "Trent_FireRedUnloader": "FireRed Unloader (Trent)",
}
