import os
import gc
import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths

# Module-level pipeline cache
_cached_pipe = None
_cached_key = None

# Check for pipeline availability at import time
_PIPELINE_AVAILABLE = False
_PIPELINE_IMPORT_ERROR = None
try:
    from diffusers import QwenImageEditPlusPipeline
    _PIPELINE_AVAILABLE = True
except ImportError as e:
    _PIPELINE_IMPORT_ERROR = str(e)


class FireRedLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_id": ("STRING", {
                    "default": "FireRedTeam/FireRed-Image-Edit-1.0",
                    "tooltip": "HuggingFace repo ID or local path to the model",
                }),
                "precision": (["bf16", "fp16"], {"default": "bf16"}),
                "offload": (
                    ["model_cpu_offload", "sequential_cpu_offload", "full_gpu"],
                    {"default": "model_cpu_offload"},
                ),
            },
        }

    RETURN_TYPES = ("FIRERED_PIPE",)
    RETURN_NAMES = ("firered_pipe",)
    FUNCTION = "load_pipeline"
    CATEGORY = "FireRedEdit"
    DESCRIPTION = "Downloads (if needed) and loads the FireRed-Image-Edit pipeline. Caches the pipeline between runs."

    def load_pipeline(self, model_id, precision, offload):
        global _cached_pipe, _cached_key

        if not _PIPELINE_AVAILABLE:
            raise ImportError(
                f"QwenImageEditPlusPipeline is not available in your diffusers installation. "
                f"FireRed-Image-Edit requires diffusers >= 0.36.0. "
                f"Install with: pip install diffusers>=0.36.0  or  "
                f"pip install git+https://github.com/huggingface/diffusers.git\n"
                f"Original error: {_PIPELINE_IMPORT_ERROR}"
            )

        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        cache_key = (model_id, precision, offload)

        # Return cached pipeline if config matches
        if _cached_pipe is not None and _cached_key == cache_key:
            return ({"pipeline": _cached_pipe, "dtype": dtype, "offload": offload, "model_id": model_id},)

        # Clear old pipeline and free memory
        if _cached_pipe is not None:
            del _cached_pipe
            _cached_pipe = None
            _cached_key = None
            gc.collect()

        mm.unload_all_models()
        mm.soft_empty_cache()

        # Resolve model path — download if needed
        pbar = comfy.utils.ProgressBar(5)

        if os.path.isdir(model_id):
            model_path = model_id
        else:
            # Download to ComfyUI models directory
            model_dir = os.path.join(folder_paths.models_dir, "diffusers")
            os.makedirs(model_dir, exist_ok=True)
            safe_name = model_id.replace("/", "--")
            model_path = os.path.join(model_dir, safe_name)

            if not os.path.exists(model_path):
                print(f"[FireRedEdit] Downloading {model_id} to {model_path}...")
                from huggingface_hub import snapshot_download
                snapshot_download(
                    repo_id=model_id,
                    local_dir=model_path,
                    local_dir_use_symlinks=False,
                )
                print(f"[FireRedEdit] Download complete.")

        pbar.update(1)  # download/resolve done

        print(f"[FireRedEdit] Loading pipeline from {model_path} ({precision})...")
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            model_path,
            dtype=dtype,
        )
        pbar.update(1)  # from_pretrained done

        # Apply offloading strategy
        if offload == "model_cpu_offload":
            pipe.enable_model_cpu_offload()
        elif offload == "sequential_cpu_offload":
            pipe.enable_sequential_cpu_offload()
        else:
            device = mm.get_torch_device()
            pipe.to(device)

        pbar.update(1)  # offload configured

        # Cache the pipeline
        _cached_pipe = pipe
        _cached_key = cache_key

        pbar.update(1)
        print(f"[FireRedEdit] Pipeline ready (offload={offload}).")
        pbar.update(1)

        return ({"pipeline": pipe, "dtype": dtype, "offload": offload, "model_id": model_id},)


NODE_CLASS_MAPPINGS = {
    "Trent_FireRedLoader": FireRedLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Trent_FireRedLoader": "FireRed Loader (Trent)",
}
