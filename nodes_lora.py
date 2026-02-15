import folder_paths


class FireRedLoraLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "firered_pipe": ("FIRERED_PIPE",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("FIRERED_PIPE",)
    RETURN_NAMES = ("firered_pipe",)
    FUNCTION = "load_lora"
    CATEGORY = "FireRedEdit"
    DESCRIPTION = "Loads LoRA weights into the FireRed pipeline. Chainable for multiple LoRAs."

    def load_lora(self, firered_pipe, lora_name, strength):
        pipe = firered_pipe["pipeline"]
        lora_path = folder_paths.get_full_path("loras", lora_name)

        print(f"[FireRedEdit] Loading LoRA: {lora_name} (strength={strength})")

        pipe.load_lora_weights(lora_path, adapter_name=lora_name)
        pipe.set_adapters([lora_name], adapter_weights=[strength])

        return (firered_pipe,)


NODE_CLASS_MAPPINGS = {
    "Trent_FireRedLoraLoader": FireRedLoraLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Trent_FireRedLoraLoader": "FireRed LoRA Loader (Trent)",
}
