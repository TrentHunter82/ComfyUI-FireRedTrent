try:
    from .nodes_loader import NODE_CLASS_MAPPINGS as L, NODE_DISPLAY_NAME_MAPPINGS as LD
    from .nodes_sampler import NODE_CLASS_MAPPINGS as S, NODE_DISPLAY_NAME_MAPPINGS as SD
    from .nodes_lora import NODE_CLASS_MAPPINGS as R, NODE_DISPLAY_NAME_MAPPINGS as RD

    NODE_CLASS_MAPPINGS = {**L, **S, **R}
    NODE_DISPLAY_NAME_MAPPINGS = {**LD, **SD, **RD}
except ImportError as e:
    print(f"[FireRedEdit] Failed to load nodes: {e}")
    print("[FireRedEdit] Ensure diffusers >= 0.36.0 is installed.")
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
