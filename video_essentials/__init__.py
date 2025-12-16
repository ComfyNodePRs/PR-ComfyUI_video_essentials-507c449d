from .nodes import (
    GetLastImages,
    TrimImageBatch,
    ImageBatchSplitter,
    ImageBatchMulti,
    OpticalFlowAdvection,
    ProceduralDetailRestoration,
    ProceduralDetailRestorationV2
)

NODE_CLASS_MAPPINGS = {
    "GetLastImages": GetLastImages,
    "TrimImageBatch": TrimImageBatch,
    "ImageBatchSplitter": ImageBatchSplitter,
    "ImageBatchMulti": ImageBatchMulti,
    "OpticalFlowAdvection": OpticalFlowAdvection,
    "ProceduralDetailRestoration": ProceduralDetailRestoration,
    "ProceduralDetailRestorationV2": ProceduralDetailRestorationV2,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GetLastImages": "Get Images (Front/Back)",
    "TrimImageBatch": "Trim Image Batch",
    "ImageBatchSplitter": "Image Batch Splitter",
    "ImageBatchMulti": "Image Batch Multi (Crossfade)",
    "OpticalFlowAdvection": "Optical Flow Advection (EbSynth)",
    "ProceduralDetailRestoration": "Procedural Detail Restoration",
    "ProceduralDetailRestorationV2": "Procedural Detail Restoration V2",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
