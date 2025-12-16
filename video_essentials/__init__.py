from .nodes import GetLastImages, TrimImageBatch, ImageBatchSplitter, ProceduralDetailRestoration
from .batch_nodes import ImageBatchMulti
from .optical_flow import OpticalFlowAdvection
from .detail_restoration import ProceduralDetailRestorationV2

NODE_CLASS_MAPPINGS = {
    "GetLastImages": GetLastImages,
    "ImageBatchMulti": ImageBatchMulti,
    "TrimImageBatch": TrimImageBatch,
    "ImageBatchSplitter": ImageBatchSplitter,
    "ProceduralDetailRestoration": ProceduralDetailRestoration,
    "OpticalFlowAdvection": OpticalFlowAdvection,
    "ProceduralDetailRestorationV2": ProceduralDetailRestorationV2
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GetLastImages": "Get Images (Front/Back)",
    "ImageBatchMulti": "Image Batch Multi (Crossfade)",
    "TrimImageBatch": "Trim Image Batch",
    "ImageBatchSplitter": "Image Batch Splitter",
    "ProceduralDetailRestoration": "Procedural Detail Restoration",
    "OpticalFlowAdvection": "Optical Flow Advection (EbSynth)",
    "ProceduralDetailRestorationV2": "Procedural Detail Restoration V2"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
