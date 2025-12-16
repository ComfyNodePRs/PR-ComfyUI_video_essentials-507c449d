import torch
import torch.nn.functional as F

class TrimImageBatch:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "trim_start": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
                "trim_end": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "trim_images"
    CATEGORY = "Video Essentials"

    def trim_images(self, images, trim_start, trim_end):
        # images is [Batch, Height, Width, Channels]
        total_frames = images.shape[0]
        
        if trim_start + trim_end >= total_frames:
            print(f"Warning: TrimImageBatch: trim_start ({trim_start}) + trim_end ({trim_end}) >= total_frames ({total_frames}). Returning original batch.")
            return (images,)
        
        end_index = total_frames - trim_end
        return (images[trim_start:end_index],)
