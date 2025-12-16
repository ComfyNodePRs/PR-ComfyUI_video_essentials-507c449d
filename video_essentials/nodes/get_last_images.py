import torch
import torch.nn.functional as F

class GetLastImages:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "count": ("INT", {"default": 1, "min": -9999, "max": 9999, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "get_images"
    CATEGORY = "Video Essentials"

    def get_images(self, images, count):
        # images is [Batch, Height, Width, Channels]
        if count == 0:
            return (images,)
            
        if count > 0:
            if count >= images.shape[0]:
                return (images,)
            return (images[:count],)
        else:
            # count is negative
            if abs(count) >= images.shape[0]:
                return (images,)
            return (images[count:],)
