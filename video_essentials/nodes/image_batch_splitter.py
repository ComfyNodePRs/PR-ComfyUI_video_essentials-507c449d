import torch
import torch.nn.functional as F

class ImageBatchSplitter:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "split_index": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
                "start_from": (["beginning", "end"],),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("part_a", "part_b", "range_info")
    FUNCTION = "split_images"
    CATEGORY = "Video Essentials"

    def split_images(self, images, split_index, start_from):
        # images is [Batch, Height, Width, Channels]
        count = images.shape[0]
        
        # Fool proof check: if 0, return full batch for both
        if split_index == 0:
            info = f"A: 0-{count} (Full), B: 0-{count} (Full)"
            return {
                "ui": { "text": [info] },
                "result": (images, images, info)
            }
            
        if start_from == "beginning":
            idx = min(split_index, count)
            part_a = images[:idx]
            part_b = images[idx:]
            info = f"A: 0-{idx} (First {idx}), B: {idx}-{count}"
        else: # end
            # When splitting from end, A gets the last N frames
            idx = min(split_index, count)
            start_idx = count - idx
            
            part_a = images[start_idx:]
            part_b = images[:start_idx]
            info = f"A: {start_idx}-{count} (Last {idx}), B: 0-{start_idx}"
        
        # Return None if empty
        if part_a.shape[0] == 0: part_a = None
        if part_b.shape[0] == 0: part_b = None
            
        return {
            "ui": { "text": [info] },
            "result": (part_a, part_b, info)
        }
