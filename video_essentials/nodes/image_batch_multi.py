import torch
import comfy.utils

class ImageBatchMulti:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images_1": ("IMAGE",),
                "images_2": ("IMAGE",), # Start with 2 inputs
                "crossfade_frames": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
            },
            "optional": {
                # Dynamic inputs will be passed as kwargs
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "batch_multi"
    CATEGORY = "Video Essentials"

    def batch_multi(self, images_1, images_2, crossfade_frames, **kwargs):
        # Collect all images
        images = [images_1, images_2]
        
        # Sort kwargs by key to ensure order (images_3, images_4, ...)
        sorted_keys = sorted([k for k in kwargs.keys() if k.startswith("images_")], key=lambda x: int(x.split("_")[1]))
        
        for key in sorted_keys:
            img = kwargs[key]
            if img is not None:
                images.append(img)
        
        # Filter out None (if any, though usually kwargs only has connected/provided inputs)
        images = [img for img in images if img is not None]
        
        if not images:
            return (None,) # Should not happen due to required inputs
            
        if len(images) == 1:
            return (images[0],)
        
        # Helper to crossfade two batches
        def crossfade(batch1, batch2, overlap):
            if overlap <= 0:
                return torch.cat((batch1, batch2), dim=0)
            
            if overlap >= batch1.shape[0] or overlap >= batch2.shape[0]:
                # Overlap too large, clamp it
                overlap = min(batch1.shape[0] - 1, batch2.shape[0] - 1)
                if overlap < 0: overlap = 0
            
            if overlap == 0:
                return torch.cat((batch1, batch2), dim=0)

            # Parts that don't overlap
            b1_part = batch1[:-overlap]
            b2_part = batch2[overlap:]
            
            # Overlap parts
            b1_fade = batch1[-overlap:]
            b2_fade = batch2[:overlap]
            
            # Create alpha mask
            # alpha goes from 0 to 1 over the overlap
            alpha = torch.linspace(0, 1, overlap, device=batch1.device)
            # Reshape alpha to [overlap, 1, 1, 1] for broadcasting
            alpha = alpha.view(-1, 1, 1, 1)
            
            blended = b1_fade * (1.0 - alpha) + b2_fade * alpha
            
            return torch.cat((b1_part, blended, b2_part), dim=0)

        result = images[0]
        for i in range(1, len(images)):
            curr = images[i]
            
            # Ensure dimensions match (resize if needed)
            if result.shape[1:] != curr.shape[1:]:
                 curr = comfy.utils.common_upscale(curr.movedim(-1,1), result.shape[2], result.shape[1], "bilinear", "center").movedim(1,-1)
            
            result = crossfade(result, curr, crossfade_frames)
            
        return (result,)
