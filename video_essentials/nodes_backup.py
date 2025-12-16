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
            
        # Calculate split point
        if start_from == "beginning":
            idx = split_index
        else: # end
            idx = count - split_index
            
        # Clamp index to 0..count
        idx = max(0, min(idx, count))
        
        part_a = images[:idx]
        part_b = images[idx:]
        
        # Return None if empty
        if part_a.shape[0] == 0: part_a = None
        if part_b.shape[0] == 0: part_b = None
        
        # Generate info string
        # Part A is 0 to idx
        # Part B is idx to count
        info = f"A: 0-{idx}, B: {idx}-{count}"
            
        return {
            "ui": { "text": [info] },
            "result": (part_a, part_b, info)
        }


def gaussian_kernel(kernel_size, sigma, device):
    x = torch.arange(kernel_size, device=device) - kernel_size // 2
    x = x.float()
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    return k

def apply_gaussian_blur(x, kernel_size, sigma):
    # x is [B, C, H, W]
    b, c, h, w = x.shape
    device = x.device
    
    # Create 1D kernel
    k = gaussian_kernel(kernel_size, sigma, device)
    k = k.view(1, 1, -1, 1) # [1, 1, K, 1] for height
    k_h = k
    k_w = k.view(1, 1, 1, -1) # [1, 1, 1, K] for width
    
    # Separable convolution for efficiency
    # Apply to height
    # Reshape to treat channels as batch for depthwise conv
    x_reshaped = x.view(b * c, 1, h, w)
    
    # Pad
    pad = kernel_size // 2
    
    # Convolve H
    # We need to apply this to each channel independently.
    # Weight shape for conv2d with groups=C is [C, 1, kH, kW]
    
    k_h = gaussian_kernel(kernel_size, sigma, device).view(1, 1, -1, 1)
    k_w = gaussian_kernel(kernel_size, sigma, device).view(1, 1, 1, -1)
    
    k_h = k_h.expand(c, 1, -1, 1)
    k_w = k_w.expand(c, 1, 1, -1)
    
    y = F.conv2d(x, k_h, padding=(pad, 0), groups=c)
    y = F.conv2d(y, k_w, padding=(0, pad), groups=c)
    
    return y

class ProceduralDetailRestoration:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "reference_image": ("IMAGE",),
                "blur_sigma": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 100.0, "step": 0.1}),
                "gain_clamp": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 100.0, "step": 0.1}),
                "gain_smoothing_sigma": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 50.0, "step": 0.1}),
                "temporal_smoothing": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
                "detail_transfer_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("enhanced_images",)
    FUNCTION = "restore_detail"
    CATEGORY = "Video Essentials"

    def restore_detail(self, images, reference_image, blur_sigma, gain_clamp, gain_smoothing_sigma, temporal_smoothing, detail_transfer_strength):
        # Ensure inputs are on the right device and format
        # ComfyUI images are [B, H, W, C] in range [0, 1]
        
        # Process Reference
        # If reference is a batch, take the first one, or average them? 
        # Doc says "Single image".
        if reference_image.shape[0] > 1:
            ref_img = reference_image[0:1]
        else:
            ref_img = reference_image
            
        # Resize reference to match images if needed?
        # Doc says "Same resolution as frames". We assume user handles this, or we can safe-guard.
        # Let's assume same resolution for now to keep it simple and fast.
        
        # Convert to [B, C, H, W] for torch operations
        ref_tensor = ref_img.permute(0, 3, 1, 2)
        frames_tensor = images.permute(0, 3, 1, 2)
        
        B, C, H, W = frames_tensor.shape
        
        # Kernel size for blur. 6*sigma is a good rule of thumb.
        kernel_size = int(6 * blur_sigma) | 1 # Ensure odd
        gain_kernel_size = int(6 * gain_smoothing_sigma) | 1
        
        # 1. Decompose Reference
        ref_base = apply_gaussian_blur(ref_tensor, kernel_size, blur_sigma)
        ref_detail = ref_tensor - ref_base
        E_ref = torch.abs(ref_detail)
        
        # We might want to average E_ref across channels to have a single gain map, 
        # or keep it per-channel. Per-channel is more accurate for color details.
        # Let's keep it per-channel.
        
        outputs = []
        prev_gain = None
        
        # Epsilon for division stability
        epsilon = 1e-4
        
        for i in range(B):
            frame = frames_tensor[i:i+1] # [1, C, H, W]
            
            # 2. Decompose Frame
            frame_base = apply_gaussian_blur(frame, kernel_size, blur_sigma)
            frame_detail = frame - frame_base
            E_frame = torch.abs(frame_detail)
            
            # 3. Compute Gain
            raw_gain = E_ref / (E_frame + epsilon)
            
            # Clamp
            gain = torch.clamp(raw_gain, min=1.0, max=gain_clamp)
            
            # 4. Spatial Smoothing
            if gain_smoothing_sigma > 0:
                gain = apply_gaussian_blur(gain, gain_kernel_size, gain_smoothing_sigma)
            
            # 5. Temporal Smoothing
            if prev_gain is not None:
                gain = temporal_smoothing * gain + (1.0 - temporal_smoothing) * prev_gain
            
            prev_gain = gain
            
            # 6. Reconstruct
            # Apply detail transfer strength
            effective_gain = 1.0 + (gain - 1.0) * detail_transfer_strength
            
            restored_detail = frame_detail * effective_gain
            restored_frame = frame_base + restored_detail
            
            outputs.append(restored_frame)
            
        # Concatenate and permute back
        output_tensor = torch.cat(outputs, dim=0)
        output_tensor = torch.clamp(output_tensor, 0.0, 1.0)
        output_images = output_tensor.permute(0, 2, 3, 1)
        
        return (output_images,)
