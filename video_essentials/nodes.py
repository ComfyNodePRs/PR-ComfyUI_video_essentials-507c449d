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

def rgb_to_yuv(images):
    # images: [B, 3, H, W]
    # Returns: [B, 3, H, W] (Y, U, V)
    # Standard Rec. 601
    # Y = 0.299R + 0.587G + 0.114B
    # U = (B - Y) * 0.492
    # V = (R - Y) * 0.877
    
    r = images[:, 0:1, :, :]
    g = images[:, 1:2, :, :]
    b = images[:, 2:3, :, :]
    
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = (b - y) * 0.492
    v = (r - y) * 0.877
    
    return torch.cat([y, u, v], dim=1)

def yuv_to_rgb(images):
    # images: [B, 3, H, W] (Y, U, V)
    # Returns: [B, 3, H, W] (R, G, B)
    
    y = images[:, 0:1, :, :]
    u = images[:, 1:2, :, :]
    v = images[:, 2:3, :, :]
    
    r = y + v / 0.877
    b = y + u / 0.492
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    
    return torch.cat([r, g, b], dim=1)

class ProceduralDetailRestoration:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "reference_image": ("IMAGE",),
                "mode": (["auto", "manual"],),
                "blur_sigma": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 100.0, "step": 0.1}),
                "gain_clamp": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 100.0, "step": 0.1}),
                "gain_smoothing_sigma": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 50.0, "step": 0.1}),
                "temporal_smoothing": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
                "detail_transfer_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "noise_floor": ("FLOAT", {"default": 0.01, "min": 0.0, "max": 1.0, "step": 0.001}),
                "noise_injection_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.05}),
                "internal_upscale_factor": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 4.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("enhanced_images",)
    FUNCTION = "restore_detail"
    CATEGORY = "Video Essentials"

    def restore_detail(self, images, reference_image, mode, blur_sigma, gain_clamp, gain_smoothing_sigma, temporal_smoothing, detail_transfer_strength, noise_floor, noise_injection_strength, internal_upscale_factor):
        # Ensure inputs are on the right device and format
        # ComfyUI images are [B, H, W, C] in range [0, 1]
        
        # Process Reference
        if reference_image.shape[0] > 1:
            ref_img = reference_image[0:1]
        else:
            ref_img = reference_image
            
        # Convert to [B, C, H, W] for torch operations
        ref_tensor = ref_img.permute(0, 3, 1, 2)
        frames_tensor = images.permute(0, 3, 1, 2)
        
        B, C, H, W = frames_tensor.shape
        
        # Convert to YUV to process Luma only (prevents rainbow artifacts)
        frames_yuv = rgb_to_yuv(frames_tensor)
        ref_yuv = rgb_to_yuv(ref_tensor)
        
        # Extract Y and UV
        frames_y = frames_yuv[:, 0:1, :, :]
        frames_uv = frames_yuv[:, 1:3, :, :]
        
        ref_y = ref_yuv[:, 0:1, :, :]
        
        # Internal Upscaling
        target_h, target_w = H, W
        if internal_upscale_factor > 1.0:
            target_h = int(H * internal_upscale_factor)
            target_w = int(W * internal_upscale_factor)
            
            # Upscale Y channel
            frames_y = F.interpolate(frames_y, size=(target_h, target_w), mode='bicubic', align_corners=False)
            
            # Upscale UV channel (needed for recombination)
            frames_uv = F.interpolate(frames_uv, size=(target_h, target_w), mode='bicubic', align_corners=False)
            
            # Scale sigmas to match new resolution
            blur_sigma *= internal_upscale_factor
            gain_smoothing_sigma *= internal_upscale_factor
            
        # Ensure reference matches target resolution
        if ref_y.shape[2:] != (target_h, target_w):
             ref_y = F.interpolate(ref_y, size=(target_h, target_w), mode='bicubic', align_corners=False)
        
        # Kernel size for blur. 6*sigma is a good rule of thumb.
        kernel_size = int(6 * blur_sigma) | 1 # Ensure odd
        gain_kernel_size = int(6 * gain_smoothing_sigma) | 1
        
        # 1. Decompose Reference (Y Channel)
        ref_base = apply_gaussian_blur(ref_y, kernel_size, blur_sigma)
        ref_detail = ref_y - ref_base
        E_ref = torch.abs(ref_detail)
        
        outputs_y = []
        prev_gain = None
        prev_frame_y = None
        
        # Epsilon for division stability
        epsilon = 1e-4
        
        for i in range(B):
            frame_y = frames_y[i:i+1] # [1, 1, H, W]
            
            # 2. Decompose Frame (Y Channel)
            frame_base = apply_gaussian_blur(frame_y, kernel_size, blur_sigma)
            frame_detail = frame_y - frame_base
            E_frame = torch.abs(frame_detail)
            
            # Auto Mode Logic
            current_noise_floor = noise_floor
            current_gain_clamp = gain_clamp
            current_noise_injection = noise_injection_strength
            
            if mode == "auto":
                # Estimate noise floor using MAD (Median Absolute Deviation)
                # detail is centered at 0, so abs(detail) is the deviation
                mad = torch.median(E_frame)
                sigma_est = mad / 0.6745
                # Set floor to 3 sigma to cover 99% of noise
                current_noise_floor = max(1e-4, sigma_est.item() * 3.0)
                
                # Auto clamp: generous to allow restoration, relying on noise floor to prevent artifacts
                current_gain_clamp = 5.0 
                
                # Auto noise injection: fill the gap
                current_noise_injection = 1.0

            # 3. Compute Gain with Noise Floor
            # Apply noise floor to E_frame to prevent division by near-zero (amplifying noise)
            E_frame_clamped = torch.max(E_frame, torch.tensor(current_noise_floor, device=frame_y.device))
            
            raw_gain = E_ref / (E_frame_clamped + epsilon)
            
            # Edge-Aware Masking
            # Calculate edge map using Sobel-like filter on the base image (structure)
            # We use the base image because it's less noisy
            
            # Simple gradient magnitude
            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=frame_y.device).view(1, 1, 3, 3)
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=frame_y.device).view(1, 1, 3, 3)
            
            # Pad for convolution
            frame_padded = F.pad(frame_y, (1, 1, 1, 1), mode='replicate')
            
            grad_x = F.conv2d(frame_padded, sobel_x)
            grad_y = F.conv2d(frame_padded, sobel_y)
            edge_map = torch.sqrt(grad_x**2 + grad_y**2)
            
            # Normalize edge map roughly to 0-1
            edge_map = torch.clamp(edge_map * 5.0, 0.0, 1.0)
            
            # Modulate gain based on edges
            # On edges (edge_map ~ 1.0), we allow full gain (sharpness)
            # In flat areas (edge_map ~ 0.0), we reduce gain to prevent artifacting
            # But we don't want to kill texture completely, so we blend
            
            # User could control this "edge_bias", but for now let's hardcode a sensible blend
            # gain = gain * (0.5 + 0.5 * edge_map) 
            # This means flat areas get 50% of the calculated gain, edges get 100%
            
            gain = raw_gain * (0.5 + 0.5 * edge_map)

            # Clamp
            gain = torch.clamp(gain, min=1.0, max=current_gain_clamp)
            
            # 4. Spatial Smoothing
            if gain_smoothing_sigma > 0:
                gain = apply_gaussian_blur(gain, gain_kernel_size, gain_smoothing_sigma)
            
            # 5. Temporal Smoothing
            if prev_gain is not None and prev_frame_y is not None:
                # Motion-Adaptive Smoothing
                # Calculate pixel-wise difference between current and previous frame
                motion_diff = torch.abs(frame_y - prev_frame_y)
                
                # Blur the motion map slightly to be robust to noise
                # We use a larger kernel for this to cover edges better
                motion_diff = apply_gaussian_blur(motion_diff, 9, 1.5)
                
                # Calculate motion factor: 0.0 = static, 1.0 = motion
                # Sensitivity: diff of 0.02 (2% luma change) starts triggering motion
                # Increased sensitivity to prevent ghosting
                motion_factor = torch.clamp(motion_diff * 50.0, 0.0, 1.0)
                
                # Adaptive weight:
                # If motion is high, weight -> 1.0 (use current gain, ignore prev)
                # If motion is low, weight -> temporal_smoothing (blend with prev)
                adaptive_weight = torch.max(torch.tensor(temporal_smoothing, device=gain.device), motion_factor)
                
                gain = adaptive_weight * gain + (1.0 - adaptive_weight) * prev_gain
            
            prev_gain = gain
            prev_frame_y = frame_y
            
            # 6. Reconstruct
            # Apply detail transfer strength
            effective_gain = 1.0 + (gain - 1.0) * detail_transfer_strength
            
            restored_detail = frame_detail * effective_gain
            
            # 7. Noise Injection
            if current_noise_injection > 0:
                # Calculate how much energy we FAILED to restore or chose not to restore due to clamping
                current_energy = torch.abs(restored_detail)
                missing_energy = E_ref - current_energy
                missing_energy = torch.clamp(missing_energy, min=0.0)
                
                # Generate noise
                # Use grayscale noise (1 channel)
                noise = torch.randn((1, 1, frame_y.shape[2], frame_y.shape[3]), device=frame_y.device)
                
                # Scale noise by missing energy and user strength
                injected_noise = noise * missing_energy * current_noise_injection
                
                restored_detail = restored_detail + injected_noise

            restored_frame_y = frame_base + restored_detail
            
            outputs_y.append(restored_frame_y)
            
        # Concatenate Y channels
        output_y_tensor = torch.cat(outputs_y, dim=0)
        
        # Recombine with UV
        # frames_uv is [B, 2, H, W]
        output_yuv_tensor = torch.cat([output_y_tensor, frames_uv], dim=1)
        
        # Convert back to RGB
        output_tensor = yuv_to_rgb(output_yuv_tensor)
        
        # Downscale if needed
        if internal_upscale_factor > 1.0:
             output_tensor = F.interpolate(output_tensor, size=(H, W), mode='area')
             
        output_tensor = torch.clamp(output_tensor, 0.0, 1.0)
        output_images = output_tensor.permute(0, 2, 3, 1)
        
        return (output_images,)
