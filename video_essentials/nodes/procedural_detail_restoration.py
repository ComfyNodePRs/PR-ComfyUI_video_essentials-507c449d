import torch
import torch.nn.functional as F
from ComfyUI_video_essentials.video_essentials.utils import apply_gaussian_blur, rgb_to_yuv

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
            
            # Gain = E_ref / E_frame
            # We want to boost detail where E_frame < E_ref
            gain = E_ref / (E_frame_clamped + epsilon)
            
            # Clamp Gain
            gain = torch.clamp(gain, 0.0, current_gain_clamp)
            
            # Smooth Gain Map (Spatial)
            if gain_smoothing_sigma > 0:
                gain = apply_gaussian_blur(gain, gain_kernel_size, gain_smoothing_sigma)
                
            # Temporal Smoothing (IIR Filter)
            if prev_gain is not None and temporal_smoothing > 0:
                gain = prev_gain * temporal_smoothing + gain * (1.0 - temporal_smoothing)
            prev_gain = gain
            
            # 4. Apply Gain
            # Enhanced Detail = Detail * (1 + (Gain - 1) * Strength)
            # If Gain=1, no change. If Gain=2, double detail.
            effective_gain = 1.0 + (gain - 1.0) * detail_transfer_strength
            enhanced_detail = frame_detail * effective_gain
            
            # 5. Noise Injection (Optional)
            # If E_frame is very low (flat area), we might want to inject some texture from reference or noise
            # Here we just add simple noise if the area is flat
            if current_noise_injection > 0:
                # Mask for flat areas
                flat_mask = (E_frame < current_noise_floor).float()
                noise = torch.randn_like(frame_y) * current_noise_floor * 0.5
                enhanced_detail = enhanced_detail + noise * flat_mask * current_noise_injection

            # Reconstruct
            enhanced_y = frame_base + enhanced_detail
            
            outputs_y.append(enhanced_y)
            
        # Concatenate
        outputs_y = torch.cat(outputs_y, dim=0)
        
        # Downscale if needed
        if internal_upscale_factor > 1.0:
            outputs_y = F.interpolate(outputs_y, size=(H, W), mode='bicubic', align_corners=False)
            frames_uv = F.interpolate(frames_uv, size=(H, W), mode='bicubic', align_corners=False)
            
        # Recombine YUV
        outputs_yuv = torch.cat([outputs_y, frames_uv], dim=1)
        
        # Convert back to RGB
        outputs_rgb = yuv_to_rgb(outputs_yuv)
        
        # Clamp to [0, 1]
        outputs_rgb = torch.clamp(outputs_rgb, 0.0, 1.0)
        
        # Back to [B, H, W, C]
        outputs_final = outputs_rgb.permute(0, 2, 3, 1)
        
        return (outputs_final,)
