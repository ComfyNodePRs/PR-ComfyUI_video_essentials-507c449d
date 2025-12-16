import torch
import torch.nn.functional as F
from comfy.utils import ProgressBar
from .utils import LaplacianPyramid, warp_image

try:
    from .optical_flow import get_raft_model
except ImportError:
    pass

class ProceduralDetailRestorationV2:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),  # [B, H, W, C]
                "reference_image": ("IMAGE",), # [1, H, W, C]
                "detail_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "pyramid_levels": ("INT", {"default": 3, "min": 1, "max": 5}),
                "occlusion_threshold": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}),
                "mask_dilation": ("INT", {"default": 4, "min": 0, "max": 50}),
                "batch_size": ("INT", {"default": 8, "min": 1, "max": 64}),
                "enable_optical_flow": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "opt_flow": ("OPTICAL_FLOW",), # Placeholder
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("restored_images", "confidence_mask")
    FUNCTION = "restore"
    CATEGORY = "Video Essentials/Detail Restoration"

    def _calculate_flow_batch(self, curr, prev, device):
        # curr, prev: [B, C, H, W] (0-1 range)
        # Returns flow: [B, H, W, 2]
        
        raft_model, raft_transforms = get_raft_model(device)
        
        # RAFT expects 0-255
        curr_raft = curr * 255.0
        prev_raft = prev * 255.0
        
        # Transforms
        img1, img2 = raft_transforms(curr_raft, prev_raft)
        
        with torch.no_grad():
            # RAFT(img1, img2) -> Flow(1->2)
            # We want Flow(Curr -> Ref) so we can warp Ref to Curr
            # So we pass (Curr, Ref)
            list_of_flows = raft_model(img1, img2)
            predicted_flow = list_of_flows[-1] # [B, 2, H, W]
            
        return predicted_flow.permute(0, 2, 3, 1) # [B, H, W, 2]

    def _get_gaussian_kernel(self, device, channels=3, kernel_size=7, sigma=2.0):
        # Create 1D kernel
        coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - (kernel_size - 1) / 2
        kernel = torch.exp(-coords**2 / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        
        # Reshape for depthwise conv
        k_x = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
        k_y = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
        return k_x, k_y

    def _gaussian_blur_2d(self, x, k_x, k_y):
        # x: [B, C, H, W]
        channels = x.shape[1]
        
        # Apply
        x = F.conv2d(x, k_x, padding=(0, k_x.shape[3]//2), groups=channels)
        x = F.conv2d(x, k_y, padding=(k_y.shape[2]//2, 0), groups=channels)
        return x

    def _calculate_local_energy(self, x, k_x, k_y):
        # x: [B, C, H, W]
        sq = x * x
        blurred_sq = self._gaussian_blur_2d(sq, k_x, k_y)
        energy = torch.sqrt(torch.clamp(blurred_sq, min=1e-6))
        return energy

    def restore(self, images, reference_image, detail_strength, pyramid_levels, occlusion_threshold, mask_dilation, batch_size, enable_optical_flow, opt_flow=None):
        device = images.device
        B, H, W, C = images.shape
        
        # Ensure NCHW for processing
        images_nchw = images.permute(0, 3, 1, 2)
        ref_nchw = reference_image.permute(0, 3, 1, 2)
        
        # Prepare Reference Batch
        if ref_nchw.shape[0] == 1:
            ref_batch_full = ref_nchw.repeat(B, 1, 1, 1)
        else:
            # If ref has multiple frames, assume 1:1 mapping or repeat last
            if ref_nchw.shape[0] < B:
                # Pad with last frame
                last_frame = ref_nchw[-1:]
                padding = last_frame.repeat(B - ref_nchw.shape[0], 1, 1, 1)
                ref_batch_full = torch.cat([ref_nchw, padding], dim=0)
            else:
                ref_batch_full = ref_nchw[:B]

        # Initialize Pyramid
        pyr = LaplacianPyramid(levels=pyramid_levels, device=device)
        
        # Pre-compute Gaussian kernels for energy calculation
        k_x, k_y = self._get_gaussian_kernel(device, channels=C)
        
        restored_chunks = []
        mask_chunks = []
        
        pbar = ProgressBar(B)
        
        # Process in chunks to save VRAM
        for i in range(0, B, batch_size):
            end = min(i + batch_size, B)
            chunk_imgs = images_nchw[i:end]
            chunk_refs = ref_batch_full[i:end]
            current_batch_size = end - i
            
            # 1. Calculate Flow (Vectorized)
            if enable_optical_flow:
                if opt_flow is not None:
                    # Placeholder: If we had flow, we'd slice it here
                    flow = torch.zeros((current_batch_size, H, W, 2), device=device)
                else:
                    flow = self._calculate_flow_batch(chunk_imgs, chunk_refs, device)
                
                # 2. Warp Reference
                warped_refs = warp_image(chunk_refs, flow)
            else:
                # No flow, no warp. Assume aligned.
                warped_refs = chunk_refs
            
            # 3. Occlusion Masking
            diff = torch.abs(warped_refs - chunk_imgs)
            error_map = torch.mean(diff, dim=1, keepdim=True) # [B, 1, H, W]
            mask = (error_map < occlusion_threshold).float()
            
            if mask_dilation > 0:
                k_size = 2 * mask_dilation + 1
                mask = -F.max_pool2d(-mask, kernel_size=k_size, stride=1, padding=mask_dilation)
            
            mask_chunks.append(mask)
            
            # 4. Decompose
            pyr_curr = pyr.decompose(chunk_imgs)
            pyr_ref = pyr.decompose(warped_refs)
            
            # 5. Restoration (Per Level)
            pyr_restored = []
            
            for lvl in range(len(pyr_curr) - 1):
                band_curr = pyr_curr[lvl]
                band_ref = pyr_ref[lvl]
                
                # Downsample mask
                h_lvl, w_lvl = band_curr.shape[2], band_curr.shape[3]
                mask_lvl = F.interpolate(mask, size=(h_lvl, w_lvl), mode='bilinear', align_corners=False)
                
                # Energy & Gain
                energy_curr = self._calculate_local_energy(band_curr, k_x, k_y)
                energy_ref = self._calculate_local_energy(band_ref, k_x, k_y)
                
                gain = energy_ref / (energy_curr + 1e-6)
                gain = torch.clamp(gain, 0.0, 5.0)
                
                effective_gain = 1.0 + (gain - 1.0) * detail_strength
                
                # Apply
                restored_band = band_curr * effective_gain
                final_band = restored_band * mask_lvl + band_curr * (1.0 - mask_lvl)
                pyr_restored.append(final_band)
            
            # Append residual
            pyr_restored.append(pyr_curr[-1])
            
            # 6. Reconstruct
            chunk_restored = pyr.reconstruct(pyr_restored)
            restored_chunks.append(chunk_restored)
            
            pbar.update(current_batch_size)
            
        # Assemble
        output = torch.cat(restored_chunks, dim=0)
        output_masks = torch.cat(mask_chunks, dim=0)
        
        # NHWC
        output = output.permute(0, 2, 3, 1)
        output_masks = output_masks.permute(0, 2, 3, 1).squeeze(-1)
        
        output = torch.clamp(output, 0.0, 1.0)
        
        return (output, output_masks)
