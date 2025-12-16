import torch
import numpy as np
import cv2
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
from comfy.utils import ProgressBar
from enum import Enum

class ScaleMode(Enum):
    REFERENCE = "Reference (High Quality)"
    DRIVING = "Driving (Fast)"

# Global cache for RAFT model to avoid reloading weights from disk every execution
_RAFT_MODEL = None

def get_raft_model(device):
    global _RAFT_MODEL
    if _RAFT_MODEL is None:
        print("OpticalFlowAdvection: Loading RAFT model...")
        weights = Raft_Large_Weights.DEFAULT
        model = raft_large(weights=weights, progress=False)
        _RAFT_MODEL = model
    
    # Ensure model is on the correct device
    if next(_RAFT_MODEL.parameters()).device != device:
        _RAFT_MODEL.to(device)
    
    _RAFT_MODEL.eval()
    return _RAFT_MODEL, Raft_Large_Weights.DEFAULT.transforms()

class OpticalFlowAdvection:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),  # [1, H, W, C]
                "driving_video": ("IMAGE",),    # [N, H, W, C]
                "flow_method": (["Farneback (CPU)", "RAFT (GPU)"],), 
                "scale_mode": ([mode.value for mode in ScaleMode],),
                "decay_factor": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.01}),
                "blend_radius": ("INT", {"default": 5, "min": 0, "max": 100, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("warped_video", "validity_mask", "blended_video")
    FUNCTION = "advect"
    CATEGORY = "Video Essentials/Optical Flow"

    def advect(self, images, driving_video, flow_method, scale_mode, decay_factor, blend_radius):
        # Ensure reference image is single frame
        if images.shape[0] > 1:
            images = images[0:1]
            
        device = driving_video.device
        B = driving_video.shape[0]
        
        # 1. Determine Target Resolution (Output Resolution)
        if scale_mode == ScaleMode.REFERENCE.value:
            target_H, target_W = images.shape[1], images.shape[2]
        else: # Driving (Fast)
            target_H, target_W = driving_video.shape[1], driving_video.shape[2]
            
        # 2. Prepare Reference Image (Resize if needed)
        if images.shape[1] != target_H or images.shape[2] != target_W:
            ref_nchw = images.permute(0, 3, 1, 2)
            ref_nchw = F.interpolate(ref_nchw, size=(target_H, target_W), mode='bilinear', align_corners=False)
            images = ref_nchw.permute(0, 2, 3, 1)
            
        # 3. Prepare Driving Video for Blending (Resize if needed)
        # We keep a separate "driving_video_flow" for flow calculation to save speed
        driving_video_flow = driving_video # Original resolution
        
        if driving_video.shape[1] != target_H or driving_video.shape[2] != target_W:
            driving_nchw = driving_video.permute(0, 3, 1, 2)
            driving_nchw = F.interpolate(driving_nchw, size=(target_H, target_W), mode='bilinear', align_corners=False)
            driving_video_target = driving_nchw.permute(0, 2, 3, 1)
        else:
            driving_video_target = driving_video

        # 4. Initialize Output Tensors
        warped_video = torch.zeros((B, target_H, target_W, 3), dtype=torch.float32, device=device)
        blended_video = torch.zeros((B, target_H, target_W, 3), dtype=torch.float32, device=device)
        validity_mask = torch.zeros((B, target_H, target_W), dtype=torch.float32, device=device)
        
        # First frame setup
        warped_video[0] = images[0]
        blended_video[0] = images[0]
        validity_mask[0] = 1.0
        
        # 5. Initialize UV Grid at TARGET Resolution
        y_coords = torch.linspace(-1, 1, target_H, device=device)
        x_coords = torch.linspace(-1, 1, target_W, device=device)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        current_uv = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0) # [1, H, W, 2]
        identity_grid = current_uv.clone()
        
        # Reference image in NCHW for grid_sample
        ref_nchw = images.permute(0, 3, 1, 2).to(device) # [1, C, H, W]
        
        # 6. Setup Flow Model
        raft_model = None
        raft_transforms = None
        if "RAFT" in flow_method:
            raft_model, raft_transforms = get_raft_model(device)

        # 7. Loop
        pbar = ProgressBar(B)
        
        # Pre-convert for Farneback if needed
        if "Farneback" in flow_method:
            driving_np = (driving_video_flow.cpu().numpy() * 255).astype(np.uint8)
            prev_gray = cv2.cvtColor(driving_np[0], cv2.COLOR_RGB2GRAY)
        else:
            # RAFT expects [C, H, W] 0-255
            # driving_video_flow is [N, H, W, C] 0-1
            prev_img_raft = driving_video_flow[0].permute(2, 0, 1) * 255.0
            prev_img_raft = prev_img_raft.unsqueeze(0) # [1, C, H, W]
            
        for i in range(1, B):
            pbar.update(1)
            
            # Calculate Flow (at Flow Resolution)
            flow_tensor = None # [1, H_flow, W_flow, 2]
            
            if "Farneback" in flow_method:
                curr_gray = cv2.cvtColor(driving_np[i], cv2.COLOR_RGB2GRAY)
                flow = cv2.calcOpticalFlowFarneback(curr_gray, prev_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                flow_tensor = torch.from_numpy(flow).unsqueeze(0).to(device) # [1, H, W, 2]
                prev_gray = curr_gray
                
            elif "RAFT" in flow_method:
                curr_img_raft = driving_video_flow[i].permute(2, 0, 1) * 255.0
                curr_img_raft = curr_img_raft.unsqueeze(0)
                
                # Preprocess
                # We need to run transforms on the pair
                img1, img2 = raft_transforms(prev_img_raft, curr_img_raft)
                
                with torch.no_grad():
                    # RAFT outputs list of flows, last is final
                    # Input: img1, img2. Output: list of [N, 2, H, W]
                    # We want flow from Curr -> Prev (Backward Flow) for semi-lagrangian advection?
                    # Wait.
                    # Grid Advection: Grid_t = Grid_{t-1} + Flow_{t-1 -> t} ?
                    # If we have Grid_{t-1} which tells us where to look in Ref.
                    # And pixels move from t-1 to t by Flow.
                    # Then the pixel at x in t came from x - Flow in t-1.
                    # So Grid_t(x) = Grid_{t-1}(x - Flow)
                    # This requires Backward Flow (Curr -> Prev).
                    
                    # RAFT(img1, img2) gives flow from 1 -> 2.
                    # So we need RAFT(Curr, Prev).
                    list_of_flows = raft_model(img2, img1) 
                    predicted_flow = list_of_flows[-1] # [1, 2, H, W]
                
                flow_tensor = predicted_flow.permute(0, 2, 3, 1) # [1, H, W, 2]
                prev_img_raft = curr_img_raft

            # Upscale Flow to Target Resolution if needed
            H_flow, W_flow = flow_tensor.shape[1], flow_tensor.shape[2]
            
            if H_flow != target_H or W_flow != target_W:
                # Permute to [N, C, H, W] for interpolate
                flow_nchw = flow_tensor.permute(0, 3, 1, 2)
                flow_nchw = F.interpolate(flow_nchw, size=(target_H, target_W), mode='bilinear', align_corners=False)
                flow_tensor = flow_nchw.permute(0, 2, 3, 1)
                
                # Scale flow values
                # Flow is in pixels. If we upscale image by 2x, flow magnitude must double.
                x_scale = target_W / float(W_flow)
                y_scale = target_H / float(H_flow)
                flow_tensor[..., 0] *= x_scale
                flow_tensor[..., 1] *= y_scale

            # Normalize Flow to Grid Coordinates [-1, 1]
            # grid is -1 to 1. Width is 2.
            # flow_norm = flow_px / (Size/2)
            # Correct scaling for align_corners=True is 2 / (Size - 1)
            flow_norm = flow_tensor.clone()
            flow_norm[..., 0] *= 2.0 / max(1.0, target_W - 1.0)
            flow_norm[..., 1] *= 2.0 / max(1.0, target_H - 1.0)
            
            # Advect UV Grid
            # We want to sample from the PREVIOUS UV grid at the location (Identity + Flow)
            # Wait, logic check:
            # Grid_t(x) = Grid_{t-1}(x + flow_from_curr_to_prev(x))
            # sampling_grid = Identity + Flow(Curr->Prev)
            sampling_grid = identity_grid + flow_norm
            
            current_uv_nchw = current_uv.permute(0, 3, 1, 2)
            advected_uv_nchw = F.grid_sample(current_uv_nchw, sampling_grid, mode='bilinear', padding_mode='border', align_corners=True)
            current_uv = advected_uv_nchw.permute(0, 2, 3, 1)
            
            # Sample Reference
            warped_frame = F.grid_sample(ref_nchw, current_uv, mode='bilinear', padding_mode='zeros', align_corners=True)
            
            # Generate Mask
            # We need to advect the mask as well to track validity over time
            # If we sample from an invalid region in the previous frame, the current pixel is invalid
            # Also check if we are sampling from outside the frame (handled by padding_mode='zeros')
            
            # Current validity comes from:
            # 1. Are we sampling from a valid location in the previous frame? (sampling_grid inside [-1, 1])
            #    Actually grid_sample handles this with padding_mode='zeros' if we advect the mask.
            # 2. Was the previous location valid? (mask_{t-1})
            
            # We need to maintain a running mask
            if i == 1:
                current_mask = torch.ones((1, 1, target_H, target_W), device=device)
                
            # Advect mask
            # Use bilinear to soften edges or nearest to keep hard? Nearest is safer for validity.
            # But bilinear helps with anti-aliasing the mask. Let's use bilinear but threshold later?
            # Or just use bilinear and let it fade.
            current_mask = F.grid_sample(current_mask, sampling_grid, mode='bilinear', padding_mode='zeros', align_corners=True)
            
            # Also check if we hit the boundary of the reference image
            # This is implicitly handled because current_uv tracks the reference coordinates.
            # If current_uv is out of bounds, grid_sample(ref) gives 0.
            # But we want an explicit mask.
            
            # Check if current_uv is within [-1, 1]
            # This is a bit expensive to check every pixel.
            # Instead, we can sample a "reference mask" (all 1s) using current_uv.
            ref_validity = F.grid_sample(torch.ones((1, 1, target_H, target_W), device=device), current_uv, mode='nearest', padding_mode='zeros', align_corners=True)
            
            # Combine accumulated mask and reference validity
            combined_mask = current_mask * ref_validity
            
            # Smart Blending (Erode + Blur)
            mask_frame = combined_mask
            if blend_radius > 0:
                kernel_size = 2 * blend_radius + 1
                # Erode (using max pool on negative)
                mask_frame = -F.max_pool2d(-mask_frame, kernel_size=kernel_size, stride=1, padding=blend_radius)
                # Blur
                mask_frame = TF.gaussian_blur(mask_frame, kernel_size=kernel_size, sigma=float(blend_radius)/2.0)
            
            # Store
            warped_frame_nhwc = warped_frame.permute(0, 2, 3, 1).squeeze(0)
            mask_frame_hw = mask_frame.squeeze()
            
            warped_video[i] = warped_frame_nhwc
            validity_mask[i] = mask_frame_hw
            
            # Blend
            influence = max(0.0, 1.0 - (i / float(B)) * decay_factor)
            effective_mask = (mask_frame_hw * influence).unsqueeze(-1)
            blended_frame = warped_frame_nhwc * effective_mask + driving_video_target[i] * (1.0 - effective_mask)
            blended_video[i] = blended_frame

        return (warped_video, validity_mask, blended_video)