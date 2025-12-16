import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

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

def warp_image(image, flow):
    """
    Warp an image using optical flow.
    image: [B, C, H, W]
    flow: [B, H, W, 2] (pixels)
    """
    B, C, H, W = image.shape
    
    # Create meshgrid
    grid_y, grid_x = torch.meshgrid(torch.arange(H, device=image.device), torch.arange(W, device=image.device), indexing='ij')
    grid = torch.stack((grid_x, grid_y), dim=-1).float() # [H, W, 2]
    grid = grid.unsqueeze(0).repeat(B, 1, 1, 1) # [B, H, W, 2]
    
    # Add flow to grid
    vgrid = grid + flow
    
    # Normalize to [-1, 1]
    vgrid[:, :, :, 0] = 2.0 * vgrid[:, :, :, 0] / max(W - 1, 1) - 1.0
    vgrid[:, :, :, 1] = 2.0 * vgrid[:, :, :, 1] / max(H - 1, 1) - 1.0
    
    return F.grid_sample(image, vgrid, mode='bilinear', padding_mode='border', align_corners=True)
