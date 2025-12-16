import torch
import torch.nn.functional as F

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
