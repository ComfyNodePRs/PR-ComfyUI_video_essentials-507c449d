import torch
import torch.nn.functional as F

class LaplacianPyramid:
    def __init__(self, levels=3, device='cpu'):
        self.levels = levels
        self.device = device
        self.kernel = self._get_gaussian_kernel().to(device)

    def _get_gaussian_kernel(self, kernel_size=5, sigma=1.0, channels=3):
        # Create a 1D Gaussian kernel
        x = torch.arange(kernel_size) - kernel_size // 2
        x = x.float()
        kernel_1d = torch.exp(-x**2 / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        return kernel_1d

    def _gaussian_blur(self, x):
        # x: [B, C, H, W]
        b, c, h, w = x.shape
        kernel = self.kernel.to(x.device)
        kernel_size = kernel.shape[0]
        padding = kernel_size // 2
        
        # Reshape kernel for depthwise conv
        # Vertical pass: [C, 1, K, 1]
        k_v = kernel.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
        # Horizontal pass: [C, 1, 1, K]
        k_h = kernel.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
        
        # Apply vertical blur
        x = F.conv2d(x, k_v, padding=(padding, 0), groups=c)
        # Apply horizontal blur
        x = F.conv2d(x, k_h, padding=(0, padding), groups=c)
        
        return x

    def _downsample(self, x):
        # Blur then subsample
        x = self._gaussian_blur(x)
        return x[:, :, ::2, ::2]

    def _upsample(self, x, target_size):
        # Upsample then blur (interpolation)
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

    def decompose(self, img):
        # img: [B, C, H, W]
        current = img
        pyramid = []
        
        for _ in range(self.levels):
            down = self._downsample(current)
            up = self._upsample(down, (current.shape[2], current.shape[3]))
            diff = current - up
            pyramid.append(diff)
            current = down
            
        pyramid.append(current) # The lowest frequency residual
        return pyramid

    def reconstruct(self, pyramid):
        # pyramid: [High Freq, ..., Low Freq]
        current = pyramid[-1]
        
        for i in range(self.levels - 1, -1, -1):
            up = self._upsample(current, (pyramid[i].shape[2], pyramid[i].shape[3]))
            current = up + pyramid[i]
            
        return current
