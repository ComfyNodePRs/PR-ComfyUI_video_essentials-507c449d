# Procedural Detail Restoration Node  
*(Reference-Guided, Non-Diffusion)*

## 1. Purpose & Visual Goal

### Problem This Node Solves
When chaining short WAN video clips or reusing generated frames as conditioning, **local contrast and fine detail degrade over time** due to:
- VAE smoothing
- Temporal attention averaging
- Over-conditioning on already-blurred frames

This node provides a **cheap, deterministic, non-diffusion method** to restore:
- Local contrast
- Micro-detail
- Edge crispness

**Without:**
- Inventing new structure
- Altering motion
- Causing temporal flicker

---

### Visual Goal (Human-Readable)
> “Make the video frames look as crisp as the reference image again,  
> without changing shapes, motion, or overall lighting.”

The output should:
- Preserve geometry exactly
- Preserve motion exactly
- Increase perceived sharpness
- Increase local contrast
- Be temporally stable

---

## 2. High-Level Concept

This node does **reference-guided detail gain**, not deblurring.

Key idea:
> WAN outputs lose *amplitude* of existing detail, not structure.  
> We restore detail by **boosting what is already present**, guided by a clean reference.

This is closer to:
- Local contrast normalization
- Frequency-band gain correction
- SSIM-inspired guidance

And **explicitly not**:
- Inverse blur
- Super-resolution
- Hallucination
- Diffusion

---

## 3. Node Inputs & Outputs

### Inputs
1. **Reference Image**
   - Single image
   - Sharp, high-quality
   - Same subject / identity as video
   - Same resolution as frames

2. **Image Batch**
   - Video frames
   - Shape: `[T, H, W, C]`
   - Already temporally coherent

### Output
- **Enhanced Image Batch**
  - Same shape as input
  - Only local detail & contrast adjusted

---

## 4. Algorithm Overview

### Core Decomposition
Each image is decomposed into:
```
image = base + detail
```

Where:
- `base` = low-frequency content
- `detail` = high-frequency residual

This is done **both** for:
- Reference image
- Each video frame

---

## 5. Detailed Algorithm (Step-by-Step)

### Step 1 — Frequency Decomposition
Use a **low-pass filter** (Gaussian or bilateral):

```
base = lowpass(image)
detail = image - base
```

Recommended:
- Gaussian blur
- σ ≈ 1.5–2.5 pixels
- Same parameters for reference and frames

---

### Step 2 — Compute Detail Energy
Measure high-frequency content:

```
E = abs(detail)
```

Compute:
- `E_ref` from reference
- `E_frame` from each frame

---

### Step 3 — Compute Gain Map (NOT a delta)

```
gain = E_ref / (E_frame + ε)
gain = clamp(gain, min=1.0, max=G)
```

Recommended:
- `ε = 1e-4`
- `G = 1.2–1.5`

Rules:
- Never reduce detail
- Never over-amplify
- Never invent detail

---

### Step 4 — Spatial Smoothing of Gain

```
gain = lowpass(gain)
```

Use:
- Gaussian σ ≈ 0.5–1.0

---

### Step 5 — Temporal Smoothing (Critical)

```
gain_t = α * gain_t + (1 - α) * gain_{t-1}
```

Recommended:
- `α ≈ 0.6–0.8`

---

### Step 6 — Reconstruct Frame

```
detail_restored = detail_frame * gain
output = base_frame + detail_restored
```

Clamp output to valid range.

---

## 6. Why This Works

- WAN preserves structure but attenuates detail amplitude
- This restores existing signal
- Motion and geometry remain unchanged
- Diffusion models can further refine clean inputs

---

## 7. What This Node MUST NOT Do

- Invent edges
- Shift geometry
- Modify motion
- Apply global contrast curves
- Over-amplify noise
- Depend on perfect alignment

If reference mismatch is high:
- Clamp gain to 1.0 (no-op)

---

## 8. Pipeline Placement

Recommended:
1. Before clip handoff
2. Before re-encoding to latent
3. Before latent delta computation
4. Before partial diffusion refinement

Avoid:
- After final encode

---

## 9. Minimal Pseudocode

```python
def restore_detail(reference, frames):
    ref_base   = gaussian_blur(reference, sigma=2.0)
    ref_detail = reference - ref_base
    E_ref = abs(ref_detail)

    outputs = []
    prev_gain = None

    for frame in frames:
        base   = gaussian_blur(frame, sigma=2.0)
        detail = frame - base
        E_frame = abs(detail)

        gain = E_ref / (E_frame + 1e-4)
        gain = clamp(gain, 1.0, 1.3)
        gain = gaussian_blur(gain, sigma=0.8)

        if prev_gain is not None:
            gain = 0.7 * gain + 0.3 * prev_gain
        prev_gain = gain

        restored = base + detail * gain
        outputs.append(clamp(restored, 0.0, 1.0))

    return outputs
```

---

## 10. Design Philosophy

> **Restore signal, don’t invent it.**  
> **Amplify detail, don’t hallucinate it.**  
> **Motion is sacred.**

---

## 11. Implementation Details

**Status**: Implemented  
**File**: `nodes.py` (Class: `ProceduralDetailRestoration`)  
**Category**: Video Essentials

### Parameters
The implementation exposes the following parameters to fine-tune the restoration process:

| Parameter | Default | Range | Description |
| :--- | :--- | :--- | :--- |
| `blur_sigma` | 2.0 | 0.1 - 10.0 | Sigma for the Gaussian blur used to separate base (low-freq) and detail (high-freq) layers. |
| `gain_clamp` | 1.3 | 1.0 - 5.0 | Maximum allowed gain multiplier. Prevents noise explosion or artifacts. |
| `gain_smoothing_sigma` | 0.8 | 0.0 - 5.0 | Sigma for smoothing the gain map spatially. Reduces harsh transitions in enhancement. |
| `temporal_smoothing` | 0.7 | 0.0 - 1.0 | Strength of the temporal filter (AR). Higher values blend more with the previous frame's gain map to reduce flickering. |
| `detail_transfer_strength` | 1.0 | 0.0 - 2.0 | Global multiplier for the applied gain effect. 0.0 = No effect, 1.0 = Full calculated effect. |

### Technical Notes
- **Gaussian Blur**: Implemented using separable 1D convolutions for efficiency.
- **Gain Calculation**: `Gain = E_ref / (E_frame + epsilon)`.
- **Temporal Consistency**: Uses an autoregressive filter on the gain map: `current_gain = alpha * current_gain + (1 - alpha) * prev_gain`.
- **Device Support**: Fully compatible with CUDA/MPS (runs on the same device as input tensors).
