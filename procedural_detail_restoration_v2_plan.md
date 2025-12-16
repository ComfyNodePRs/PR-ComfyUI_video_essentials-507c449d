# Procedural Detail Restoration V2: Motion-Aware Multi-Scale Plan

## 1. Goal & Approach

### The Problem
Video generation models (like WAN) suffer from **progressive degradation**:
- **Blurring:** High-frequency details (texture, grain) are lost over time.
- **Contrast Loss:** Local contrast flattens out.
- **Temporal Drift:** Attempting to fix this with static filters creates "shower door" artifacts where the texture stays still while the object moves.

### The Goal
Restore the **crispness, texture, and local contrast** of the original reference image into the generated video sequence, ensuring that:
1.  **Texture sticks to objects** (using Optical Flow).
2.  **New objects are respected** (no ghosting/hallucination on occluded areas).
3.  **Restoration happens at all scales** (from fine grain to structural edges).

### The Approach: "Motion-Aware Multi-Scale Detail Injection"
Instead of a simple pixel-wise comparison, we treat the video as a flow of information.

1.  **Motion Alignment (The "2-Pass" Logic):**
    *   We do not compare `Frame N` directly to `Frame 0` at the same coordinates.
    *   We calculate **Optical Flow** to understand where pixels in `Frame N` came from.
    *   We warp the **Reference Detail** to align with `Frame N`.

2.  **Multi-Scale Decomposition (The "Kernel" Logic):**
    *   We decompose images into **Frequency Pyramids** (Laplacian Pyramid).
    *   **High Frequency (Fine):** Noise, grain, pores.
    *   **Mid Frequency (Structure):** Edges, shapes.
    *   We calculate restoration gain *independently* for each band. This allows us to boost texture without over-sharpening edges (halos).

3.  **Occlusion Detection (The "Delta" Logic):**
    *   We calculate the **Delta** (difference) between the *Aligned Reference* and the *Current Frame*.
    *   **Low Delta:** The object is the same -> **Apply Restoration**.
    *   **High Delta:** The object has changed or is new -> **Disable Restoration** (prevent ghosting).

---

## 2. Targeted Visual Goals

| Feature | Current State (WAN Output) | Target State (Restored) |
| :--- | :--- | :--- |
| **Micro-Texture** | Smoothed out / Plastic-looking | **Crisp & Gritty** (matches Reference) |
| **Edges** | Soft / Fuzzy | **Sharp & Defined** |
| **Motion** | Fluid but blurry | **Fluid & Textured** (Texture moves with object) |
| **New Objects** | Often inherit background noise | **Clean** (No ghosting from previous frames) |
| **Contrast** | Washed out over time | **Punchy & Localized** |

---

## 3. Development Strategy & Roadmap

### Phase 1: The Foundation (Pyramids & Alignment) [COMPLETED]
*   **Goal:** Build the tools to break images apart and move them around.
*   **Tasks:**
    *   [x] Implement `LaplacianPyramid` class (Decompose/Reconstruct).
    *   [x] Integrate `OpticalFlow` (RAFT/Farneback) to generate flow fields between `Frame N` and `Frame N-1`.
    *   [x] Implement `Warp` function to align `Frame N-1` (or Ref) to `Frame N`.

### Phase 2: The "Delta" Engine (Occlusion Masking) [COMPLETED]
*   **Goal:** Determine *where* it is safe to restore detail.
*   **Tasks:**
    *   [x] Calculate `Warped_Ref`.
    *   [x] Calculate `Error_Map = Abs(Warped_Ref - Current_Frame)`.
    *   [x] Create `Confidence_Mask`:
        *   If `Error < Threshold`: Confidence = 1.0 (Safe to restore).
        *   If `Error > Threshold`: Confidence = 0.0 (Unsafe, new object).
    *   [x] *Refinement:* Use morphological operations (erode/dilate) to clean up the mask.

### Phase 3: The Restoration Logic (Gain Calculation) [COMPLETED]
*   **Goal:** Calculate how much to boost the signal.
*   **Tasks:**
    *   [x] For each Pyramid Level:
        *   Calculate `Energy_Ref` (Local Variance/Standard Deviation of Warped Ref).
        *   Calculate `Energy_Curr` (Local Variance of Current Frame).
        *   `Gain = Energy_Ref / (Energy_Curr + epsilon)`.
        *   Clamp Gain to prevent explosions.
    *   [x] **Apply:** `Restored_Band = Current_Band * Gain`.
    *   [x] **Mask:** `Final_Band = Lerp(Current_Band, Restored_Band, Confidence_Mask)`.

### Phase 4: Temporal Stability & Integration [NEXT]
*   **Goal:** Ensure the result doesn't flicker.
*   **Tasks:**
    *   Temporal Smoothing of the `Gain Map` (not the image).
    *   Reconstruct the image from the modified pyramid levels.
    *   Expose user controls: `Detail Strength`, `Occlusion Sensitivity`, `Frequency Weights` (e.g., boost High Freq more than Mid Freq).

## 4. Technical Architecture Diagram

```mermaid
graph TD
    Ref[Reference Image] --> PyrRef[Laplacian Pyramid]
    Curr[Current Frame] --> PyrCurr[Laplacian Pyramid]
    
    Curr --> FlowCalc[Optical Flow Calc]
    Prev[Previous Frame/Ref] --> FlowCalc
    
    FlowCalc --> FlowField[Flow Field]
    
    PyrRef --> Warper[Warp to Current]
    FlowField --> Warper
    
    Warper --> WarpedRefDetails[Warped Ref Details]
    
    WarpedRefDetails --> DeltaCalc[Delta/Error Calc]
    PyrCurr --> DeltaCalc
    
    DeltaCalc --> Mask[Confidence Mask]
    
    WarpedRefDetails --> EnergyRef[Energy Calc]
    PyrCurr --> EnergyCurr[Energy Calc]
    
    EnergyRef --> GainCalc[Gain Calculation]
    EnergyCurr --> GainCalc
    
    GainCalc --> ApplyGain[Apply Gain to Curr]
    Mask --> ApplyGain
    
    ApplyGain --> Reconstruct[Pyramid Reconstruction]
    Reconstruct --> Output[Restored Frame]
```

---

## 5. Optimization & Performance Strategy

The previous approach (V1) was slow due to redundant calculations and unoptimized convolutions. V2 will prioritize performance from the start.

### A. Amortization (Reuse)
*   **Pyramid Caching:** The Reference Image pyramid is static. Calculate it **once** and reuse it for every frame in the batch.
*   **Flow Reuse:** If the user has already calculated Optical Flow in a previous node (e.g., for interpolation), accept `OPTICAL_FLOW` as an optional input to skip recalculation.
*   **Shared Kernels:** Use separable Gaussian kernels (1D x 1D) instead of 2D kernels for pyramid construction. This reduces complexity from $O(K^2)$ to $O(2K)$.

### B. Resolution Management
*   **Low-Res Flow:** Optical Flow does not need to be calculated at full 4K resolution to guide texture restoration.
    *   *Strategy:* Downscale images by 2x or 4x for the Flow Calculation step, then upscale the flow field. This provides a massive speedup (RAFT is heavy) with negligible impact on alignment accuracy for texture.
*   **Low-Res Masking:** The "Occlusion Mask" (Delta) operates on structural differences. It can be calculated at a lower pyramid level (e.g., Level 1 or 2) and upscaled, rather than per-pixel at Level 0.

### C. Acceleration Techniques
*   **FP16 / Half Precision:** Run the entire pipeline in `float16` (half precision) on the GPU. Detail restoration does not require `float32` precision.
*   **Torch Compile:** Use `torch.compile` (if available in the environment) on the core restoration kernel (Pyramid Decompose -> Gain -> Reconstruct).
*   **Fused Kernels:** Instead of separate PyTorch ops for `Blur -> Subtract -> Variance`, write a custom JIT-compiled kernel or use `torch.nn.functional.unfold` to vectorize local variance calculations.

### D. Memory Efficiency
*   **In-Place Operations:** Where possible, perform arithmetic operations in-place (`tensor.add_()`) to reduce VRAM allocation overhead.
*   **Streaming:** If the batch size is large (e.g., >60 frames), process in chunks to avoid OOM errors, keeping only the necessary "Previous Frame" context in VRAM.

---

## 6. Implementation Handover Notes

**File Structure Recommendation:**
*   Create a new file `detail_restoration.py` (or similar) for the V2 logic to keep `nodes.py` clean.
*   Import the new node class in `__init__.py`.

**Dependencies:**
*   Ensure `torch`, `torchvision`, `cv2` (opencv-python) are available.
*   Reuse `optical_flow.py` logic where possible, but remember we need *backward flow* (Frame N -> Frame N-1) for tracking where pixels came from.

**First Task:**
*   Start with **Phase 1**: Implement the `LaplacianPyramid` class and a basic test case to verify it can decompose and reconstruct an image perfectly.

