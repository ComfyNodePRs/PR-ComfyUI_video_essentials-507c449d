# Plan of Record: ComfyUI Video Essentials

**Date:** December 16, 2025
**Status:** Active Development
**Package Name:** `comfyui_video_essentials`

## 1. Project Overview
This project is a collection of essential custom nodes for ComfyUI, focused on video processing, batch management, and detail restoration. The goal is to provide robust tools for high-quality video generation workflows, specifically addressing issues like texture degradation and temporal consistency.

## 2. Architecture & Structure
The project is undergoing a refactor (Target Date: Dec 16, 2025) to move from a monolithic structure to a modular, idempotent design.

**Refactor Goals:**
1.  **Idempotency:** Each node resides in its own file. Editing one node should not affect others.
2.  **Encapsulation:** Shared logic (utils) is separated from node definitions.
3.  **Absolute Imports:** All imports must be absolute relative to the package root (e.g., `from ComfyUI_video_essentials.video_essentials.utils...`) to prevent namespace collisions.

**Code Quality Guidelines:**
*   **Module Size:** Files should be small and focused.
*   **Imports:** Use absolute imports for internal dependencies.

**Target Directory Structure:**

```text
ComfyUI_video_essentials/
├── __init__.py                  # Entry point, exports nodes to ComfyUI
├── pyproject.toml               # Package metadata & dependencies
├── js/                          # Frontend assets (if any)
└── video_essentials/            # Source Code Sub-package
    ├── __init__.py              # Aggregates exports from nodes/
    ├── nodes/                   # One file per node (Idempotent & Contained)
    │   ├── __init__.py
    │   ├── get_last_images.py
    │   ├── trim_image_batch.py
    │   ├── image_batch_splitter.py
    │   ├── image_batch_multi.py
    │   ├── optical_flow_advection.py
    │   ├── procedural_detail_restoration.py      # V1
    │   └── procedural_detail_restoration_v2.py   # V2
    └── utils/                   # Shared logic
        ├── __init__.py
        ├── image.py             # Image processing (Blur, YUV conversion)
        ├── flow.py              # Optical Flow helpers (RAFT model, Warping)
        └── pyramid.py           # Laplacian Pyramid logic
```

## 3. Node Reference

| Node Name (Display) | Class Name | Description | Status |
| :--- | :--- | :--- | :--- |
| **Get Images (Front/Back)** | `GetLastImages` | Retrieves the first N and last N images from a batch. Useful for looping or transition logic. | Stable |
| **Image Batch Multi (Crossfade)** | `ImageBatchMulti` | Combines two image batches with an optional crossfade transition. | Stable |
| **Trim Image Batch** | `TrimImageBatch` | Trims frames from the start or end of a batch. | Stable |
| **Image Batch Splitter** | `ImageBatchSplitter` | Splits a batch into smaller chunks (e.g., for processing in parts). | Stable |
| **Procedural Detail Restoration** | `ProceduralDetailRestoration` | V1 implementation of detail injection. Simple frequency-based restoration. | Legacy |
| **Optical Flow Advection (EbSynth)** | `OpticalFlowAdvection` | Uses RAFT optical flow to advect (push) pixels from a source frame to target frames. | Stable |
| **Procedural Detail Restoration V2** | `ProceduralDetailRestorationV2` | **[NEW]** Advanced restoration using Laplacian Pyramids, Optical Flow alignment, and Occlusion Masking. | **Beta / In-Dev** |
| **Image Batch Smart Join** | `ImageBatchSmartJoin` | **[NEW]** Concatenates batches with selective trimming and crossfading to prevent temporal jumps. | **Planned** |

## 4. Feature Deep Dive: Procedural Detail Restoration V2

**Goal:** Restore high-frequency texture and local contrast lost during video generation (e.g., by WAN or SVD models) without introducing ghosting or temporal artifacts.

**Core Logic (Implemented):**
1.  **Laplacian Pyramid Decomposition:** Breaks images into frequency bands (Fine, Mid, Coarse).
2.  **Motion Alignment:** Uses Optical Flow (RAFT) to warp the *Reference Image* to align with the *Current Frame*.
3.  **Occlusion Masking:** Calculates the difference (Delta) between the Warped Reference and Current Frame. Large differences imply new objects/occlusions -> Restoration is disabled in these areas.
4.  **Energy-Based Injection:** Compares local variance (energy) of the Reference vs. Current. If Current is blurry (low energy), it boosts the signal to match the Reference.

**Current Implementation Status:**
*   [x] **Class Structure:** `ProceduralDetailRestorationV2` node created in `detail_restoration.py`.
*   [x] **Pyramid Logic:** `LaplacianPyramid` class implemented and verified with unit tests.
*   [x] **Flow Integration:** Integrated `get_raft_model` for internal flow calculation.
*   [x] **Masking & Gain:** Implemented the energy calculation and confidence masking logic.
*   [x] **Optimization:** Vectorized execution and mini-batching implemented.
*   [ ] **Temporal Stability:** (Phase 4) Logic to smooth the gain map over time to prevent flickering is **pending**.
*   [ ] **External Flow Input:** The node accepts an `opt_flow` input, but the logic to use it is currently a placeholder.

**Planned Features (Brainstorming):**
*   **Optical Flow Toggle:** User control to enable/disable RAFT alignment. Useful for static scenes to prevent ghosting.
*   **SSIM Safety Rail:** Post-restoration check using Structural Similarity Index (SSIM) to detect and revert ringing/structural distortions.

**Input Parameters & Usage:**
*   **`opt_flow` (Optional):** Currently a **placeholder**. Leave this empty. The node automatically calculates Optical Flow internally using RAFT. Connecting a node here will currently result in no-op or static flow.
*   **`occlusion_threshold`:** Controls the sensitivity for detecting "new" objects vs. the reference.
    *   *Lower values* = Stricter (more likely to mask out areas, safer against ghosting).
    *   *Higher values* = Looser (allows more restoration, risk of ghosting on moving objects).
*   **`mask_dilation`:** Expands the occlusion mask to be conservative.
    *   Helps remove "halos" around occluded objects.
    *   *Value:* Radius in pixels to erode the safe zone.

## 5. Optimization Plan: ProceduralDetailRestorationV2
initial implementation ran slowly due to serial processing.

*   **Current State (Dec 16, 2025):**
    *   **COMPLETED:** Vectorized execution implemented.
    *   Processing is now done in mini-batches (default size: 8) to balance speed and VRAM.
    *   Optical Flow, Pyramids, and Restoration are computed in parallel on the GPU.

*   **Previous State (Legacy):**
    *   Processing was done frame-by-frame using a Python `for` loop.
    *   Optical Flow (RAFT), Pyramid Decomposition, and Restoration were triggered sequentially for each frame.
    *   **Impact:** High overhead from repeated CUDA kernel launches; GPU parallelism was underutilized.

*   **Refactor Strategy (Completed):**
    1.  **Vectorize `_calculate_flow`:** Modified to accept `[B, C, H, W]` and return `[B, H, W, 2]` flow fields in one pass.
    2.  **Vectorize `LaplacianPyramid`:** Ensured `decompose` and `reconstruct` handle batch dimensions natively.
    3.  **Vectorize Restoration Loop:** Replaced the per-frame loop with element-wise tensor operations for Energy, Gain, and Masking.
    4.  **Mini-Batching:** Implemented:** Replace the per-frame loop with element-wise tensor operations for Energy, Gain, and Masking.
    4.  **Mini-Batching:** Implement a "chunking" mechanism to process N frames at a time (e.g., 8-16) to prevent OOM errors on long videos.

*   **Upcoming Optimizations (Dec 16, 2025):**
    *   **Kernel Caching:** Pre-compute Gaussian kernels once per batch instead of re-allocating per frame/level.
    *   **Vectorized SSIM:** Implement SSIM using separable 2D convolutions (matrix operations) instead of pixel-wise loops.
    *   **Shared Convolutions:** Reuse the blurred variance maps for both Energy calculation and SSIM to reduce redundant compute.

## 6. Development Roadmap

### Immediate Tasks
1.  **Integration Testing:** Run V2 node in ComfyUI with real video inputs to assess visual quality and performance.
2.  **Temporal Smoothing:** Implement a temporal filter for the `Gain` or `Mask` to ensure restoration doesn't flicker between frames.
3.  **Optimization:** Verify memory usage (VRAM) with large batches. The current implementation processes frame-by-frame but keeps the model loaded.

### Future Improvements
*   **Expose Advanced Controls:** Allow users to tune gain per frequency band (e.g., "Boost Grain" vs "Boost Edges").
*   **External Flow Support:** Fully implement the `opt_flow` input to allow users to pass pre-calculated flow (saving VRAM/Time).

## 7. Technical Notes for Agents
*   **Imports:** Always use relative imports within the `video_essentials` package (e.g., `from .optical_flow import ...`).
*   **Dependencies:** `torch`, `torchvision`, `cv2` (opencv-python).
*   **Testing:** A standalone test block exists in `detail_restoration.py` for the Pyramid logic. Run it via `python -m ComfyUI_video_essentials.video_essentials.detail_restoration` (requires path setup) or by running the file directly if imports are handled.

## 8. Best Practices

### Structural Refactoring (Strangler Fig Approach)
To prevent accidental loss of working code during structural refactors, we follow a "strangler fig" approach:

1.  **Assess:** Analyze how the refactor changes the structure.
2.  **Sidecar:** Create new files/modules alongside the existing ones.
3.  **Copy & Shim:** 
    *   Copy logic to the new sidecar files.
    *   *Crucial:* Modify the old file to **import from the new file** instead of containing the logic itself. This validates the new code while keeping old paths valid.
4.  **Structure:** Create higher-level modules and set absolute imports.
5.  **Validate:** 
    *   Check for **Circular Imports** (common when extracting utils).
    *   Update `NODE_CLASS_MAPPINGS` to point to the new locations.
    *   Verify the node loads in ComfyUI.
6.  **Commit (Atomic):** Commit the new structure *before* deleting the old files.
7.  **Remove:** Delete the old modules/shims only after the new structure is committed and verified.
