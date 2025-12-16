# Optical Flow Advection Node (EbSynth-like) Plan

## Goal
Create a ComfyUI node that performs texture advection using optical flow. This allows a single high-fidelity reference frame to be propagated across a video sequence based on the motion of a driving video, preserving texture sharpness better than autoregressive generation.

## Core Concept
Instead of warping the image frame-by-frame (which accumulates blur), we will advect a **UV Coordinate Grid**.
1.  Initialize a grid representing the coordinates of the Reference Frame.
2.  Calculate Optical Flow between consecutive frames of the Driving Video.
3.  Warp the Grid using the flow.
4.  Sample the Reference Frame using the distorted Grid.

## Node Specification

### Class Name
`OpticalFlowAdvection`

### Inputs
*   **`reference_image`** (`IMAGE`): The source texture (Frame 0). Shape: `[1, H, W, C]`.
*   **`driving_video`** (`IMAGE`): The sequence defining motion. Shape: `[N, H, W, C]`.
*   **`flow_method`** (`Enum`): Algorithm for flow calculation (e.g., `RAFT`, `Farneback` (for testing)).
*   **`decay_factor`** (`FLOAT`): Controls the temporal decay of the advection influence.
    *   0.0: No decay (100% advection influence where valid).
    *   1.0: Full decay (Linear fade to 0% influence by the last frame).
    *   Formula: `influence = 1.0 - (frame_index / total_frames) * decay_factor`

### Outputs
*   **`warped_video`** (`IMAGE`): The raw reference image deformed to match the driving video frames (contains artifacts/smears where invalid).
*   **`validity_mask`** (`MASK`): A mask indicating valid pixels vs. occluded/stretched areas.
*   **`blended_video`** (`IMAGE`): The composite result.
    *   Logic: `Output = Advected * (Mask * Influence) + Driving * (1 - (Mask * Influence))`
    *   Fills in occluded areas (Mask=0) with the Driving Video.
    *   Blends valid areas based on decay to prevent "melting" drift over time.

## Implementation Steps

### Phase 1: Basic Structure & Flow Calculation (Completed)
- [x] Create `OpticalFlowAdvection` class in `nodes.py`.
- [x] Implement basic Optical Flow calculation (`cv2.calcOpticalFlowFarneback`).
- [x] Implement UV Grid Advection (Semi-Lagrangian).

### Phase 2: Blending & Decay (Current)
- [ ] Add `decay_factor` input.
- [ ] Implement `blended_video` output.
- [ ] Apply blending logic: `Advected * effective_mask + Driving * (1 - effective_mask)`.

### Phase 3: Optimization & Refinement
- [ ] Add batch processing support.
- [ ] Optimize memory usage (flow tensors can be large).
- [ ] Add "Keyframe" support (resetting advection at specific intervals).
- [ ] Implement RAFT (GPU) flow method.

## Technical Notes
- **Coordinate System:** `grid_sample` uses normalized coordinates `[-1, 1]`. Need to convert carefully.
- **Dependencies:** `torch`, `torchvision`, `opencv-python`.
