# Plan of Record: Image Batch Smart Join

**Date:** December 16, 2025
**Status:** Planned
**Feature Branch:** `feature/ImageBatchSmartJoin`

## 1. Goal
Create a new node `ImageBatchSmartJoin` that allows users to concatenate multiple image batches into a single contiguous sequence with intelligent transition handling. The node will address the common issue of "garbage frames" at the start or end of generated clips by allowing selective trimming and crossfading.

**Key Features:**
*   **Multi-Input:** Accepts a variable number of image batches (dynamic inputs).
*   **Selective Trimming:** Allows trimming frames from either the *end* of the previous batch OR the *start* of the next batch (user selectable) to prevent temporal jumps.
*   **Crossfade:** Blends the joined batches over a specified number of frames to smooth the transition.

## 2. Logic & Design

### Inputs
*   `images_1`, `images_2`: Required initial inputs (IMAGE).
*   `...`: Dynamic inputs (`images_3`, `images_4`, etc.) handled via `**kwargs`.
*   `trim_count` (INT): Number of frames to remove at each junction.
*   `trim_direction` (ENUM):
    *   `"trim_from_end_of_prev"`: Removes `trim_count` frames from the end of the first batch in the pair.
    *   `"trim_from_start_of_next"`: Removes `trim_count` frames from the start of the second batch in the pair.
*   `crossfade_count` (INT): Number of frames to overlap and blend.

### Algorithm
For each pair of batches (A, B):
1.  **Trim:**
    *   If `trim_from_end_of_prev`: `A = A[:-trim_count]` (if trim_count > 0).
    *   If `trim_from_start_of_next`: `B = B[trim_count:]` (if trim_count > 0).
2.  **Crossfade:**
    *   Identify overlap region: `overlap = crossfade_count`.
    *   Extract `A_fade = A[-overlap:]` and `B_fade = B[:overlap]`.
    *   Generate alpha mask (0 to 1).
    *   Blend: `Result = A_fade * (1-alpha) + B_fade * alpha`.
    *   Concatenate: `A[:-overlap] + Result + B[overlap:]`.

## 3. Reusable Code
We will leverage existing logic from the codebase to ensure consistency and reduce duplication.

*   **Dynamic Inputs:** Reference `ImageBatchMulti` for handling `**kwargs` and sorting inputs.
*   **Crossfade Logic:** Reference `ImageBatchMulti` for the blending math (alpha generation, broadcasting).
*   **Trimming Logic:** Reference `TrimImageBatch` for safe slicing (handling cases where trim > length).
*   **Resizing:** Reference `comfy.utils.common_upscale` (used in `ImageBatchMulti`) to ensure batches have matching dimensions before concatenation.

## 4. Development Strategy
We will follow the project's "Strangler Fig" / Modular approach.

1.  **New File:** Create `video_essentials/nodes/image_batch_smart_join.py`.
2.  **Implementation:** Implement the class `ImageBatchSmartJoin` with the logic defined above.
3.  **Registration:** Update `video_essentials/__init__.py` to export the new node.
4.  **Testing:** Verify with a simple workflow (Batch A -> Smart Join -> Preview).

## 5. Roadmap

- [ ] **Phase 1: Setup**
    - [ ] Create feature branch `feature/ImageBatchSmartJoin`.
    - [ ] Create node file structure.
- [ ] **Phase 2: Implementation**
    - [ ] Implement dynamic input parsing.
    - [ ] Implement selective trim logic.
    - [ ] Implement crossfade logic (port from `ImageBatchMulti`).
    - [ ] Handle edge cases (empty batches, trim > length, different resolutions).
- [ ] **Phase 3: Integration**
    - [ ] Register node in `__init__.py`.
    - [ ] Verify in ComfyUI.
- [ ] **Phase 4: Cleanup**
    - [ ] Merge to main.
    - [ ] Update documentation.
