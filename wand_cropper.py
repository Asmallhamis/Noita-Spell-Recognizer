"""
Noita Wand Cropper.
优先使用基于“均匀网格”的切割策略：同一行法术格子间距近似固定。
该策略对暗色/浅色图标更稳，避免只切到半个图标。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image


@dataclass
class CropBox:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass
class CropDebugInfo:
    image_size: Tuple[int, int]
    row_bounds: List[Tuple[int, int]]
    column_bounds: List[Tuple[int, int]]
    crop_boxes: List[Tuple[int, int, int, int]]
    energy_threshold_x: float
    energy_threshold_y: float
    slot_size: int


LAST_DEBUG_INFO: CropDebugInfo | None = None


def _to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"), dtype=np.float32)


def _smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(values, kernel, mode="same")


def _weighted_center_1d(energy: np.ndarray, center: float, radius: int) -> int:
    if radius <= 0:
        return int(round(center))
    left = max(0, int(center - radius))
    right = min(len(energy), int(center + radius) + 1)
    if right <= left:
        return int(round(center))
    window = energy[left:right]
    total = float(window.sum())
    if total <= 1e-6:
        return int(round(center))
    indices = np.arange(left, right, dtype=np.float32)
    weighted = float((window * indices).sum() / total)
    return int(round(weighted))


def _find_segments(mask: np.ndarray, min_len: int) -> List[Tuple[int, int]]:
    segments: List[Tuple[int, int]] = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_len:
                segments.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        segments.append((start, len(mask)))
    return segments


def _merge_close_segments(segments: List[Tuple[int, int]], max_gap: int) -> List[Tuple[int, int]]:
    if not segments:
        return []
    merged = [segments[0]]
    for start, end in segments[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= max_gap:
            merged[-1] = (last_start, end)
        else:
            merged.append((start, end))
    return merged


def _compute_energy(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = arr.mean(axis=2)
    brightness_energy = np.clip(gray - 12.0, 0.0, None)
    grad_x = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    grad_y = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_energy = grad_x + grad_y
    combined = brightness_energy * 0.6 + edge_energy * 1.4
    x_energy = combined.mean(axis=0)
    y_energy = combined.mean(axis=1)
    return x_energy, y_energy


def _segment_axis(energy: np.ndarray, axis_len: int, min_fraction: float) -> tuple[List[Tuple[int, int]], float]:
    smooth_window = max(3, axis_len // 140)
    smoothed = _smooth_1d(energy, smooth_window)
    threshold = max(smoothed.mean() * 0.55, smoothed.max() * 0.14, np.percentile(smoothed, 55))
    mask = smoothed > threshold
    segments = _find_segments(mask, min_len=max(6, int(axis_len * min_fraction)))
    segments = _merge_close_segments(segments, max_gap=max(4, axis_len // 90))
    return segments, float(threshold)


def _fill_missing_columns(column_bounds: List[Tuple[int, int]], axis_len: int) -> List[Tuple[int, int]]:
    if len(column_bounds) < 2:
        return column_bounds

    widths = [end - start for start, end in column_bounds]
    gaps = [column_bounds[i + 1][0] - column_bounds[i][1] for i in range(len(column_bounds) - 1)]
    median_width = int(np.median(widths))
    median_gap = int(np.median(gaps)) if gaps else 0
    spacing = max(1, median_width + max(0, median_gap))

    filled: List[Tuple[int, int]] = [column_bounds[0]]
    for start, end in column_bounds[1:]:
        prev_start, prev_end = filled[-1]
        gap = start - prev_end
        if spacing > 0 and gap > spacing * 1.35:
            missing = int(round(gap / spacing)) - 1
            for m in range(missing):
                new_start = prev_end + median_gap + m * spacing
                new_end = new_start + median_width
                if new_end > axis_len:
                    break
                filled.append((new_start, new_end))
        filled.append((start, end))

    return filled


def _normalize_centers(centers: List[int], axis_len: int) -> List[int]:
    if len(centers) < 2:
        return centers
    centers = sorted(centers)
    gaps = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
    median_gap = int(np.median(gaps))
    if median_gap <= 0:
        return centers

    # 向两侧补齐缺失的列
    normalized = centers[:]
    while normalized[0] - median_gap > 0:
        normalized.insert(0, normalized[0] - median_gap)
    while normalized[-1] + median_gap < axis_len:
        normalized.append(normalized[-1] + median_gap)

    # 补齐中间缺失
    filled = [normalized[0]]
    for c in normalized[1:]:
        gap = c - filled[-1]
        if gap > median_gap * 1.35:
            missing = int(round(gap / median_gap)) - 1
            for m in range(missing):
                filled.append(filled[-1] + median_gap)
        filled.append(c)
    return filled


def _build_uniform_grid(
    row_bounds: List[Tuple[int, int]],
    column_bounds: List[Tuple[int, int]],
    width: int,
    height: int,
    layout_mode: str = "auto",
    expected_rows: int = 0,
    crop_scale: float = 1.1,
    x_energy: np.ndarray | None = None,
    y_energy: np.ndarray | None = None,
) -> tuple[List[CropBox], int]:
    if not row_bounds:
        row_bounds = [(0, height)]
    if not column_bounds:
        column_bounds = [(0, width)]

    if expected_rows > 0:
        slot_h = height / float(expected_rows)
        row_centers = [int((i + 0.5) * slot_h) for i in range(expected_rows)]
        median_h = int(slot_h)
    else:
        row_centers = [int((t + b) / 2) for t, b in row_bounds]
        row_heights = [b - t for t, b in row_bounds]
        median_h = int(np.median(row_heights)) if row_heights else 16

    detected_row_centers = [int((t + b) / 2) for t, b in row_bounds]
    detected_col_centers = [int((l + r) / 2) for l, r in column_bounds]

    if layout_mode == "10_per_row":
        # 如果能检测到列，优先用列的跨度，避免截图边缘留白干扰
        if column_bounds:
            grid_left = column_bounds[0][0]
            grid_right = column_bounds[-1][1]
            grid_w = grid_right - grid_left
        else:
            grid_left = 0
            grid_w = width

        slot_w = grid_w / 10.0
        ideal_col_centers = [grid_left + (i + 0.5) * slot_w for i in range(10)]

        # 混合对齐：先吸附到检测的中心，再用能量重心做局部微调，避免偏到图标一侧
        col_centers = []
        for ic in ideal_col_centers:
            base_center = ic
            if detected_col_centers:
                closest = min(detected_col_centers, key=lambda dc: abs(dc - ic))
                if abs(closest - ic) < slot_w * 0.35:  # 35% 容差内吸附
                    base_center = closest
            if x_energy is not None:
                refined = _weighted_center_1d(x_energy, base_center, radius=int(slot_w * 0.45))
                max_shift = slot_w * 0.25
                if abs(refined - base_center) > max_shift:
                    refined = int(round(base_center + np.sign(refined - base_center) * max_shift))
                col_centers.append(int(refined))
            else:
                col_centers.append(int(round(base_center)))
        
        if expected_rows <= 0:
            expected_rows = max(1, int(round(height / slot_w)))
            
        slot_h = height / float(expected_rows)
        ideal_row_centers = [(i + 0.5) * slot_h for i in range(expected_rows)]
        
        row_centers = []
        for ir in ideal_row_centers:
            base_center = ir
            if detected_row_centers:
                closest = min(detected_row_centers, key=lambda dr: abs(dr - ir))
                if abs(closest - ir) < slot_h * 0.35:
                    base_center = closest
            if y_energy is not None:
                refined = _weighted_center_1d(y_energy, base_center, radius=int(slot_h * 0.45))
                max_shift = slot_h * 0.25
                if abs(refined - base_center) > max_shift:
                    refined = int(round(base_center + np.sign(refined - base_center) * max_shift))
                row_centers.append(int(refined))
            else:
                row_centers.append(int(round(base_center)))

        median_h = int(slot_h)
        median_w = int(slot_w)
    else:
        row_centers = _normalize_centers(detected_row_centers, height)
        col_centers = _normalize_centers(detected_col_centers, width)
        col_widths = [r - l for l, r in column_bounds]
        median_w = int(np.median(col_widths)) if col_widths else 16
        row_heights = [b - t for t, b in row_bounds]
        median_h = int(np.median(row_heights)) if row_heights else 16

    slot_size = max(8, int(round((median_h + median_w) / 2)))
    use_rect_crop = layout_mode == "10_per_row"
    if use_rect_crop:
        expanded_w = int(round(median_w * crop_scale))
        expanded_h = int(round(median_h * crop_scale))
        expanded_size = max(expanded_w, expanded_h)
        half_w = max(4, expanded_w // 2)
        half_h = max(4, expanded_h // 2)
    else:
        expanded_size = int(round(slot_size * crop_scale))
        half = max(4, expanded_size // 2)

    crop_boxes: List[CropBox] = []
    for cy in row_centers:
        for cx in col_centers:
            if use_rect_crop:
                left = max(0, cx - half_w)
                right = min(width, cx + half_w)
                top = max(0, cy - half_h)
                bottom = min(height, cy + half_h)
            else:
                left = max(0, cx - half)
                right = min(width, cx + half)
                top = max(0, cy - half)
                bottom = min(height, cy + half)
            crop_boxes.append(CropBox(left, top, right, bottom))

    return crop_boxes, expanded_size


def extract_spell_icons_with_debug(image: Image.Image, layout_mode: str = "auto", expected_rows: int = 0, crop_scale: float = 1.1) -> tuple[list[Image.Image], CropDebugInfo]:
    global LAST_DEBUG_INFO

    rgb = _to_rgb_array(image)
    height, width = rgb.shape[:2]
    x_energy, y_energy = _compute_energy(rgb)

    row_bounds, y_threshold = _segment_axis(y_energy, height, min_fraction=0.05)
    column_bounds, x_threshold = _segment_axis(x_energy, width, min_fraction=0.02)
    column_bounds = _fill_missing_columns(column_bounds, width)

    crop_boxes, slot_size = _build_uniform_grid(
        row_bounds,
        column_bounds,
        width,
        height,
        layout_mode=layout_mode,
        expected_rows=expected_rows,
        crop_scale=crop_scale,
        x_energy=x_energy,
        y_energy=y_energy,
    )

    if not crop_boxes:
        debug = CropDebugInfo(
            image_size=(width, height),
            row_bounds=row_bounds,
            column_bounds=column_bounds,
            crop_boxes=[(0, 0, width, height)],
            energy_threshold_x=x_threshold,
            energy_threshold_y=y_threshold,
            slot_size=slot_size,
        )
        LAST_DEBUG_INFO = debug
        return [image], debug

    crop_boxes.sort(key=lambda b: (b.top, b.left))
    crops = [image.crop((b.left, b.top, b.right, b.bottom)) for b in crop_boxes]

    debug = CropDebugInfo(
        image_size=(width, height),
        row_bounds=row_bounds,
        column_bounds=column_bounds,
        crop_boxes=[(b.left, b.top, b.right, b.bottom) for b in crop_boxes],
        energy_threshold_x=x_threshold,
        energy_threshold_y=y_threshold,
        slot_size=slot_size,
    )
    LAST_DEBUG_INFO = debug
    return crops, debug


def extract_spell_icons(image: Image.Image, layout_mode: str = "auto", expected_rows: int = 0, crop_scale: float = 1.1) -> list[Image.Image]:
    crops, _ = extract_spell_icons_with_debug(image, layout_mode=layout_mode, expected_rows=expected_rows, crop_scale=crop_scale)
    return crops


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        img = Image.open(sys.argv[1])
        crops, debug = extract_spell_icons_with_debug(img)
        print(f"Found {len(crops)} spell slots.")
        print(f"Rows: {debug.row_bounds}")
        print(f"Cols: {debug.column_bounds}")
        print(f"Slot size: {debug.slot_size}")
        for i, c in enumerate(crops):
            out = f"crop_{i}.png"
            c.save(out)
            print(f"  Saved {out}")
    else:
        print("Usage: python wand_cropper.py <image_path>")
