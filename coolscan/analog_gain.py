# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware Analog Gain (+0.00..+2.00 EV) exposure scaling and overview-based +EV suggestion helpers."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

from .processing import _is_positive_film

MAX_ANALOG_GAIN_EV: float = 2.0
ANALOG_GAIN_STEP_EV: float = 0.25
DEFAULT_MAX_LINEAR_EXPOSURE: int = 600_000
LS9000_MAX_LINEAR_EXPOSURE: int = 4_000_000
TARGET_HIGHLIGHT_CEILING: float = 0.85


@dataclass(frozen=True)
class AnalogGainSuggestion:
    """Overview-derived hardware Analog Gain (+EV) recommendation for selected cut and batch strip."""

    frame_suggested_ev: float
    strip_safe_ev: float
    peak_norm: float
    reason_ko: str


def snap_analog_gain_ev(ev: float) -> float:
    """Clamp analog gain to ``[0.0, 2.0]`` EV and snap to ``0.25 EV`` steps (non-finite -> ``0.0``)."""
    try:
        val = float(ev)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    clamped = min(MAX_ANALOG_GAIN_EV, max(0.0, val))
    snapped = round(clamped / ANALOG_GAIN_STEP_EV) * ANALOG_GAIN_STEP_EV
    return float(min(MAX_ANALOG_GAIN_EV, max(0.0, snapped)))


def max_linear_exposure_for_model(model_key: str) -> int:
    """Return verified linear hardware exposure ceiling for the given Coolscan model key."""
    if str(model_key or "").strip().upper() == "LS-9000":
        return LS9000_MAX_LINEAR_EXPOSURE
    return DEFAULT_MAX_LINEAR_EXPOSURE


def apply_analog_gain_to_exposures(
    exposures: dict[int, int],
    model_key: str,
    analog_gain_ev: float,
) -> dict[int, int]:
    """Scale R/G/B hardware exposures by ``2^analog_gain_ev`` while preserving R:G:B ratio under model ceiling."""
    if not isinstance(exposures, dict):
        return {}
    try:
        val = float(analog_gain_ev)
    except (TypeError, ValueError):
        return dict(exposures)
    gain_ev = min(MAX_ANALOG_GAIN_EV, max(0.0, val)) if math.isfinite(val) else 0.0
    if gain_ev <= 0.01:
        return dict(exposures)

    mult = 2.0 ** gain_ev
    ceiling = float(max_linear_exposure_for_model(model_key))
    scaled_rgb: list[float] = []
    peak = 0.0
    for wid in (1, 2, 3):
        base = float(exposures.get(wid, 0) or 0)
        s = base * mult
        scaled_rgb.append(s)
        if s > peak:
            peak = s

    cap_ratio = (ceiling / peak) if (peak > ceiling and peak > 1.0) else 1.0
    out = dict(exposures)
    for idx, wid in enumerate((1, 2, 3)):
        if wid in exposures:
            scaled_val = int(round(scaled_rgb[idx] * cap_ratio))
            out[wid] = max(1, min(int(ceiling), scaled_val))
    return out


def compute_cut_analog_gain_ev(
    raw_ov_landscape: np.ndarray,
    strip_len_mm: float,
    strip_h_mm: float,
    y_mm: float,
    length_mm: float,
    x_mm: float,
    height_mm: float,
    film_type: str = "slide_positive",
) -> Optional[tuple[float, float]]:
    """Compute ``(peak_norm, suggested_ev)`` for one cut inside a landscape overview raw RGB buffer.

    Overview landscape orientation maps ``y_mm..y_mm+length_mm`` along columns (width) and
    ``x_mm..x_mm+height_mm`` along rows (height). Applies a 5% inset on all four edges to exclude
    mount seams and sprocket light leaks.
    """
    if (
        raw_ov_landscape is None
        or raw_ov_landscape.ndim < 3
        or raw_ov_landscape.shape[0] < 2
        or raw_ov_landscape.shape[1] < 2
        or strip_len_mm <= 0.0
        or strip_h_mm <= 0.0
        or length_mm <= 0.0
        or height_mm <= 0.0
    ):
        return None

    ov_h, ov_w = int(raw_ov_landscape.shape[0]), int(raw_ov_landscape.shape[1])
    inset_len = float(length_mm) * 0.05
    inset_h = float(height_mm) * 0.05

    c0_mm = max(0.0, min(float(strip_len_mm), float(y_mm) + inset_len))
    c1_mm = max(c0_mm, min(float(strip_len_mm), float(y_mm) + float(length_mm) - inset_len))
    r0_mm = max(0.0, min(float(strip_h_mm), float(x_mm) + inset_h))
    r1_mm = max(r0_mm, min(float(strip_h_mm), float(x_mm) + float(height_mm) - inset_h))

    px0 = max(0, min(ov_w - 1, int(math.floor((c0_mm / float(strip_len_mm)) * ov_w))))
    px1 = max(px0 + 1, min(ov_w, int(math.ceil((c1_mm / float(strip_len_mm)) * ov_w))))
    py0 = max(0, min(ov_h - 1, int(math.floor((r0_mm / float(strip_h_mm)) * ov_h))))
    py1 = max(py0 + 1, min(ov_h, int(math.ceil((r1_mm / float(strip_h_mm)) * ov_h))))

    patch = raw_ov_landscape[py0:py1, px0:px1, :3]
    if patch.size == 0:
        return None

    max_dn = 65535.0 if patch.dtype == np.uint16 else (255.0 if patch.dtype == np.uint8 else 1.0)
    max_c = np.max(patch, axis=-1).astype(np.float32) / np.float32(max_dn)
    flat = max_c.ravel()
    if flat.size == 0:
        return None

    q = 99.8 if _is_positive_film(film_type) else 99.6
    p_hi = float(np.percentile(flat, q))
    raw_ev = math.log2(TARGET_HIGHLIGHT_CEILING / max(p_hi, 1e-4))
    if not math.isfinite(raw_ev) or raw_ev < ANALOG_GAIN_STEP_EV:
        suggested_ev = 0.0
    else:
        suggested_ev = min(
            MAX_ANALOG_GAIN_EV,
            max(0.0, math.floor(raw_ev / ANALOG_GAIN_STEP_EV) * ANALOG_GAIN_STEP_EV),
        )
    return p_hi, float(suggested_ev)


def suggest_analog_gain_ev(
    raw_ov_landscape: Optional[np.ndarray],
    strip_len_mm: float,
    strip_h_mm: float,
    frames: Sequence[Any],
    selected_frame_index: Optional[int] = None,
    film_type: str = "slide_positive",
) -> Optional[AnalogGainSuggestion]:
    """Recommend hardware Analog Gain ``+EV`` for the selected frame and conservative batch minimum."""
    if raw_ov_landscape is None or not frames or strip_len_mm <= 0.0 or strip_h_mm <= 0.0:
        return None

    target = None
    if selected_frame_index is not None:
        for f in frames:
            if int(getattr(f, "index", -1)) == int(selected_frame_index):
                target = f
                break
    if target is None:
        target = frames[0]

    target_res = compute_cut_analog_gain_ev(
        raw_ov_landscape,
        strip_len_mm=strip_len_mm,
        strip_h_mm=strip_h_mm,
        y_mm=float(getattr(target, "y_mm", 0.0)),
        length_mm=float(getattr(target, "length_mm", 0.0)),
        x_mm=float(getattr(target, "x_mm", 0.0)),
        height_mm=float(getattr(target, "height_mm", 0.0)),
        film_type=film_type,
    )
    if target_res is None:
        return None
    peak_norm, frame_ev = target_res

    enabled_frames = [f for f in frames if bool(getattr(f, "enabled", True))]
    pool = enabled_frames if enabled_frames else list(frames)
    min_ev: Optional[float] = None
    for f in pool:
        r = compute_cut_analog_gain_ev(
            raw_ov_landscape,
            strip_len_mm=strip_len_mm,
            strip_h_mm=strip_h_mm,
            y_mm=float(getattr(f, "y_mm", 0.0)),
            length_mm=float(getattr(f, "length_mm", 0.0)),
            x_mm=float(getattr(f, "x_mm", 0.0)),
            height_mm=float(getattr(f, "height_mm", 0.0)),
            film_type=film_type,
        )
        if r is not None:
            min_ev = r[1] if min_ev is None else min(min_ev, r[1])
    strip_safe_ev = frame_ev if min_ev is None else float(min_ev)

    if _is_positive_film(film_type):
        reason_ko = (
            f"언더 슬라이드 · 권장 +{frame_ev:.2f} EV"
            if frame_ev >= ANALOG_GAIN_STEP_EV
            else "정상 노출 · 0.00 EV 유지"
        )
    else:
        reason_ko = (
            f"짙은 네거티브 여유 · 최대 +{frame_ev:.2f} EV"
            if frame_ev >= ANALOG_GAIN_STEP_EV
            else "정상 노출 · 0.00 EV 유지"
        )

    return AnalogGainSuggestion(
        frame_suggested_ev=float(frame_ev),
        strip_safe_ev=float(strip_safe_ev),
        peak_norm=float(peak_norm),
        reason_ko=reason_ko,
    )
