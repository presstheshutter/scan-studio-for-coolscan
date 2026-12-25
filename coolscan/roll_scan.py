# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone SA-30 full-roll frame indexing and smart batch-retry helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Callable, Optional

import numpy as np

from .processing import RenderParams, develop_film_frame
from .transport import TransportError


def _is_positive_film(film_type: str) -> bool:
    return str(film_type or "").strip().lower() in ("positive", "slide_positive")


@dataclass
class RollFrameCandidate:
    """Detected physical frame rectangle along a 35mm roll overview (mm)."""

    index: int
    y_mm: float
    length_mm: float
    x_mm: float
    height_mm: float
    enabled: bool = True
    content_score: float = 1.0


@dataclass
class RollDetectionResult:
    """Summary output of automatic SA-30 full-roll frame indexing."""

    frames: list[RollFrameCandidate]
    start_mm: float
    pitch_mm: float
    film_end_mm: float
    detected_count: int
    score: float


@dataclass
class BatchFrameOutcome:
    """Result wrapper for a single frame attempt under smart retry recovery."""

    succeeded: bool
    result: Any = None
    attempts: int = 1
    retry_reasons: list[str] = field(default_factory=list)
    error: Optional[BaseException] = None
    fatal: bool = False


def detect_roll_frames(
    landscape_rgb: np.ndarray,
    strip_length_mm: float,
    strip_height_mm: float,
    *,
    film_type: str = "color_negative",
    base_pitch_mm: float = 38.0,
    frame_length_mm: float = 37.84,
    max_frames: int = 40,
    locked_calibration: Optional[dict[str, Any]] = None,
    positive_preview_u8: Optional[np.ndarray] = None,
) -> RollDetectionResult:
    """
    Detect 1..max_frames 35mm frame boxes across a horizontal roll overview.

    Uses a 2-stage coarse-to-fine (start, pitch) grid search backed by prefix sums
    so 36~40 frame rolls index in O(1) per frame with < 0.5 mm cumulative pitch drift.
    """
    if landscape_rgb is None or landscape_rgb.ndim < 2 or landscape_rgb.shape[1] < 20:
        fallback_len = round(min(float(frame_length_mm), max(12.0, float(strip_length_mm))), 2)
        return RollDetectionResult(
            frames=[
                RollFrameCandidate(
                    index=1,
                    y_mm=0.0,
                    length_mm=fallback_len,
                    x_mm=0.0,
                    height_mm=round(float(strip_height_mm), 2),
                    enabled=True,
                    content_score=0.0,
                )
            ],
            start_mm=0.0,
            pitch_mm=round(float(base_pitch_mm), 2),
            film_end_mm=round(float(strip_length_mm), 2),
            detected_count=1,
            score=0.0,
        )

    strip_len = max(12.0, float(strip_length_mm))
    strip_h = max(10.0, float(strip_height_mm))
    eff_max_frames = max(1, int(max_frames))

    raw_arr = (
        (landscape_rgb >> 8).astype(np.float32)
        if landscape_rgb.dtype == np.uint16
        else landscape_rgb.astype(np.float32)
    )
    if raw_arr.ndim == 3:
        raw_gray = (0.299 * raw_arr[..., 0] + 0.587 * raw_arr[..., 1] + 0.114 * raw_arr[..., 2]) / 255.0
    else:
        raw_gray = raw_arr / 255.0

    h, w = raw_gray.shape[:2]
    is_pos = _is_positive_film(film_type)
    if (
        positive_preview_u8 is not None
        and positive_preview_u8.ndim >= 2
        and positive_preview_u8.shape[0] == h
        and positive_preview_u8.shape[1] == w
    ):
        pos_arr = positive_preview_u8.astype(np.float32) / 255.0
        pos_gray = (
            0.299 * pos_arr[..., 0] + 0.587 * pos_arr[..., 1] + 0.114 * pos_arr[..., 2]
            if pos_arr.ndim == 3
            else pos_arr
        )
    elif is_pos:
        pos_gray = raw_gray
    else:
        base_params = RenderParams(
            film_type=film_type,
            ir_dust_removal=False,
            locked_calibration=locked_calibration,
        )
        pos_u8 = develop_film_frame(landscape_rgb, base_params, output_16bit=False)
        pos_f = pos_u8.astype(np.float32) / 255.0
        pos_gray = 0.299 * pos_f[..., 0] + 0.587 * pos_f[..., 1] + 0.114 * pos_f[..., 2]

    y0 = int(h * 0.12)
    y1 = max(y0 + 1, int(h * 0.88))
    band_raw = raw_gray[y0:y1, :]
    raw_mean = band_raw.mean(axis=0)
    raw_std = band_raw.std(axis=0)

    band_pos = pos_gray[y0:y1, :]
    pos_mean = band_pos.mean(axis=0)
    pos_p85 = np.percentile(band_pos, 85, axis=0).astype(np.float32)
    pos_std = band_pos.std(axis=0)

    px_per_mm = w / strip_len
    if is_pos:
        empty_col = (raw_mean > 0.97) & (raw_std < 0.02)
        non_empty_idx = np.where(~empty_col & ~((raw_mean < 0.03) & (raw_std < 0.02)))[0]
        last_non_empty = int(non_empty_idx[-1]) if len(non_empty_idx) > 0 else w - 1
        if last_non_empty + 1 < w:
            trailing_dark = (raw_mean < 0.03) & (raw_std < 0.02)
            empty_col[last_non_empty + 1 :] |= trailing_dark[last_non_empty + 1 :]
    else:
        open_lamp = (raw_mean > 0.97) & (raw_std < 0.02)
        flat_zero = (raw_mean < 0.015) & (raw_std < 0.01)
        non_empty_idx = np.where(~open_lamp & ~flat_zero)[0]
        last_non_empty = int(non_empty_idx[-1]) if len(non_empty_idx) > 0 else w - 1
        empty_col = open_lamp.copy()
        if last_non_empty + 1 < w:
            empty_col[last_non_empty + 1 :] = True

    raw_film_end_mm = (last_non_empty + 1) / max(1e-6, px_per_mm)
    film_end_mm = max(min(strip_len, 36.0), min(strip_len, float(raw_film_end_mm)))

    darkness = 1.0 - np.clip(0.5 * pos_mean + 0.5 * pos_p85, 0.0, 1.0)
    gap_score = np.where(empty_col, 0.0, darkness * darkness).astype(np.float32)
    content_col = np.where(empty_col, 0.0, np.clip(pos_p85 + 2.0 * pos_std, 0.0, 1.0)).astype(np.float32)

    # Prefix sums for O(1) interval means during 2-stage search
    prefix_gap = np.concatenate(([0.0], np.cumsum(gap_score, dtype=np.float64)))
    prefix_empty = np.concatenate(([0.0], np.cumsum(empty_col.astype(np.float64))))
    prefix_content = np.concatenate(([0.0], np.cumsum(content_col, dtype=np.float64)))

    def _range_mean(prefix: np.ndarray, a: int, b: int) -> float:
        i0 = max(0, min(w - 1, a))
        i1 = max(i0 + 1, min(w, b))
        return float((prefix[i1] - prefix[i0]) / float(i1 - i0))

    def _eval_grid(start_mm: float, pitch_mm: float) -> tuple[float, int]:
        eff_p = max(15.0, float(pitch_mm))
        n_fit = min(
            eff_max_frames,
            max(1, int(np.floor((film_end_mm - start_mm + 2.0) / eff_p))),
        )
        gap_half_mm = 0.85 if eff_p >= 28.0 else 0.5
        margin_mm = 2.5 if eff_p >= 28.0 else 1.5
        eff_flen = min(float(frame_length_mm), eff_p - 0.2)
        box_pad_mm = max(0.0, 0.5 * (eff_p - eff_flen))

        boundary_sum = 0.0
        boundary_w = 0.0
        interior_sum = 0.0
        interior_n = 0
        empty_penalty = 0.0

        for i in range(n_fit):
            fy0 = start_mm + i * eff_p
            fy1 = fy0 + eff_p
            if fy0 >= film_end_mm - 5.0:
                empty_penalty += 1.0
                break
            box_y0 = fy0 + box_pad_mm
            box_y1 = min(fy1 - box_pad_mm, film_end_mm)
            i0 = max(0, min(w - 1, int(round((box_y0 + margin_mm) * px_per_mm))))
            i1 = max(i0 + 1, min(w, int(round((box_y1 - margin_mm) * px_per_mm))))
            if i1 > i0:
                empty_frac = _range_mean(prefix_empty, i0, i1)
                if empty_frac > 0.15:
                    empty_penalty += empty_frac * 2.0
                interior_sum += 1.0 - _range_mean(prefix_gap, i0, i1)
                interior_n += 1
            if fy1 > film_end_mm + 2.5:
                empty_penalty += 0.35 * ((fy1 - film_end_mm) / eff_p)
            if i < n_fit - 1 or fy1 <= film_end_mm + 1.5:
                g0 = int(round((fy1 - gap_half_mm) * px_per_mm))
                g1 = int(round((fy1 + gap_half_mm) * px_per_mm))
                boundary_sum += _range_mean(prefix_gap, g0, g1)
                boundary_w += 1.0

        if start_mm >= 0.4:
            g0 = int(round((start_mm - gap_half_mm) * px_per_mm))
            g1 = int(round((start_mm + gap_half_mm) * px_per_mm))
            boundary_sum += _range_mean(prefix_gap, g0, g1) * 0.8
            boundary_w += 0.8

        if interior_n == 0 or boundary_w <= 0.0:
            return -1e9, 0
        score = (
            1.6 * (boundary_sum / boundary_w)
            + 0.6 * (interior_sum / float(interior_n))
            - empty_penalty
        )
        return score, n_fit

    bp = max(15.0, min(60.0, float(base_pitch_mm)))
    max_start_search = min(
        bp * 0.85,
        max(4.0, film_end_mm - min(float(frame_length_mm), bp)),
    )

    # Stage 1: coarse search (0.08 mm pitch step prevents aliasing across 36~40 frames;
    # 0.60 mm start step keeps runtime well under 1.0 s while staying inside the ~2 mm gap)
    coarse_score = -1e9
    coarse_start = 0.0
    coarse_pitch = bp
    p_lo = max(15.0, bp - 1.8)
    p_hi = min(60.0, bp + 1.8)
    for pitch in np.arange(p_lo, p_hi + 1e-6, 0.08):
        for start in np.arange(0.0, max_start_search + 1e-6, 0.60):
            sc, _ = _eval_grid(float(start), float(pitch))
            if sc > coarse_score:
                coarse_score = sc
                coarse_start = float(start)
                coarse_pitch = float(pitch)

    # Stage 2: fine search (eliminates cumulative drift across 36~40 frames)
    best_score = coarse_score
    best_start = coarse_start
    best_pitch = coarse_pitch
    fp_lo = max(15.0, coarse_pitch - 0.12)
    fp_hi = min(60.0, coarse_pitch + 0.12)
    fs_lo = max(0.0, coarse_start - 0.80)
    fs_hi = min(max_start_search, coarse_start + 0.80)
    for pitch in np.arange(fp_lo, fp_hi + 1e-6, 0.01):
        for start in np.arange(fs_lo, fs_hi + 1e-6, 0.08):
            sc, _ = _eval_grid(float(start), float(pitch))
            if sc > best_score:
                best_score = sc
                best_start = float(start)
                best_pitch = float(pitch)

    eff_flen = (
        round(max(12.0, best_pitch - 0.2), 2)
        if float(frame_length_mm) > best_pitch - 0.15
        else round(float(frame_length_mm), 2)
    )
    margin_mm = 2.5 if best_pitch >= 28.0 else 1.5

    # Guarded local per-frame gap snapping to absorb real camera mechanical jitter
    k_px = max(3, int(round(1.2 * px_per_mm)) | 1)
    kernel = np.ones(k_px, dtype=np.float32) / float(k_px)
    gap_smooth = np.convolve(gap_score, kernel, mode="same")
    snapped_gaps: dict[int, float] = {}
    for k_idx in range(eff_max_frames + 1):
        pred_g = best_start + k_idx * best_pitch
        if pred_g > film_end_mm + 2.0:
            break
        s0 = max(0, int(round((pred_g - 2.0) * px_per_mm)))
        s1 = min(w, int(round((pred_g + 2.0) * px_per_mm)))
        if s1 - s0 < 2:
            continue
        seg = gap_smooth[s0:s1]
        pk_val = float(seg.max())
        # Center of flat peak plateau avoids left-edge bias from argmax on clear gaps
        plateau = np.where(seg >= pk_val - 0.02)[0]
        pk_local = float(plateau.mean()) if len(plateau) > 0 else float(np.argmax(seg))
        pk_mm = (s0 + pk_local) / max(1e-6, px_per_mm)
        ref_slices: list[np.ndarray] = []
        l0 = max(0, int(round((pred_g - 12.0) * px_per_mm)))
        l1 = max(0, int(round((pred_g - 3.0) * px_per_mm)))
        if l1 - l0 >= 2:
            ref_slices.append(gap_smooth[l0:l1])
        r0 = min(w, int(round((pred_g + 3.0) * px_per_mm)))
        r1 = min(w, int(round((pred_g + 12.0) * px_per_mm)))
        if r1 - r0 >= 2:
            ref_slices.append(gap_smooth[r0:r1])
        med_val = float(np.median(np.concatenate(ref_slices))) if ref_slices else 0.0
        if pk_val >= 0.35 and (pk_val - med_val) >= 0.18:
            snapped_gaps[k_idx] = pk_mm

    candidates: list[tuple[RollFrameCandidate, float]] = []
    for i in range(eff_max_frames):
        pred_center = best_start + (i + 0.5) * best_pitch
        g_left = snapped_gaps.get(i)
        g_right = snapped_gaps.get(i + 1)
        if g_left is not None and g_right is not None:
            center = 0.5 * (g_left + g_right)
        elif g_left is not None:
            center = g_left + 0.5 * best_pitch
        elif g_right is not None:
            center = g_right - 0.5 * best_pitch
        else:
            center = pred_center
        center = max(pred_center - 2.0, min(pred_center + 2.0, center))
        y_start = round(max(0.0, center - 0.5 * eff_flen), 2)
        if y_start >= film_end_mm - 12.0:
            break
        if y_start + eff_flen > film_end_mm + 2.5:
            break
        flen = round(min(eff_flen, strip_len - y_start), 2)
        if flen < 12.0:
            break
        i0 = max(0, min(w - 1, int(round((y_start + margin_mm) * px_per_mm))))
        i1 = max(i0 + 1, min(w, int(round((y_start + flen - margin_mm) * px_per_mm))))
        empty_frac = _range_mean(prefix_empty, i0, i1)
        c_score = _range_mean(prefix_content, i0, i1)
        candidates.append(
            (
                RollFrameCandidate(
                    index=len(candidates) + 1,
                    y_mm=y_start,
                    length_mm=flen,
                    x_mm=0.0,
                    height_mm=round(strip_h, 2),
                    enabled=True,
                    content_score=round(c_score, 4),
                ),
                empty_frac,
            )
        )

    # Trim only trailing completely blank trailer frames (never drop dark frames mid-roll)
    while len(candidates) > 1:
        tail_cand, tail_empty = candidates[-1]
        if tail_empty > 0.35 or tail_cand.content_score < 0.03:
            candidates.pop()
        else:
            break

    frames = [c for c, _ in candidates]
    if not frames:
        fallback_len = round(min(eff_flen, strip_len), 2)
        frames = [
            RollFrameCandidate(
                index=1,
                y_mm=0.0,
                length_mm=fallback_len,
                x_mm=0.0,
                height_mm=round(strip_h, 2),
                enabled=True,
                content_score=0.0,
            )
        ]

    return RollDetectionResult(
        frames=frames,
        start_mm=round(best_start, 2),
        pitch_mm=round(best_pitch, 2),
        film_end_mm=round(film_end_mm, 2),
        detected_count=len(frames),
        score=round(float(best_score), 4),
    )


def is_no_media_error(exc: BaseException) -> bool:
    """Return True when exception indicates film/media is no longer present (0x02/0x3A)."""
    sense = getattr(exc, "sense", None)
    if sense is None:
        return False
    return int(getattr(sense, "sense_key", -1)) == 0x02 and int(getattr(sense, "asc", -1)) == 0x3A


def is_retryable_roll_scan_error(exc: BaseException) -> bool:
    """Classify transient SCSI busy/seek-delay or non-disconnect I/O errors eligible for retry."""
    if isinstance(exc, InterruptedError) or is_no_media_error(exc):
        return False
    sense = getattr(exc, "sense", None)
    if sense is not None:
        sk = int(getattr(sense, "sense_key", -1))
        asc = int(getattr(sense, "asc", -1))
        ascq = int(getattr(sense, "ascq", -1))
        if sk == 0x02 and asc in (0x02, 0x04):
            return True
        if sk == 0x06:
            return True
        if sk == 0x09 and asc == 0x80 and ascq == 0x01:
            return True
        if sk == 0x0B:
            return True
        if sk == 0x05 and asc == 0x2C:
            return True
        return False
    if isinstance(exc, TransportError) and not (
        getattr(exc, "disconnected", False) or getattr(exc, "is_disconnected", False)
    ):
        return True
    return False


def _best_effort_recover(
    scanner: Any,
    *,
    timeout_s: float,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    if scanner is None:
        return
    if hasattr(scanner, "abort"):
        try:
            scanner.abort()
        except InterruptedError:
            raise
        except Exception:
            pass
    if hasattr(scanner, "wait_ready"):
        try:
            scanner.wait_ready(
                timeout_s=timeout_s,
                poll_interval_s=0.1,
                cancel_event=cancel_event,
            )
        except InterruptedError:
            raise
        except Exception:
            pass


def run_batch_frame_with_retry(
    scan_fn: Callable[[], Any],
    *,
    scanner: Any = None,
    max_retries: int = 2,
    cancel_event: Optional[threading.Event] = None,
    retry_cb: Optional[Callable[[int, int, str], None]] = None,
    skip_on_failure: bool = True,
) -> BatchFrameOutcome:
    """
    Execute a single batch frame scan with smart recovery on transient errors.

    Retries transient busy/seek-delay errors up to max_retries after abort()+wait_ready().
    Stops immediately on InterruptedError or no-media (0x02/0x3A).
    """
    reasons: list[str] = []
    max_r = max(0, int(max_retries))
    attempt = 0

    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("사용자 요청으로 스캔이 중단되었습니다.")
        attempt += 1
        try:
            result = scan_fn()
            return BatchFrameOutcome(
                succeeded=True,
                result=result,
                attempts=attempt,
                retry_reasons=reasons,
            )
        except InterruptedError:
            raise
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("사용자 요청으로 스캔이 중단되었습니다.") from exc
            if is_no_media_error(exc):
                return BatchFrameOutcome(
                    succeeded=False,
                    attempts=attempt,
                    retry_reasons=reasons,
                    error=exc,
                    fatal=True,
                )
            if attempt <= max_r and is_retryable_roll_scan_error(exc):
                reasons.append(str(exc))
                if retry_cb is not None:
                    retry_cb(attempt, max_r, str(exc))
                _best_effort_recover(scanner, timeout_s=30.0, cancel_event=cancel_event)
                continue
            if skip_on_failure:
                _best_effort_recover(scanner, timeout_s=10.0, cancel_event=cancel_event)
                return BatchFrameOutcome(
                    succeeded=False,
                    attempts=attempt,
                    retry_reasons=reasons,
                    error=exc,
                    fatal=False,
                )
            raise


@dataclass
class RollYTrackResult:
    """Outcome of one closed-loop roll Y-offset tracking update."""

    updated: bool
    prev_offset_mm: float
    new_offset_mm: float
    implied_offset_mm: Optional[float]
    delta_mm: float
    confidence: float
    reason: str = ""


def compute_closed_loop_y_offset_step(
    current_offset_mm: float,
    implied_offset_mm: Optional[float],
    confidence: float,
    *,
    alpha: float = 0.85,
    min_confidence: float = 0.72,
    max_delta_mm: float = 5.0,
    max_step_mm: float = 2.5,
    min_offset_mm: float = -20.0,
    max_offset_mm: float = 25.0,
) -> RollYTrackResult:
    """Compute a guarded damped Y-offset update from a completed frame match."""
    cur = float(current_offset_mm)
    conf = float(confidence)
    if implied_offset_mm is None or conf < float(min_confidence):
        return RollYTrackResult(
            updated=False,
            prev_offset_mm=round(cur, 2),
            new_offset_mm=round(cur, 2),
            implied_offset_mm=round(float(implied_offset_mm), 2) if implied_offset_mm is not None else None,
            delta_mm=0.0,
            confidence=round(conf, 4),
            reason="low_confidence",
        )
    imp = float(implied_offset_mm)
    delta_mm = imp - cur
    if abs(delta_mm) > float(max_delta_mm):
        return RollYTrackResult(
            updated=False,
            prev_offset_mm=round(cur, 2),
            new_offset_mm=round(cur, 2),
            implied_offset_mm=round(imp, 2),
            delta_mm=round(delta_mm, 3),
            confidence=round(conf, 4),
            reason="outlier_delta",
        )
    step = max(-float(max_step_mm), min(float(max_step_mm), float(alpha) * delta_mm))
    new_offset = round(max(float(min_offset_mm), min(float(max_offset_mm), cur + step)), 2)
    return RollYTrackResult(
        updated=True,
        prev_offset_mm=round(cur, 2),
        new_offset_mm=new_offset,
        implied_offset_mm=round(imp, 2),
        delta_mm=round(delta_mm, 3),
        confidence=round(conf, 4),
        reason="ok",
    )
