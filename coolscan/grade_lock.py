# SPDX-License-Identifier: GPL-3.0-or-later
"""Strip-wide and cross-strip Color Grade & Orientation lock snapshots."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .processing import RenderParams


@dataclass(frozen=True)
class ColorGradeSnapshot:
    """Snapshot of per-cut color/tone grade (CMY-D keypad + 8 develop sliders + slide auto levels).

    Applies across frames or subsequent strips without overwriting per-cut rotation, flip,
    batch selection, IR dust settings, ICC profile, or Spectral/Lab Look scope.
    """

    cmy_c: int = 0
    cmy_m: int = 0
    cmy_y: int = 0
    cmy_d: int = 0
    exposure_ev: float = 0.0
    contrast: float = 1.0
    black_clip_pct: float = 0.1
    white_clip_pct: float = 0.1
    temperature: float = 0.0
    tint: float = 0.0
    saturation: float = 1.0
    sharpness: float = 0.0
    slide_auto_levels: bool = False

    @classmethod
    def from_params(cls, params: RenderParams) -> "ColorGradeSnapshot":
        return cls(
            cmy_c=int(params.cmy_c),
            cmy_m=int(params.cmy_m),
            cmy_y=int(params.cmy_y),
            cmy_d=int(params.cmy_d),
            exposure_ev=float(params.exposure_ev),
            contrast=float(params.contrast),
            black_clip_pct=float(params.black_clip_pct),
            white_clip_pct=float(params.white_clip_pct),
            temperature=float(params.temperature),
            tint=float(params.tint),
            saturation=float(params.saturation),
            sharpness=float(params.sharpness),
            slide_auto_levels=bool(getattr(params, "slide_auto_levels", False)),
        )

    def apply_to(self, params: RenderParams) -> RenderParams:
        return replace(
            params,
            cmy_c=int(self.cmy_c),
            cmy_m=int(self.cmy_m),
            cmy_y=int(self.cmy_y),
            cmy_d=int(self.cmy_d),
            exposure_ev=float(self.exposure_ev),
            contrast=float(self.contrast),
            black_clip_pct=float(self.black_clip_pct),
            white_clip_pct=float(self.white_clip_pct),
            temperature=float(self.temperature),
            tint=float(self.tint),
            saturation=float(self.saturation),
            sharpness=float(self.sharpness),
            slide_auto_levels=bool(self.slide_auto_levels),
        )

    def has_slider_adjustments(self) -> bool:
        return (
            abs(self.exposure_ev) > 1e-3
            or abs(self.contrast - 1.0) > 1e-3
            or abs(self.black_clip_pct - 0.1) > 1e-3
            or abs(self.white_clip_pct - 0.1) > 1e-3
            or abs(self.temperature) > 1e-2
            or abs(self.tint) > 1e-2
            or abs(self.saturation - 1.0) > 1e-3
            or abs(self.sharpness) > 1e-3
            or bool(self.slide_auto_levels)
        )

    def is_neutral(self) -> bool:
        return (
            self.cmy_c == 0
            and self.cmy_m == 0
            and self.cmy_y == 0
            and self.cmy_d == 0
            and not self.has_slider_adjustments()
        )

    def is_effectively_equal(self, other: "ColorGradeSnapshot") -> bool:
        return (
            self.cmy_c == other.cmy_c
            and self.cmy_m == other.cmy_m
            and self.cmy_y == other.cmy_y
            and self.cmy_d == other.cmy_d
            and abs(self.exposure_ev - other.exposure_ev) <= 1e-3
            and abs(self.contrast - other.contrast) <= 1e-3
            and abs(self.black_clip_pct - other.black_clip_pct) <= 1e-3
            and abs(self.white_clip_pct - other.white_clip_pct) <= 1e-3
            and abs(self.temperature - other.temperature) <= 1e-2
            and abs(self.tint - other.tint) <= 1e-2
            and abs(self.saturation - other.saturation) <= 1e-3
            and abs(self.sharpness - other.sharpness) <= 1e-3
            and bool(self.slide_auto_levels) == bool(other.slide_auto_levels)
        )

    def compact_summary(self) -> str:
        parts: list[str] = []
        cmy_parts = [
            f"{lbl}{val:+d}"
            for lbl, val in (("C", self.cmy_c), ("M", self.cmy_m), ("Y", self.cmy_y), ("D", self.cmy_d))
            if val != 0
        ]
        if cmy_parts:
            parts.append(" ".join(cmy_parts))
        if abs(self.exposure_ev) > 1e-3:
            parts.append(f"EV{self.exposure_ev:+.2f}")
        if abs(self.contrast - 1.0) > 1e-3:
            parts.append(f"대비{self.contrast:.2f}")
        if abs(self.temperature) > 1e-2:
            parts.append(f"온도{self.temperature:+.0f}")
        if abs(self.tint) > 1e-2:
            parts.append(f"틴트{self.tint:+.0f}")
        if abs(self.saturation - 1.0) > 1e-3:
            parts.append(f"채도{self.saturation:.2f}")
        if abs(self.sharpness) > 1e-3:
            parts.append(f"선명{self.sharpness:.2f}")
        if abs(self.black_clip_pct - 0.1) > 1e-3 or abs(self.white_clip_pct - 0.1) > 1e-3:
            parts.append(f"클립{self.black_clip_pct:.1f}/{self.white_clip_pct:.1f}")
        if self.slide_auto_levels:
            parts.append("자동레벨")
        if not parts:
            return "기본값"
        if len(parts) <= 3:
            return " · ".join(parts)
        return " · ".join(parts[:3]) + f" +{len(parts) - 3}"


@dataclass(frozen=True)
class OrientationSnapshot:
    """Snapshot of per-cut rotation (0/90/180/270 deg) and horizontal flip for strip/cross-strip lock."""

    rotation_deg: int = 0
    flip_horizontal: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "rotation_deg", self.normalize_deg(self.rotation_deg))
        object.__setattr__(self, "flip_horizontal", bool(self.flip_horizontal))

    @staticmethod
    def normalize_deg(deg: int) -> int:
        mod = ((int(deg) % 360) + 360) % 360
        if 45 <= mod < 135:
            return 90
        if 135 <= mod < 225:
            return 180
        if 225 <= mod < 315:
            return 270
        return 0

    @classmethod
    def from_params(cls, params: RenderParams) -> "OrientationSnapshot":
        return cls(
            rotation_deg=cls.normalize_deg(int(params.rotation_deg)),
            flip_horizontal=bool(params.flip_horizontal),
        )

    def apply_to(self, params: RenderParams) -> RenderParams:
        return replace(
            params,
            rotation_deg=int(self.rotation_deg),
            flip_horizontal=bool(self.flip_horizontal),
        )

    def is_neutral(self) -> bool:
        return self.rotation_deg == 0 and not self.flip_horizontal

    def compact_summary(self) -> str:
        return f"{self.rotation_deg}° · 좌우반전" if self.flip_horizontal else f"{self.rotation_deg}°"

    def short_badge(self) -> str:
        return f"{self.rotation_deg}° · 반전" if self.flip_horizontal else f"{self.rotation_deg}°"
