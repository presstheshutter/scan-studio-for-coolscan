# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone darkroom contact-sheet grid widget for SA-30 (up to 40 frames) roll scanning."""
from __future__ import annotations

import sys
from typing import Optional

import numpy as np
from PyQt5.QtCore import QEvent, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..panorama import estimate_panorama_tile_count
from .strip_canvas import FrameBox

_UI_FONT = "Apple SD Gothic Neo" if sys.platform == "darwin" else "Malgun Gothic"
_STATUS_META = {
    "pending": ("대기", "#475569", "#e2e8f0", "#334155"),
    "scanning": ("스캔 중", "#0284c7", "#e0f2fe", "#f59e0b"),
    "done": ("완료", "#15803d", "#dcfce7", "#22c55e"),
    "failed": ("실패", "#b91c1c", "#fee2e2", "#ef4444"),
}


class _ContactTile(QFrame):
    """Single clickable thumbnail tile in the contact sheet grid."""

    clicked = pyqtSignal(int)
    doubleClicked = pyqtSignal(int)
    toggled = pyqtSignal(int, bool)

    _THUMB_W = 124
    _THUMB_H = 82

    def __init__(
        self,
        list_idx: int,
        box: FrameBox,
        pixmap: Optional[QPixmap],
        *,
        status: str = "pending",
        selected: bool = False,
        tooltip: str = "",
        tile_count: int = 1,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.list_idx = list_idx
        self.frame_index = box.index
        self._status = status if status in _STATUS_META else "pending"
        self._selected = bool(selected)
        self._tooltip = tooltip
        self.setObjectName("contactTile")
        self.setFixedWidth(self._THUMB_W + 12)
        self.setCursor(Qt.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(5, 5, 5, 5)
        lay.setSpacing(4)

        self._lbl_img = QLabel()
        self._lbl_img.setFixedSize(self._THUMB_W, self._THUMB_H)
        self._lbl_img.setAlignment(Qt.AlignCenter)
        self._lbl_img.setStyleSheet(
            "background-color: #0b1120; border: 1px solid #1e293b; border-radius: 3px; color: #64748b;"
        )
        if pixmap is not None and not pixmap.isNull():
            self._lbl_img.setPixmap(pixmap)
        else:
            self._lbl_img.setText(f"F{box.index:02d}")
        lay.addWidget(self._lbl_img)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(4)

        self._chk = QCheckBox(f"F{box.index:02d}")
        self._chk.setChecked(bool(box.enabled))
        self._chk.setStyleSheet(f"font-family: '{_UI_FONT}'; font-size: 11px; font-weight: 600;")
        self._chk.toggled.connect(lambda val: self.toggled.emit(self.list_idx, bool(val)))
        bottom.addWidget(self._chk)

        bottom.addStretch(1)

        if tile_count > 1:
            lbl_pano = QLabel(f"{tile_count}타일")
            lbl_pano.setStyleSheet(
                "background-color: #312e81; color: #e0e7ff; border-radius: 3px; "
                "padding: 1px 3px; font-size: 9px; font-weight: 600;"
            )
            bottom.addWidget(lbl_pano)

        self._lbl_status = QLabel()
        self._lbl_status.setAlignment(Qt.AlignCenter)
        bottom.addWidget(self._lbl_status)

        lay.addLayout(bottom)
        self._apply_visual_state()

    def set_status(self, status: str, tooltip: str = "") -> None:
        self._status = status if status in _STATUS_META else "pending"
        self._tooltip = tooltip
        self._apply_visual_state()

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self._apply_visual_state()

    def status(self) -> str:
        return self._status

    def is_checked(self) -> bool:
        return bool(self._chk.isChecked())

    def set_checked_quiet(self, checked: bool) -> None:
        self._chk.blockSignals(True)
        self._chk.setChecked(bool(checked))
        self._chk.blockSignals(False)

    def _apply_visual_state(self) -> None:
        text, bg, fg, default_border = _STATUS_META.get(self._status, _STATUS_META["pending"])
        self._lbl_status.setText(text)
        self._lbl_status.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 3px; "
            "padding: 1px 4px; font-size: 10px; font-weight: 600;"
        )
        border = "#38bdf8" if self._selected else default_border
        border_w = 2 if (self._selected or self._status in ("scanning", "failed")) else 1
        card_bg = "#17253b" if self._selected else "#0f172a"
        self.setStyleSheet(
            f"QFrame#contactTile {{ background-color: {card_bg}; "
            f"border: {border_w}px solid {border}; border-radius: 6px; }}"
        )
        if self._tooltip:
            self.setToolTip(self._tooltip)
        else:
            self.setToolTip(f"F{self.frame_index:02d} · {text}")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.list_idx)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.doubleClicked.emit(self.list_idx)
        super().mouseDoubleClickEvent(event)


class RollContactSheetWidget(QWidget):
    """6-column scrollable contact-sheet view for reviewing and selecting 36~40 frame rolls."""

    frameSelected = pyqtSignal(int)
    frameDoubleClicked = pyqtSignal(int)
    frameToggled = pyqtSignal(int, bool)
    selectAllRequested = pyqtSignal(bool)
    selectFailedOnlyRequested = pyqtSignal()

    _COLS = 6

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._overview_u8: Optional[np.ndarray] = None
        self._strip_length_mm: float = 232.0
        self._strip_height_mm: float = 25.06
        self._frames: list[FrameBox] = []
        self._selected_idx: int = -1
        self._scanned_indices: set[int] = set()
        self._failed_reasons: dict[int, str] = {}
        self._active_frame_index: Optional[int] = None
        self._single_pass_max_mm: float = 37.84
        self._current_cols: int = self._COLS
        self._tiles: list[_ContactTile] = []
        self._tile_by_frame_index: dict[int, _ContactTile] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        bar = QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        bar.setSpacing(6)
        self._lbl_summary = QLabel("전체 0컷 · 선택 0컷 · 완료 0컷 · 실패 0컷")
        self._lbl_summary.setStyleSheet(
            f"font-family: '{_UI_FONT}'; color: #cbd5e1; font-weight: 600; font-size: 11px;"
        )
        bar.addWidget(self._lbl_summary)
        bar.addStretch(1)

        self._btn_select_all = QPushButton("전체 선택")
        self._btn_select_all.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        self._btn_select_all.clicked.connect(lambda: self.selectAllRequested.emit(True))
        bar.addWidget(self._btn_select_all)

        self._btn_deselect_all = QPushButton("선택 해제")
        self._btn_deselect_all.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        self._btn_deselect_all.clicked.connect(lambda: self.selectAllRequested.emit(False))
        bar.addWidget(self._btn_deselect_all)

        self._btn_select_failed = QPushButton("실패 컷만 선택")
        self._btn_select_failed.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        self._btn_select_failed.setEnabled(False)
        self._btn_select_failed.clicked.connect(self.selectFailedOnlyRequested.emit)
        bar.addWidget(self._btn_select_failed)
        root.addLayout(bar)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setMinimumWidth(0)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._scroll.setStyleSheet("background-color: #090f1d;")
        self._scroll.viewport().installEventFilter(self)

        self._grid_host = QWidget()
        self._grid_host.setMinimumWidth(0)
        self._grid_host.setStyleSheet("background-color: #090f1d;")
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(8, 8, 8, 8)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(8)
        self._grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._scroll.setWidget(self._grid_host)
        root.addWidget(self._scroll, stretch=1)

    def tile_count(self) -> int:
        return len(self._tiles)

    def column_count(self) -> int:
        return self._current_cols

    def _compute_columns(self) -> int:
        vp_w = int(self._scroll.viewport().width())
        if vp_w <= 0:
            vp_w = int(self.width())
        if vp_w <= 0:
            return self._COLS
        tile_w = _ContactTile._THUMB_W + 12
        spacing = int(self._grid.horizontalSpacing())
        margins = self._grid.contentsMargins()
        h_margin = margins.left() + margins.right()
        usable = max(1, vp_w - h_margin)
        return max(1, (usable + spacing) // (tile_w + spacing))

    def _reflow_tiles(self, force: bool = False) -> None:
        cols = self._compute_columns()
        if not force and cols == self._current_cols:
            return
        self._current_cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for i, tile in enumerate(self._tiles):
            r, c = divmod(i, cols)
            self._grid.addWidget(tile, r, c)

    def eventFilter(self, obj, event) -> bool:
        if obj is self._scroll.viewport() and event.type() in (QEvent.Resize, QEvent.Show):
            self._reflow_tiles()
        return super().eventFilter(obj, event)

    def set_overview_image(
        self,
        disp_u8: Optional[np.ndarray],
        strip_length_mm: float,
        strip_height_mm: float,
    ) -> None:
        self._overview_u8 = disp_u8 if (disp_u8 is not None and disp_u8.ndim == 3 and disp_u8.size > 0) else None
        self._strip_length_mm = max(12.0, float(strip_length_mm))
        self._strip_height_mm = max(10.0, float(strip_height_mm))
        if self._frames:
            self._rebuild_tiles()

    def set_frames(
        self,
        frames: list[FrameBox],
        *,
        selected_idx: int = -1,
        scanned_indices: Optional[set[int]] = None,
        failed_reasons: Optional[dict[int, str]] = None,
        active_frame_index: Optional[int] = None,
        single_pass_max_mm: float = 37.84,
    ) -> None:
        self._frames = list(frames)
        self._selected_idx = int(selected_idx)
        self._scanned_indices = set(scanned_indices) if scanned_indices is not None else set()
        self._failed_reasons = dict(failed_reasons) if failed_reasons is not None else {}
        self._active_frame_index = active_frame_index
        self._single_pass_max_mm = max(12.0, float(single_pass_max_mm))
        self._rebuild_tiles()

    def set_selected_index(self, idx: int) -> None:
        self._selected_idx = int(idx)
        for i, tile in enumerate(self._tiles):
            tile.set_selected(i == self._selected_idx)

    def set_active_frame(self, frame_index: Optional[int]) -> None:
        prev = self._active_frame_index
        self._active_frame_index = frame_index
        if prev is not None and prev in self._tile_by_frame_index and prev != frame_index:
            self._refresh_single_tile_status(prev)
        if frame_index is not None and frame_index in self._tile_by_frame_index:
            self._refresh_single_tile_status(frame_index)
        self._update_summary()

    def mark_frame_status(self, frame_index: int, status: str, tooltip: str = "") -> None:
        if status == "done":
            self._scanned_indices.add(frame_index)
            self._failed_reasons.pop(frame_index, None)
            if self._active_frame_index == frame_index:
                self._active_frame_index = None
        elif status == "failed":
            self._failed_reasons[frame_index] = tooltip or "스캔 실패"
            if self._active_frame_index == frame_index:
                self._active_frame_index = None
        elif status == "scanning":
            self._active_frame_index = frame_index
        else:
            self._scanned_indices.discard(frame_index)
            self._failed_reasons.pop(frame_index, None)
            if self._active_frame_index == frame_index:
                self._active_frame_index = None
        tile = self._tile_by_frame_index.get(frame_index)
        if tile is not None:
            tile.set_status(status, tooltip=tooltip)
        self._update_summary()

    def _status_for_frame(self, frame_index: int) -> tuple[str, str]:
        if self._active_frame_index == frame_index:
            return "scanning", f"F{frame_index:02d} · 현재 스캔 중"
        if frame_index in self._failed_reasons:
            reason = self._failed_reasons[frame_index]
            return "failed", f"F{frame_index:02d} · 실패: {reason}"
        if frame_index in self._scanned_indices:
            return "done", f"F{frame_index:02d} · 스캔 완료"
        return "pending", f"F{frame_index:02d} · 대기"

    def _refresh_single_tile_status(self, frame_index: int) -> None:
        tile = self._tile_by_frame_index.get(frame_index)
        if tile is None:
            return
        st, tip = self._status_for_frame(frame_index)
        tile.set_status(st, tooltip=tip)

    def _crop_thumbnail(self, box: FrameBox) -> Optional[QPixmap]:
        img = self._overview_u8
        if img is None or img.ndim != 3 or img.shape[0] < 2 or img.shape[1] < 2:
            return None
        h, w = img.shape[:2]
        px_per_mm_x = w / max(1.0, self._strip_length_mm)
        px_per_mm_y = h / max(1.0, self._strip_height_mm)
        c0 = max(0, min(w - 1, int(round(box.y_mm * px_per_mm_x))))
        c1 = max(c0 + 1, min(w, int(round((box.y_mm + box.length_mm) * px_per_mm_x))))
        r0 = max(0, min(h - 1, int(round(box.x_mm * px_per_mm_y))))
        r1 = max(r0 + 1, min(h, int(round((box.x_mm + box.height_mm) * px_per_mm_y))))
        crop = np.ascontiguousarray(img[r0:r1, c0:c1, :3])
        ch, cw = crop.shape[:2]
        qimg = QImage(crop.data, cw, ch, cw * 3, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(qimg).scaled(
            _ContactTile._THUMB_W,
            _ContactTile._THUMB_H,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )

    def _update_summary(self) -> None:
        total = len(self._frames)
        enabled = sum(1 for f in self._frames if f.enabled)
        done = sum(1 for f in self._frames if f.index in self._scanned_indices)
        failed = sum(1 for f in self._frames if f.index in self._failed_reasons)
        text = f"전체 {total}컷 · 선택 {enabled}컷 · 완료 {done}컷 · 실패 {failed}컷"
        if self._active_frame_index is not None:
            text += f" · 스캔 중 F{self._active_frame_index:02d}"
        self._lbl_summary.setText(text)
        self._btn_select_failed.setEnabled(failed > 0)

    def _rebuild_tiles(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._tiles.clear()
        self._tile_by_frame_index.clear()
        self._current_cols = self._compute_columns()

        for i, box in enumerate(self._frames):
            pm = self._crop_thumbnail(box)
            st, tip = self._status_for_frame(box.index)
            n_tiles = (
                estimate_panorama_tile_count(box.length_mm, self._single_pass_max_mm)
                if box.length_mm > self._single_pass_max_mm + 1e-6
                else 1
            )
            tile = _ContactTile(
                i,
                box,
                pm,
                status=st,
                selected=(i == self._selected_idx),
                tooltip=tip,
                tile_count=n_tiles,
                parent=self._grid_host,
            )
            tile.clicked.connect(self.frameSelected.emit)
            tile.doubleClicked.connect(self.frameDoubleClicked.emit)
            tile.toggled.connect(self.frameToggled.emit)
            r, c = divmod(i, self._current_cols)
            self._grid.addWidget(tile, r, c)
            self._tiles.append(tile)
            self._tile_by_frame_index[box.index] = tile

        self._update_summary()
