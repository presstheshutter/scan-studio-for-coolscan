# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and headless-GUI tests for SA-30 Phase 3 UX: contact sheet, pause/resume, failed rescan, XPan."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtWidgets import QApplication

from coolscan.gui.main_window import CoolscanMainWindow, ScanWorker
from coolscan.gui.roll_contact_sheet import RollContactSheetWidget
from coolscan.gui.strip_canvas import FrameBox
from coolscan.scanner import ScanResult
from coolscan.simulator import SimulatedCoolscanScanner


def _make_dummy_scan_result(y_mm: float = 0.0, h_mm: float = 36.0) -> ScanResult:
    rgb = np.full((24, 36, 3), 24000, dtype=np.uint16)
    return ScanResult(
        rgb=rgb,
        ir=None,
        dpi=100,
        bit_depth=14,
        width_px=36,
        height_px=24,
        x_mm=0.0,
        y_mm=y_mm,
        w_mm=24.0,
        h_mm=h_mm,
    )


class TestSA30UxPhase3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_contact_sheet_widget_36_tiles_signals_and_status_updates(self) -> None:
        sheet = RollContactSheetWidget()
        overview = np.full((60, 1400, 3), 120, dtype=np.uint8)
        boxes = [
            FrameBox(index=i + 1, y_mm=2.0 + i * 38.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True)
            for i in range(36)
        ]
        # Make frame 3 a 65mm panorama to verify tile badge rendering
        boxes[2] = FrameBox(index=3, y_mm=78.0, length_mm=65.0, x_mm=0.0, height_mm=24.0, enabled=True)

        sheet.set_overview_image(overview, strip_length_mm=1400.0, strip_height_mm=25.06)
        sheet.set_frames(boxes, selected_idx=0, scanned_indices={1}, failed_reasons={2: "seek delay"})
        self.assertEqual(sheet.tile_count(), 36)
        self.assertIn("전체 36컷", sheet._lbl_summary.text())
        self.assertIn("완료 1컷", sheet._lbl_summary.text())
        self.assertIn("실패 1컷", sheet._lbl_summary.text())
        self.assertTrue(sheet._btn_select_failed.isEnabled())

        toggled: list[tuple[int, bool]] = []
        selected: list[int] = []
        select_all_calls: list[bool] = []
        failed_only_calls: list[int] = []
        sheet.frameToggled.connect(lambda idx, en: toggled.append((idx, en)))
        sheet.frameSelected.connect(lambda idx: selected.append(idx))
        sheet.selectAllRequested.connect(lambda val: select_all_calls.append(val))
        sheet.selectFailedOnlyRequested.connect(lambda: failed_only_calls.append(1))

        sheet._tiles[4]._chk.setChecked(False)
        self.assertEqual(toggled, [(4, False)])

        sheet.set_active_frame(4)
        self.assertEqual(sheet._tile_by_frame_index[4].status(), "scanning")
        sheet.mark_frame_status(4, "done")
        self.assertEqual(sheet._tile_by_frame_index[4].status(), "done")
        sheet.mark_frame_status(2, "done")
        self.assertEqual(sheet._tile_by_frame_index[2].status(), "done")
        self.assertFalse(sheet._btn_select_failed.isEnabled())

        sheet._btn_select_all.click()
        sheet._btn_deselect_all.click()
        self.assertEqual(select_all_calls, [True, False])
        sheet.deleteLater()

    def test_scan_worker_pause_resume_and_cancel_while_paused(self) -> None:
        first_done = threading.Event()
        second_started = threading.Event()

        class _SyncScanner:
            is_sa30_adapter = True

            def display_adapter_name(self) -> str:
                return "SA-30"

            def abort(self) -> None:
                return

            def wait_ready(self, **kwargs) -> None:
                return

            def cancel_pending_io(self) -> None:
                return

            def scan_window(self, y_mm: float, **kwargs) -> ScanResult:
                if abs(y_mm - 2.0) < 1.0:
                    first_done.set()
                else:
                    second_started.set()
                return _make_dummy_scan_result(y_mm=y_mm)

        boxes = [
            FrameBox(index=1, y_mm=2.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
            FrameBox(index=2, y_mm=40.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
        ]
        worker = ScanWorker(
            _SyncScanner(),
            "scan_frames",
            frames=boxes,
            scan_cfg={"dpi": 100, "bit_depth": 14, "include_ir": False},
        )
        starting_events: list[tuple[int, int, int]] = []
        finished_events: list[tuple[bool, str]] = []
        from PyQt5.QtCore import Qt

        worker.frameStarting.connect(
            lambda fi, pos, tot: starting_events.append((fi, pos, tot)),
            Qt.DirectConnection,
        )
        worker.finishedTask.connect(
            lambda _a, ok, msg, _e: finished_events.append((ok, msg)),
            Qt.DirectConnection,
        )

        worker.pause()
        t = threading.Thread(target=worker.run, daemon=True)
        t.start()
        # Wait briefly: while paused, F1 must NOT have started yet
        self.assertFalse(first_done.wait(0.25))
        worker.resume()
        t.join(timeout=5.0)
        self.assertFalse(t.is_alive())
        self.assertTrue(first_done.is_set())
        self.assertTrue(second_started.is_set())
        self.assertEqual(starting_events, [(1, 1, 2), (2, 2, 2)])
        self.assertTrue(finished_events[-1][0])

        # Cancel while paused must wake immediately and emit failure/interrupt
        worker2 = ScanWorker(
            _SyncScanner(),
            "scan_frames",
            frames=boxes,
            scan_cfg={"dpi": 100, "bit_depth": 14, "include_ir": False},
        )
        fin2: list[tuple[bool, str]] = []
        worker2.finishedTask.connect(
            lambda _a, ok, msg, _e: fin2.append((ok, msg)),
            Qt.DirectConnection,
        )
        worker2.pause()
        t2 = threading.Thread(target=worker2.run, daemon=True)
        t2.start()
        threading.Event().wait(0.15)
        worker2.cancel()
        t2.join(timeout=3.0)
        self.assertFalse(t2.is_alive())
        self.assertFalse(fin2[-1][0])

    def test_headless_gui_contact_sheet_retry_failed_width_and_xpan(self) -> None:
        import tempfile
        from PyQt5.QtCore import QCoreApplication, QSettings

        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "sa30_ux_contact.ini")
            settings = QSettings(ini_path, QSettings.IniFormat)
            settings.setValue("app/auto_preview", False)
            win = CoolscanMainWindow(
                initial_simulation=False,
                auto_connect=False,
                enable_film_watch=False,
                settings=settings,
            )
            try:
                # 1. Width invariant in default SA-21 mode
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                # 2. Switch to simulation SA-30 and verify width invariant & auto contact sheet
                win._chk_sim.setChecked(True)
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                win._combo_sim_adapter.setCurrentIndex(win._combo_sim_adapter.findData("SA-30"))
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                sim30 = SimulatedCoolscanScanner(adapter_model="SA-30", roll_frames=36)
                ov = sim30.scan_strip_overview(dpi=97, length_mm=sim30.strip_length_mm, height_mm=sim30.max_x_mm)
                win._on_strip_ready(ov)
                self.assertEqual(win._strip_view_stack.currentIndex(), 1)
                self.assertEqual(win._contact_sheet.tile_count(), 36)
                self.assertGreaterEqual(win._strip_canvas.frames[0].length_mm, 37.5)
                self.assertLessEqual(win._strip_canvas.frames[0].length_mm, 37.84)
                self.assertEqual(win._btn_toggle_contact_sheet.text(), "스트립 뷰")
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                # Toggle checkbox in contact sheet -> syncs to FrameBox.enabled
                win._on_contact_sheet_frame_toggled(0, False)
                self.assertFalse(win._strip_canvas.frames[0].enabled)

                # Toggle back to strip view
                win._set_contact_sheet_view(False)
                self.assertEqual(win._strip_view_stack.currentIndex(), 0)
                self.assertEqual(win._btn_toggle_contact_sheet.text(), "컨택트 시트")

                # 3. Failed-cut tracking & selective retry
                win._on_frame_failed(2, "seek timeout")
                self.assertFalse(win._btn_retry_failed.isHidden())
                self.assertIn("1컷", win._btn_retry_failed.text())
                with patch.object(win, "_start_worker") as spy_start:
                    win._on_retry_failed_clicked()
                    self.assertEqual(spy_start.call_count, 1)
                    retry_frames = spy_start.call_args.kwargs.get("frames", [])
                    self.assertEqual([f.index for f in retry_frames], [2])

                win._on_frame_scanned(2, _make_dummy_scan_result(y_mm=40.0), 36.0)
                self.assertTrue(win._btn_retry_failed.isHidden())

                # 4. SA-30 XPan preset scales beyond 3 cuts across full roll
                win._apply_xpan_preset()
                self.assertGreater(len(win._strip_canvas.frames), 3)

                # 5. Switch back to SA-21 -> XPan remains exact 3 cuts
                win._combo_sim_adapter.setCurrentIndex(win._combo_sim_adapter.findData("SA-21"))
                win._apply_xpan_preset()
                self.assertEqual(len(win._strip_canvas.frames), 3)
            finally:
                win._poll_timer.stop()
                win._preview_debounce_timer.stop()
                for attr in ("_worker", "_poll_worker"):
                    th = getattr(win, attr, None)
                    if th is not None and th.isRunning():
                        th.wait(5000)
                win.close()
                win.deleteLater()
                QCoreApplication.processEvents()

    def test_glassless_once_per_holder_af_warning_and_width_invariant(self) -> None:
        import tempfile
        from PyQt5.QtCore import QSettings

        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "af_warn.ini")
            settings = QSettings(ini_path, QSettings.IniFormat)
            settings.setValue("app/auto_preview", False)
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=settings,
            )
            try:
                # Default every_cut: warning hidden
                self.assertEqual(win._af_mode(), "every_cut")
                self.assertTrue(win._lbl_af_warning.isHidden())

                # Switch to once_per_holder on SA-21: warning visible & width <= 1340
                win._combo_af_mode.setCurrentIndex(win._combo_af_mode.findData("once_per_holder"))
                self.assertFalse(win._lbl_af_warning.isHidden())
                self.assertIn("SA-21", win._lbl_af_warning.text())
                self.assertIn("컷마다", win._lbl_af_warning.text())
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                # SA-30: warning visible & width <= 1340
                win._combo_sim_adapter.setCurrentIndex(win._combo_sim_adapter.findData("SA-30"))
                self.assertFalse(win._lbl_af_warning.isHidden())
                self.assertIn("SA-30", win._lbl_af_warning.text())
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                # MA-21 single slide: warning hidden
                win._combo_sim_adapter.setCurrentIndex(win._combo_sim_adapter.findData("MA-21"))
                self.assertTrue(win._lbl_af_warning.isHidden())

                # LS-9000 glass holders hide warning; glassless holder shows warning
                win._combo_sim_adapter.setCurrentIndex(win._combo_sim_adapter.findData("SA-21"))
                win._connected_adapter = "FH-869G"
                win._sync_ls9000_ui()
                self.assertTrue(win._lbl_af_warning.isHidden())

                win._connected_adapter = "FH-869GR"
                win._sync_ls9000_ui()
                self.assertTrue(win._lbl_af_warning.isHidden())

                win._connected_adapter = "FH-869S"
                win._sync_ls9000_ui()
                self.assertFalse(win._lbl_af_warning.isHidden())

                # Batch start logs non-blocking [주의] warning on SA-30 with 2+ enabled frames
                win._connected_adapter = ""
                win._combo_sim_adapter.setCurrentIndex(win._combo_sim_adapter.findData("SA-30"))
                boxes = [
                    FrameBox(index=1, y_mm=2.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
                    FrameBox(index=2, y_mm=40.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
                ]
                win._strip_canvas.set_frames(boxes, select_idx=0)
                logged: list[str] = []
                with patch.object(win, "_start_worker"), patch.object(win, "_log", side_effect=logged.append):
                    win._on_scan_batch_clicked()
                self.assertTrue(
                    any("[주의]" in msg and "홀더당 1회" in msg for msg in logged),
                    f"Expected [주의] AF warning in logs, got: {logged}",
                )
            finally:
                win.close()

    def test_contact_sheet_responsive_columns_on_resize(self) -> None:
        sheet = RollContactSheetWidget()
        try:
            overview = np.full((60, 700, 3), 120, dtype=np.uint8)
            boxes = [
                FrameBox(index=i + 1, y_mm=2.0 + i * 38.0, length_mm=37.84, x_mm=0.0, height_mm=24.0, enabled=True)
                for i in range(18)
            ]
            sheet.set_overview_image(overview, strip_length_mm=700.0, strip_height_mm=25.06)
            sheet.set_frames(boxes, selected_idx=0, scanned_indices={1}, failed_reasons={2: "busy"})
            sheet._tiles[3]._chk.setChecked(False)
            sheet.show()

            for width, expected_check in (
                (640, lambda c: c == 4),
                (920, lambda c: c == 6),
                (1400, lambda c: c >= 9),
            ):
                sheet.resize(width, 400)
                QApplication.processEvents()
                cols = sheet.column_count()
                self.assertTrue(expected_check(cols), f"width={width} -> cols={cols}")

            # Reflow must preserve tile count, statuses, and checkboxes without recreating widgets
            self.assertEqual(sheet.tile_count(), 18)
            self.assertEqual(sheet._tile_by_frame_index[1].status(), "done")
            self.assertEqual(sheet._tile_by_frame_index[2].status(), "failed")
            self.assertFalse(sheet._tiles[3].is_checked())
        finally:
            sheet.close()
            sheet.deleteLater()


if __name__ == "__main__":
    unittest.main()
