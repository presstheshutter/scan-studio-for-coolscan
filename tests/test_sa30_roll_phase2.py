# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit, mock-hardware, simulator, and headless-GUI tests for SA-30 Phase 2 full-roll pipeline."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from coolscan.gui.main_window import CoolscanMainWindow, ScanWorker, _orient_scan_landscape
from coolscan.gui.strip_canvas import FrameBox
from coolscan.roll_scan import (
    detect_roll_frames,
    is_no_media_error,
    is_retryable_roll_scan_error,
    run_batch_frame_with_retry,
)
from coolscan.scanner import CoolscanScanner, ScanResult
from coolscan.sense_codes import SenseInfo, decode_sense
from coolscan.simulator import SimulatedCoolscanScanner
from coolscan.transport import DeviceSummary, ScannerTransport, TransportError


def _make_sense(sk: int = 0x00, asc: int = 0x00, ascq: int = 0x00) -> SenseInfo:
    if sk == 0 and asc == 0 and ascq == 0:
        return decode_sense(bytes(18))
    buf = bytearray(18)
    buf[0] = 0x70
    buf[2] = sk & 0x0F
    buf[12] = asc & 0xFF
    buf[13] = ascq & 0xFF
    return decode_sense(bytes(buf))


def _make_vpd_text(page: int, text: str, total_len: int = 64) -> bytes:
    raw = text.encode("ascii") + b"\x00"
    buf = bytearray(b" " * total_len)
    buf[0] = 0x06
    buf[1] = page & 0xFF
    buf[3] = len(raw) + 1
    buf[4] = len(raw)
    buf[5 : 5 + len(raw)] = raw
    return bytes(buf)


def _make_vpd_c1(max_slots: int = 40, max_bits: int = 14) -> bytes:
    c1 = bytearray(96)
    c1[0] = 0x06
    c1[1] = 0xC1
    c1[3] = 92
    struct.pack_into(">H", c1, 20, 4000)
    struct.pack_into(">I", c1, 36, 3946)
    struct.pack_into(">I", c1, 58, 5959)
    c1[74] = max_slots & 0xFF
    c1[75] = max_slots & 0xFF
    c1[82] = max_bits & 0xFF
    return bytes(c1)


class MockSA30OverviewTransport(ScannerTransport):
    """Simulates LS-4000/LS-5000 + SA-30/SA-21 continuous 97-DPI overview and trailer sense."""

    def __init__(
        self,
        *,
        product: str = "LS-4000 ED",
        bus_type: str = "firewire",
        adapter_text: str = "36Strip",
        max_slots: int = 40,
        max_bits: int = 14,
        trailer_after_reads: int = 0,
        trailer_sense: tuple[int, int, int] = (0x03, 0x3B, 0x00),
        slot_fail_at: int = -1,
        slot_fail_sense: tuple[int, int, int] = (0x03, 0x3B, 0x00),
    ) -> None:
        super().__init__()
        self.product = product
        self.adapter_text = adapter_text
        self.max_slots = max_slots
        self.max_bits = max_bits
        self.trailer_after_reads = trailer_after_reads
        self.trailer_sense = trailer_sense
        self.slot_fail_at = slot_fail_at
        self.slot_fail_sense = slot_fail_sense
        self._open = False
        self.summary = DeviceSummary(
            device_path=f"mock://{product.lower().replace(' ', '_')}",
            bus_type=bus_type,
            model_name=product,
            product_code=product,
            revision="1.05",
        )
        self.b4_writes: list[bytes] = []
        self.last_sw_h_mud: int = 0
        self.last_sw_scan_kind: int = 0
        self.last_sw_x_res: int = 0
        self.last_sw_w_mud: int = 0
        self.read_count: int = 0
        self.scan_count: int = 0
        self._last_read_bytes: int = 0

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> DeviceSummary:
        self._open = True
        return self.summary

    def close(self) -> None:
        self._open = False

    def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
        return

    def recover(self) -> None:
        return

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = ScannerTransport.DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
        chunk_size: int = 65536,
    ) -> tuple[bytes, SenseInfo]:
        del direction, chunk_size
        op = cdb[0]

        if op == 0x00:
            return b"", _make_sense()

        if op == 0x12:
            if not (cdb[1] & 0x01):
                inq = bytearray(96)
                inq[8:16] = b"Nikon   "
                inq[16:32] = self.product.encode("ascii")[:16].ljust(16, b" ")
                inq[32:36] = b"1.05"
                return bytes(inq[: max(36, alloc_len)]), _make_sense()
            page = cdb[2]
            if page == 0x00:
                supp = [0x00, 0x01, 0xC1]
                buf = bytearray(b" " * 64)
                buf[0] = 0x06
                buf[1] = 0x00
                buf[3] = len(supp)
                buf[4 : 4 + len(supp)] = bytes(supp)
                return bytes(buf), _make_sense()
            if page == 0x01:
                return _make_vpd_text(0x01, self.adapter_text), _make_sense()
            if page == 0xC1:
                return _make_vpd_c1(max_slots=self.max_slots, max_bits=self.max_bits), _make_sense()
            return b"", _make_sense()

        if op == 0xE0:
            sub = cdb[2]
            if sub == 0xB4:
                self.b4_writes.append(bytes(data_out))
            return b"", _make_sense()

        if op == 0x24:  # SET WINDOW (8B header + 50B window descriptor)
            if len(data_out) >= 58:
                x_res, y_res = struct.unpack_from(">HH", data_out, 10)
                _, _, w_mud, h_mud = struct.unpack_from(">IIII", data_out, 14)
                self.last_sw_x_res = x_res
                self.last_sw_w_mud = w_mud
                self.last_sw_h_mud = h_mud
                self.last_sw_scan_kind = data_out[50]
            return b"", _make_sense()

        if op == 0x25:  # GET WINDOW
            gw = bytearray(64)
            gw[7] = 56
            struct.pack_into(">HH", gw, 10, self.last_sw_x_res or 97, self.last_sw_x_res or 97)
            struct.pack_into(">IIII", gw, 14, 0, 0, self.last_sw_w_mud or 3946, self.last_sw_h_mud or 47672)
            struct.pack_into(">I", gw, 54, 100000)
            return bytes(gw[: max(64, alloc_len)]), _make_sense()

        if op == 0x1B:  # SCAN
            if self.slot_fail_at >= 0 and self.scan_count == self.slot_fail_at:
                self.scan_count += 1
                return b"", _make_sense(*self.slot_fail_sense)
            self.scan_count += 1
            return b"", _make_sense()

        if op == 0x28:  # READ
            if cdb[2] == 0x87:
                return bytes(alloc_len), _make_sense()
            self.read_count += 1
            if self.trailer_after_reads > 0 and self.read_count > self.trailer_after_reads:
                return b"", _make_sense(*self.trailer_sense)
            want = max(1, alloc_len)
            # Deterministic non-empty RGB pattern
            if self.product.startswith("LS-5000") and self.last_sw_scan_kind == 0x02:
                # VED 1024-byte overview line blocks (170 px RGB u16 + 4B trailer)
                n_lines = max(1, want // 1024)
                line = bytearray(1024)
                vals = np.full(170 * 3, 28000, dtype=">u2").tobytes()
                line[:1020] = vals
                return bytes(line) * n_lines, _make_sense()
            if want % 2 == 0:
                pat = struct.pack(">H", 0x2000) * (want // 2)
            else:
                pat = b"\x20" * want
            return pat[:want], _make_sense()

        return b"", _make_sense()


def _build_synthetic_roll_landscape(
    n_frames: int,
    *,
    pitch_mm: float = 38.0,
    start_mm: float = 4.0,
    frame_len_mm: float = 36.0,
    strip_len_mm: float = 1524.0,
    strip_h_mm: float = 25.06,
    dpi: int = 97,
    positive: bool = False,
    dark_frame_indices: tuple[int, ...] = (3,),
) -> np.ndarray:
    px_per_mm = dpi / 25.4
    w = max(40, int(round(strip_len_mm * px_per_mm)))
    h = max(20, int(round(strip_h_mm * px_per_mm)))
    if positive:
        img = np.full((h, w, 3), 12, dtype=np.uint8)
        film_end_px = min(w, int(round((start_mm + n_frames * pitch_mm + 8.0) * px_per_mm)))
        img[:, film_end_px:, :] = 252  # open lamp trailer
    else:
        # Clear C-41 orange base transmittance
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[..., 0] = 214
        img[..., 1] = 120
        img[..., 2] = 64
        film_end_px = min(w, int(round((start_mm + n_frames * pitch_mm + 8.0) * px_per_mm)))
        img[:, film_end_px:, :] = 0  # black empty trailer

    y0 = max(1, int(round(0.05 * h)))
    y1 = min(h - 1, int(round(0.95 * h)))
    for i in range(n_frames):
        x0 = max(0, min(w - 1, int(round((start_mm + i * pitch_mm + (pitch_mm - frame_len_mm) * 0.5) * px_per_mm))))
        x1 = max(x0 + 2, min(w, int(round((start_mm + i * pitch_mm + (pitch_mm + frame_len_mm) * 0.5) * px_per_mm))))
        if i in dark_frame_indices:
            # Dark night scene with a few bright neon highlights
            if positive:
                img[y0:y1, x0:x1] = (24, 26, 36)
                mid = (x0 + x1) // 2
                img[y0 + 8 : y0 + 18, mid - 6 : mid + 6] = (220, 90, 120)
            else:
                img[y0:y1, x0:x1] = (205, 114, 60)
                mid = (x0 + x1) // 2
                img[y0 + 8 : y0 + 18, mid - 6 : mid + 6] = (40, 22, 14)
        else:
            val = 140 + (i % 5) * 20
            if positive:
                img[y0:y1, x0:x1] = (val, max(40, val - 25), max(30, val - 40))
            else:
                img[y0:y1, x0:x1] = (max(30, 210 - val), max(20, 115 - val // 2), max(12, 62 - val // 3))
    return img


class TestSA30RollPhase2(unittest.TestCase):
    def test_ls4000_sa30_overview_expands_h_mud_and_stops_on_trailer(self) -> None:
        tr = MockSA30OverviewTransport(
            product="LS-4000 ED",
            bus_type="firewire",
            adapter_text="36Strip",
            max_slots=40,
            max_bits=14,
            trailer_after_reads=3,
            trailer_sense=(0x03, 0x3B, 0x00),
        )
        sc = CoolscanScanner(transport=tr)
        try:
            sc.collect_diagnostics()
            res = sc.scan_strip_overview(dpi=97, length_mm=1524.0, height_mm=25.06)
            self.assertEqual(tr.last_sw_scan_kind, 0x02)
            self.assertEqual(tr.last_sw_h_mud, 240000)
            self.assertTrue(res.roll_trailer_reached)
            self.assertGreater(res.height_px, 100)
            self.assertGreaterEqual(len(tr.b4_writes), 2)
            self.assertEqual(tr.b4_writes[-1], bytes(9))
        finally:
            sc.close()

    def test_ls5000_sa30_overview_expands_h_mud_ved16(self) -> None:
        tr = MockSA30OverviewTransport(
            product="LS-5000 ED",
            bus_type="usb",
            adapter_text="36Strip",
            max_slots=40,
            max_bits=16,
            trailer_after_reads=2,
            trailer_sense=(0x02, 0x3A, 0x00),
        )
        sc = CoolscanScanner(transport=tr)
        try:
            sc.collect_diagnostics()
            res = sc.scan_strip_overview(dpi=97, length_mm=1524.0, height_mm=25.06)
            self.assertEqual(tr.last_sw_scan_kind, 0x02)
            self.assertEqual(tr.last_sw_h_mud, 240000)
            self.assertTrue(res.roll_trailer_reached)
            self.assertEqual(res.width_px, 94)
        finally:
            sc.close()

    def test_sa30_slot_fallback_stops_on_trailer_sense(self) -> None:
        tr = MockSA30OverviewTransport(
            product="LS-4000 ED",
            bus_type="firewire",
            adapter_text="36Strip",
            max_slots=40,
            max_bits=14,
            slot_fail_at=2,
            slot_fail_sense=(0x03, 0x3B, 0x00),
        )
        sc = CoolscanScanner(transport=tr)
        try:
            sc.collect_diagnostics()
            res = sc.scan_strip_overview(
                dpi=97,
                length_mm=400.0,
                height_mm=25.06,
                use_continuous=False,
            )
            self.assertTrue(res.roll_trailer_reached)
            self.assertGreater(res.height_px, 0)
        finally:
            sc.close()

    def test_sa21_overview_h_mud_unchanged(self) -> None:
        tr = MockSA30OverviewTransport(
            product="LS-4000 ED",
            bus_type="firewire",
            adapter_text="6Strip",
            max_slots=6,
            max_bits=14,
        )
        sc = CoolscanScanner(transport=tr)
        try:
            sc.collect_diagnostics()
            sc.scan_strip_overview(dpi=97, length_mm=232.0, height_mm=25.06)
            self.assertEqual(tr.last_sw_h_mud, 47672)
        finally:
            sc.close()

    def test_detect_roll_frames_36_standard_and_non_standard_pitch(self) -> None:
        sim = SimulatedCoolscanScanner(adapter_model="SA-30", roll_frames=36)
        ov = sim.scan_strip_overview(dpi=97, length_mm=sim.strip_length_mm, height_mm=sim.max_x_mm)
        land, _ = _orient_scan_landscape(ov)
        t0 = time.perf_counter()
        det = detect_roll_frames(
            land,
            strip_length_mm=float(ov.h_mm),
            strip_height_mm=float(sim.max_x_mm),
            film_type="color_negative",
            base_pitch_mm=38.0,
            frame_length_mm=36.0,
            max_frames=40,
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0)
        self.assertEqual(det.detected_count, 36)
        max_err = max(abs(det.frames[i].y_mm - sim._frame_starts_mm[i]) for i in range(36))
        self.assertLess(max_err, 1.5)

        # Non-standard 38.18 mm pitch (+6.5 mm drift at F36 if fixed pitch were used!)
        drift_img = _build_synthetic_roll_landscape(
            36, pitch_mm=38.18, start_mm=4.2, strip_len_mm=1400.0, positive=False
        )
        det_drift = detect_roll_frames(
            drift_img,
            strip_length_mm=1400.0,
            strip_height_mm=25.06,
            film_type="color_negative",
            base_pitch_mm=38.0,
            frame_length_mm=36.0,
            max_frames=40,
        )
        self.assertEqual(det_drift.detected_count, 36)
        gt_starts = [4.2 + i * 38.18 + 1.09 for i in range(36)]
        max_drift_err = max(abs(det_drift.frames[i].y_mm - gt_starts[i]) for i in range(36))
        self.assertLess(max_drift_err, 1.0)

    def test_detect_roll_frames_partial_12_and_slide_24(self) -> None:
        partial_img = _build_synthetic_roll_landscape(
            12, pitch_mm=38.0, start_mm=4.0, strip_len_mm=1524.0, positive=False, dark_frame_indices=(3,)
        )
        det_partial = detect_roll_frames(
            partial_img,
            strip_length_mm=1524.0,
            strip_height_mm=25.06,
            film_type="color_negative",
            max_frames=40,
        )
        self.assertEqual(det_partial.detected_count, 12)

        slide_img = _build_synthetic_roll_landscape(
            24, pitch_mm=38.0, start_mm=3.5, strip_len_mm=960.0, positive=True, dark_frame_indices=(5,)
        )
        det_slide = detect_roll_frames(
            slide_img,
            strip_length_mm=960.0,
            strip_height_mm=25.06,
            film_type="slide_positive",
            max_frames=40,
        )
        self.assertEqual(det_slide.detected_count, 24)

    def test_smart_retry_transient_persistent_nomedia_and_cancel(self) -> None:
        busy_err = CoolscanScanner.ScannerSenseError(_make_sense(0x02, 0x04, 0x01), "warming up")
        seek_err = CoolscanScanner.ScannerSenseError(_make_sense(0x02, 0x02, 0x01), "seek delay")
        no_media = CoolscanScanner.ScannerSenseError(_make_sense(0x02, 0x3A, 0x00), "no film")

        self.assertTrue(is_retryable_roll_scan_error(busy_err))
        self.assertTrue(is_retryable_roll_scan_error(seek_err))
        self.assertFalse(is_retryable_roll_scan_error(no_media))
        self.assertTrue(is_no_media_error(no_media))
        self.assertTrue(is_retryable_roll_scan_error(TransportError("timeout", disconnected=False)))
        self.assertFalse(is_retryable_roll_scan_error(TransportError("unplugged", disconnected=True)))

        class _DummyScanner:
            def __init__(self) -> None:
                self.aborts = 0
                self.waits = 0

            def abort(self) -> None:
                self.aborts += 1

            def wait_ready(self, timeout_s: float = 10.0, poll_interval_s: float = 0.1, cancel_event=None) -> None:
                self.waits += 1

        ds = _DummyScanner()
        calls = {"n": 0}

        def _flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise busy_err
            return "OK"

        retries = []
        out = run_batch_frame_with_retry(
            _flaky,
            scanner=ds,
            max_retries=2,
            retry_cb=lambda a, m, e: retries.append((a, m, e)),
        )
        self.assertTrue(out.succeeded)
        self.assertEqual(out.attempts, 3)
        self.assertEqual(len(retries), 2)
        self.assertEqual(ds.aborts, 2)
        self.assertEqual(ds.waits, 2)

        # No-media fails immediately without retry
        nm_calls = {"n": 0}

        def _no_media_fn():
            nm_calls["n"] += 1
            raise no_media

        out_nm = run_batch_frame_with_retry(_no_media_fn, scanner=ds, max_retries=2)
        self.assertFalse(out_nm.succeeded)
        self.assertTrue(out_nm.fatal)
        self.assertEqual(nm_calls["n"], 1)

        # Cancel event aborts immediately
        ev = threading.Event()
        ev.set()
        with self.assertRaises(InterruptedError):
            run_batch_frame_with_retry(_flaky, scanner=ds, cancel_event=ev)

    def test_scan_worker_skips_failed_cut_and_completes_batch(self) -> None:
        from PyQt5.QtWidgets import QApplication

        _app = QApplication.instance() or QApplication([])
        busy_err = CoolscanScanner.ScannerSenseError(_make_sense(0x02, 0x04, 0x01), "persistent seek delay")

        class _FakeBatchScanner:
            is_sa30_adapter = True

            def __init__(self) -> None:
                self.aborts = 0

            def display_adapter_name(self) -> str:
                return "SA-30"

            def abort(self) -> None:
                self.aborts += 1

            def wait_ready(self, **kwargs) -> None:
                return

            def scan_window(self, y_mm: float, **kwargs) -> ScanResult:
                if abs(y_mm - 40.0) < 1.0:
                    raise busy_err
                rgb = np.full((24, 36, 3), 20000, dtype=np.uint16)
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
                    h_mm=36.0,
                )

        boxes = [
            FrameBox(index=1, y_mm=2.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
            FrameBox(index=2, y_mm=40.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
            FrameBox(index=3, y_mm=78.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
        ]
        worker = ScanWorker(
            _FakeBatchScanner(),
            "scan_frames",
            frames=boxes,
            scan_cfg={"smart_recovery": True, "dpi": 100, "bit_depth": 14, "include_ir": False},
        )
        scanned: list[int] = []
        failed: list[tuple[int, str]] = []
        finished: list[tuple[bool, str]] = []
        worker.frameScanned.connect(lambda idx, _res, _len: scanned.append(idx))
        worker.frameFailed.connect(lambda idx, msg: failed.append((idx, msg)))
        worker.finishedTask.connect(lambda _act, ok, msg, _err: finished.append((ok, msg)))
        worker.run()

        self.assertEqual(scanned, [1, 3])
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0][0], 2)
        self.assertTrue(finished[-1][0])
        self.assertIn("2/3", finished[-1][1])
        self.assertIn("F2", finished[-1][1])

    def test_headless_gui_sa30_simulator_auto_index_and_restore_sa21(self) -> None:
        from PyQt5.QtCore import QCoreApplication, QSettings
        from PyQt5.QtWidgets import QApplication

        global _QAPP_REF
        _QAPP_REF = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "sa30_phase2.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                for _ in range(50):
                    QCoreApplication.processEvents()
                    if win._worker is not None and win._worker.isRunning():
                        win._worker.wait(5000)
                        QCoreApplication.processEvents()
                        continue
                    break
                win._chk_sim.setChecked(True)
                idx_sa30 = win._combo_sim_adapter.findData("SA-30")
                self.assertGreaterEqual(idx_sa30, 0)
                win._combo_sim_adapter.setCurrentIndex(idx_sa30)

                self.assertIn("SA-30 (40컷)", win._status_badge.text())
                self.assertEqual(win._btn_diag.text(), "SA-30 진단")
                self.assertEqual(win._btn_scan_strip.text(), "롤 프리뷰 스캔 (SA-30)")

                ov = win.sim_scanner.scan_strip_overview(
                    dpi=97,
                    length_mm=win.sim_scanner.strip_length_mm,
                    height_mm=win.sim_scanner.max_x_mm,
                )
                win._on_strip_ready(ov)
                self.assertEqual(len(win._strip_canvas.frames), 36)

                # Switch back to SA-21 and confirm 6-cut default behavior restores cleanly
                idx_sa21 = win._combo_sim_adapter.findData("SA-21")
                win._combo_sim_adapter.setCurrentIndex(idx_sa21)
                self.assertEqual(win._btn_diag.text(), "SA-21 진단")
                self.assertEqual(win._btn_scan_strip.text(), "통스트립 프리뷰 스캔 (100 DPI)")
                self.assertEqual(win.sim_scanner.profile.max_slots, 6)
                self.assertEqual(win.sim_scanner.strip_length_mm, 232.0)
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

    def test_detect_roll_frames_dense_negative_highlights_and_mechanical_jitter(self) -> None:
        # Reproduce real B&W roll failure: dense overexposed sky (raw_mean < 0.01) mid-roll
        # combined with realistic camera mechanical pitch jitter (~±0.45 mm) and trailing zero padding.
        px_per_mm = 3.75
        n_frames = 34
        nominal_pitch = 38.52
        frame_len = 36.0
        strip_len_mm = 1340.0
        h = 96
        w = int(round(strip_len_mm * px_per_mm))

        rng = np.random.default_rng(42)
        gap_positions = [0.6]
        for i in range(n_frames):
            jitter = float(rng.uniform(-0.45, 0.45)) if 0 < i < n_frames - 1 else 0.0
            gap_positions.append(gap_positions[-1] + nominal_pitch + jitter)
        # Keep cumulative walk realistic (~1.0 mm peak excursion)
        actual_end_mm = gap_positions[-1] + 2.0
        film_end_px = min(w, int(round(actual_end_mm * px_per_mm)))

        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Clear film base (bright on negative) across active roll length; zeros after trailer
        img[:, :film_end_px, :] = 195
        y0, y1 = 6, h - 6
        true_centers: list[float] = []
        for i in range(n_frames):
            g_l = gap_positions[i]
            g_r = gap_positions[i + 1]
            c_mm = 0.5 * (g_l + g_r)
            true_centers.append(c_mm)
            x0 = max(0, int(round((c_mm - 0.5 * frame_len) * px_per_mm)))
            x1 = min(film_end_px, int(round((c_mm + 0.5 * frame_len) * px_per_mm)))
            if i in (17, 18):
                # Dense overexposed sky/highlight frame: raw pixels near 0 (must NOT be empty_col!)
                img[y0:y1, x0:x1, :] = 1
            else:
                base_val = 28 + (i % 5) * 8
                img[y0:y1, x0:x1, :] = base_val

        det = detect_roll_frames(
            img,
            strip_length_mm=strip_len_mm,
            strip_height_mm=25.06,
            film_type="bw_negative",
            base_pitch_mm=38.0,
            frame_length_mm=frame_len,
            max_frames=40,
        )
        self.assertEqual(det.detected_count, n_frames)
        self.assertAlmostEqual(det.pitch_mm, nominal_pitch, delta=0.15)
        for i, cand in enumerate(det.frames):
            pred_c = cand.y_mm + 0.5 * cand.length_mm
            self.assertLessEqual(
                abs(pred_c - true_centers[i]),
                0.8,
                f"F{i+1} center {pred_c:.2f} mm drifted from true {true_centers[i]:.2f} mm",
            )

    def test_closed_loop_y_offset_step_guards_and_live_drift_replay(self) -> None:
        from coolscan.roll_scan import compute_closed_loop_y_offset_step

        # Low confidence or outlier delta must NOT update offset
        low = compute_closed_loop_y_offset_step(5.34, 4.00, 0.55)
        self.assertFalse(low.updated)
        self.assertAlmostEqual(low.new_offset_mm, 5.34, places=2)
        self.assertEqual(low.reason, "low_confidence")

        out = compute_closed_loop_y_offset_step(5.34, 12.50, 0.92)
        self.assertFalse(out.updated)
        self.assertAlmostEqual(out.new_offset_mm, 5.34, places=2)
        self.assertEqual(out.reason, "outlier_delta")

        # Per-step clamp to max_step_mm=2.5
        clamped = compute_closed_loop_y_offset_step(5.34, 1.34, 0.90, alpha=0.85, max_step_mm=2.5)
        self.assertTrue(clamped.updated)
        self.assertAlmostEqual(clamped.new_offset_mm, 2.84, places=2)

        # Replay exact real LS-4000 ED + SA-30 F01..F23 cumulative roller-slip curve
        true_drift = [
            0.24, -0.11, -0.14, 0.11, -0.04, 0.06, -0.13,
            -0.61, -0.90, -0.77, -0.82, -1.06, -1.04, -1.43,
            -1.43, -1.68, -1.79, -1.99, -2.43, -2.28, -2.66,
            -2.72, -2.82,
        ]
        baseline = 5.34
        live = baseline
        residuals: list[float] = []
        for d in true_drift:
            implied = baseline + d
            residuals.append(implied - live)
            trk = compute_closed_loop_y_offset_step(live, implied, 0.85, alpha=0.85)
            self.assertTrue(trk.updated)
            live = trk.new_offset_mm
        self.assertLessEqual(max(abs(r) for r in residuals), 0.55)
        self.assertLessEqual(abs(residuals[-1]), 0.20)

    def test_scan_worker_closed_loop_y_tracking_and_mid_roll_pre_probe(self) -> None:
        from coolscan.roll_scan import RollYTrackResult

        class _TrackingScanner:
            supports_roll_sections = True
            max_single_pass_mm = 37.84

            def __init__(self, base_offset: float = 5.34) -> None:
                self._last_overview_result = object()
                self._base_offset = base_offset
                self.pre_probes: list[tuple[float, float]] = []
                self.seen_offsets: list[float] = []

            def get_y_offset_mm(self) -> float:
                return self._base_offset

            def display_adapter_name(self) -> str:
                return "SA-30"

            def set_y_offset_mm(self, _v: float) -> None:
                raise AssertionError("Closed-loop tracking must not permanently mutate scanner baseline")

            def probe_local_y_offset_at(self, req_y_mm: float, current_offset_mm: float, **_kw) -> RollYTrackResult:
                self.pre_probes.append((req_y_mm, current_offset_mm))
                return RollYTrackResult(True, current_offset_mm, 3.34, 3.34, -2.0, 0.88, "ok")

            def scan_window(self, y_mm: float, y_offset_mm: float = 0.0, **_kw) -> ScanResult:
                self.seen_offsets.append(float(y_offset_mm))
                return ScanResult(
                    rgb=np.full((24, 36, 3), 24000, dtype=np.uint16),
                    ir=None,
                    dpi=4000,
                    bit_depth=14,
                    width_px=36,
                    height_px=24,
                    x_mm=0.0,
                    y_mm=y_mm + y_offset_mm,
                    w_mm=25.06,
                    h_mm=37.84,
                )

            def track_roll_y_offset_from_scan(self, _res: ScanResult, req_y_mm: float, current_offset_mm: float, **_kw) -> RollYTrackResult:
                return RollYTrackResult(True, current_offset_mm, round(current_offset_mm - 0.5, 2), current_offset_mm - 0.5, -0.5, 0.86, "ok")

        # Case 1: Starting from F01 (y=2.0) -> NO pre-probe, sequential closed-loop updates applied
        sc1 = _TrackingScanner(base_offset=5.34)
        w1 = ScanWorker(
            sc1,
            "scan_frames",
            frames=[
                FrameBox(index=1, y_mm=2.0, length_mm=37.84, x_mm=0.0, height_mm=25.06, enabled=True),
                FrameBox(index=2, y_mm=40.0, length_mm=37.84, x_mm=0.0, height_mm=25.06, enabled=True),
            ],
            scan_cfg={"dpi": 4000, "bit_depth": 14, "include_ir": False},
        )
        w1.run()
        self.assertEqual(sc1.pre_probes, [])
        self.assertEqual(sc1.seen_offsets, [5.34, 4.84])
        self.assertEqual(sc1.get_y_offset_mm(), 5.34)

        # Case 2: Resuming mid-roll (F15, y=540.0, 4000 DPI) -> runs 1 local pre-probe, locks immediately
        sc2 = _TrackingScanner(base_offset=5.34)
        w2 = ScanWorker(
            sc2,
            "scan_frames",
            frames=[
                FrameBox(index=15, y_mm=540.0, length_mm=37.84, x_mm=0.0, height_mm=25.06, enabled=True),
                FrameBox(index=16, y_mm=578.0, length_mm=37.84, x_mm=0.0, height_mm=25.06, enabled=True),
            ],
            scan_cfg={"dpi": 4000, "bit_depth": 14, "include_ir": False},
        )
        w2.run()
        self.assertEqual(sc2.pre_probes, [(540.0, 5.34)])
        self.assertEqual(sc2.seen_offsets, [3.34, 2.84])
        self.assertEqual(sc2.get_y_offset_mm(), 5.34)


if __name__ == "__main__":
    unittest.main()
