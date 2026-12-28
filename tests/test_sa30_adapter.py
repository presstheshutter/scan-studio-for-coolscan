# SPDX-License-Identifier: GPL-3.0-or-later
"""Mock-hardware and headless-GUI unit tests for Phase 1 SA-30 (36Strip) adapter support."""
from __future__ import annotations

import os
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from coolscan.scanner import (
    AdapterInfo,
    CoolscanScanner,
    DiagnosticSnapshot,
    ScannerIdentity,
    _match_adapter_code,
)
from coolscan.sense_codes import SenseInfo, decode_sense
from coolscan.simulator import SimulatedCoolscanScanner
from coolscan.transport import DeviceSummary, ScannerTransport


def _ok_sense() -> SenseInfo:
    return decode_sense(bytes(18))


def _make_vpd_text(page: int, text: str, total_len: int = 64) -> bytes:
    raw = text.encode("ascii") + b"\x00"
    buf = bytearray(b" " * total_len)
    buf[0] = 0x06
    buf[1] = page & 0xFF
    buf[2] = 0x00
    buf[3] = len(raw) + 1
    buf[4] = len(raw)
    buf[5 : 5 + len(raw)] = raw
    return bytes(buf)


def _make_vpd_c1(
    *,
    mud: int = 4000,
    boundary_x: int = 3946,
    boundary_y: int = 5959,
    max_y_end: int = 33227,
    max_slots: int = 6,
    max_bits: int = 14,
    holder_page: int = 0x00,
) -> bytes:
    c1 = bytearray(96)
    c1[0] = 0x06
    c1[1] = 0xC1
    c1[3] = 92
    c1[15] = holder_page & 0xFF
    struct.pack_into(">H", c1, 20, mud)
    struct.pack_into(">I", c1, 36, boundary_x)
    struct.pack_into(">I", c1, 46, max_y_end)
    struct.pack_into(">I", c1, 58, boundary_y)
    c1[74] = max_slots & 0xFF
    c1[75] = max_slots & 0xFF
    c1[82] = max_bits & 0xFF
    return bytes(c1)


class MockAdapterTransport(ScannerTransport):
    """Minimal SCSI mock returning configurable INQUIRY / VPD pages for all 4 Coolscan models."""

    def __init__(
        self,
        *,
        product: str,
        bus_type: str = "firewire",
        adapter_text: str = "36Strip",
        max_slots: int = 40,
        max_bits: int = 14,
        boundary_x: int = 3946,
        boundary_y: int = 5959,
        max_y_end: int = 33227,
        inject_noisy_vpd: bool = False,
        ls9000_holder_page: int = 0x00,
        ls9000_holder_text: str = "",
    ) -> None:
        super().__init__()
        self.product = product
        self.max_slots = max_slots
        self.max_bits = max_bits
        self.boundary_x = boundary_x
        self.boundary_y = boundary_y
        self.max_y_end = max_y_end
        self.adapter_text = adapter_text
        self.inject_noisy_vpd = inject_noisy_vpd
        self.ls9000_holder_page = ls9000_holder_page
        self.ls9000_holder_text = ls9000_holder_text
        self._open = False
        self.summary = DeviceSummary(
            device_path=f"mock://{product.replace(' ', '_').lower()}",
            bus_type=bus_type,
            model_name=product,
            product_code=product,
            revision="1.05",
        )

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
        del direction, data_out, chunk_size
        op = cdb[0]
        if op == 0x00:
            return b"", _ok_sense()
        if op == 0x12:
            evpd = cdb[1] & 0x01
            if not evpd:
                inq = bytearray(96)
                inq[8:16] = b"Nikon   "
                inq[16:32] = self.product.encode("ascii")[:16].ljust(16, b" ")
                inq[32:36] = b"1.05"
                return bytes(inq[: max(36, alloc_len)]), _ok_sense()

            page = cdb[2]
            if page == 0x00:
                supported = [0x00, 0x01, 0x47 if self.adapter_text == "36Strip" else 0x46, 0xC1]
                if self.inject_noisy_vpd:
                    supported.extend([0xD1, 0xE1])
                if self.ls9000_holder_page:
                    supported.append(self.ls9000_holder_page)
                vpd0 = bytearray(b" " * 64)
                vpd0[0] = 0x06
                vpd0[1] = 0x00
                vpd0[3] = len(supported)
                vpd0[4 : 4 + len(supported)] = bytes(supported)
                return bytes(vpd0), _ok_sense()
            if page == 0x01:
                return _make_vpd_text(0x01, self.adapter_text), _ok_sense()
            if page == 0x47:
                return _make_vpd_text(0x47, "36SA_OBJECT"), _ok_sense()
            if page == 0x46:
                return _make_vpd_text(0x46, "6SA_OBJECT"), _ok_sense()
            if page == 0xD1 and self.inject_noisy_vpd:
                return _make_vpd_text(0xD1, "noise 240 data"), _ok_sense()
            if page == 0xE1 and self.inject_noisy_vpd:
                return _make_vpd_text(0xE1, "noise 6Strip data"), _ok_sense()
            if page == 0xC1:
                return (
                    _make_vpd_c1(
                        boundary_x=self.boundary_x,
                        boundary_y=self.boundary_y,
                        max_y_end=self.max_y_end,
                        max_slots=self.max_slots,
                        max_bits=self.max_bits,
                        holder_page=self.ls9000_holder_page,
                    ),
                    _ok_sense(),
                )
            if self.ls9000_holder_page and page == self.ls9000_holder_page:
                return _make_vpd_text(page, self.ls9000_holder_text), _ok_sense()
        return b"", _ok_sense()


class TestSA30AdapterPhase1(unittest.TestCase):
    def test_match_adapter_code_precedence(self) -> None:
        self.assertEqual(_match_adapter_code("36Strip", _make_vpd_text(0x01, "36Strip")), "36Strip")
        self.assertEqual(_match_adapter_code("6Strip", _make_vpd_text(0x01, "6Strip")), "6Strip")
        self.assertEqual(_match_adapter_code("Strip", _make_vpd_text(0x01, "Strip")), "Strip")
        self.assertEqual(_match_adapter_code("Mount", _make_vpd_text(0x01, "Mount")), "Mount")
        self.assertEqual(_match_adapter_code("Feeder", _make_vpd_text(0x01, "Feeder")), "Feeder")
        self.assertEqual(_match_adapter_code("240", _make_vpd_text(0x01, "240")), "240")
        self.assertEqual(_match_adapter_code("", b"\x06\xd1\x00\x05\x04noise"), "")
        self.assertEqual(
            _match_adapter_code("noise 6Strip", b"noise 6Strip", allow_substring=False),
            "",
        )

    def test_ls4000_sa30_detection_and_geometry(self) -> None:
        tr = MockAdapterTransport(
            product="LS-4000 ED",
            bus_type="firewire",
            adapter_text="36Strip",
            max_slots=40,
            max_bits=14,
            inject_noisy_vpd=True,
        )
        sc = CoolscanScanner(transport=tr)
        try:
            snap = sc.collect_diagnostics()
            self.assertEqual(snap.adapter.model, "SA-30")
            self.assertEqual(snap.adapter.raw_code, "36Strip")
            self.assertTrue(snap.adapter.is_sa30)
            self.assertFalse(snap.adapter.is_sa21)
            self.assertTrue(snap.adapter.is_strip_feeder)
            self.assertTrue(sc.is_sa30_adapter)
            self.assertTrue(sc.is_strip_feeder_adapter)
            self.assertFalse(sc.is_single_slide_adapter)
            self.assertEqual(sc.display_adapter_name(), "SA-30")
            self.assertEqual(sc.profile.max_slots, 40)
            self.assertEqual(sc.strip_length_mm, 1524.0)
            self.assertEqual(sc._max_y_span_mud(), 240000)
        finally:
            sc.close()

    def test_ls5000_sa30_detection_and_geometry(self) -> None:
        tr = MockAdapterTransport(
            product="LS-5000 ED",
            bus_type="usb",
            adapter_text="36Strip",
            max_slots=40,
            max_bits=16,
        )
        sc = CoolscanScanner(transport=tr)
        try:
            snap = sc.collect_diagnostics()
            self.assertEqual(snap.adapter.model, "SA-30")
            self.assertEqual(sc.profile.max_slots, 40)
            self.assertEqual(sc.strip_length_mm, 1524.0)
            self.assertEqual(sc._max_y_span_mud(), 240000 + sc.LS50_MAX_BASE_MUD)
        finally:
            sc.close()

    def test_sa21_ma21_ls9000_regression(self) -> None:
        cases = [
            ("LS-50 ED", "usb", "6Strip", 6, 14, 0x00, "", "SA-21", 232.0, False),
            ("LS-4000 ED", "firewire", "6Strip", 6, 14, 0x00, "", "SA-21", 232.0, False),
            ("LS-5000 ED", "usb", "6Strip", 6, 16, 0x00, "", "SA-21", 232.0, False),
            ("LS-4000 ED", "firewire", "Mount", 1, 14, 0x00, "", "MA-21", 37.84, False),
            ("LS-9000 ED", "firewire", "SL-1", 1, 16, 0x16, "Brownie with G", "FH-869G", 202.0, False),
        ]
        for prod, bus, atext, slots, bits, hpage, htext, exp_model, exp_len, exp_sa30 in cases:
            with self.subTest(product=prod, adapter=exp_model):
                tr = MockAdapterTransport(
                    product=prod,
                    bus_type=bus,
                    adapter_text=atext,
                    max_slots=slots,
                    max_bits=bits,
                    boundary_x=8964 if "9000" in prod else 3946,
                    boundary_y=13000 if "9000" in prod else 5959,
                    max_y_end=33227,
                    ls9000_holder_page=hpage,
                    ls9000_holder_text=htext,
                )
                sc = CoolscanScanner(transport=tr)
                try:
                    snap = sc.collect_diagnostics()
                    self.assertEqual(snap.adapter.model, exp_model)
                    self.assertEqual(sc.is_sa30_adapter, exp_sa30)
                    self.assertAlmostEqual(sc.strip_length_mm, exp_len, places=2)
                finally:
                    sc.close()

    def test_simulator_sa30_properties_parity(self) -> None:
        sim_sa21 = SimulatedCoolscanScanner(adapter_model="SA-21")
        self.assertFalse(sim_sa21.is_sa30_adapter)
        self.assertTrue(sim_sa21.is_strip_feeder_adapter)
        sim_ma21 = SimulatedCoolscanScanner(adapter_model="MA-21")
        self.assertFalse(sim_ma21.is_sa30_adapter)
        self.assertFalse(sim_ma21.is_strip_feeder_adapter)
        sim_sa30 = SimulatedCoolscanScanner(adapter_model="SA-30")
        self.assertTrue(sim_sa30.is_sa30_adapter)
        self.assertTrue(sim_sa30.is_strip_feeder_adapter)

    def test_headless_gui_sa30_badge_and_labels(self) -> None:
        from PyQt5.QtCore import QCoreApplication, QSettings
        from PyQt5.QtWidgets import QApplication
        from coolscan.gui.main_window import CoolscanMainWindow

        global _QAPP_REF
        _QAPP_REF = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "sa30_adapter.ini")
            win = CoolscanMainWindow(
                initial_simulation=False,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                win._simulation_mode = False
                sc = win.real_scanner
                tr_sa30 = MockAdapterTransport(
                    product="LS-4000 ED",
                    bus_type="firewire",
                    adapter_text="36Strip",
                    max_slots=40,
                    max_bits=14,
                )
                sc.transport = tr_sa30
                snap_sa30 = sc.collect_diagnostics()
                win._on_diagnostics_ready(snap_sa30)

                self.assertIn("SA-30 (40컷)", win._status_badge.text())
                self.assertIn("36Strip", win._status_badge.toolTip())
                self.assertEqual(win._btn_diag.text(), "SA-30 진단")
                self.assertEqual(win._btn_scan_strip.text(), "롤 프리뷰 스캔 (SA-30)")
                self.assertEqual(win._strip_len_mm, 1524.0)

                # Switch back to SA-21 and confirm labels restore cleanly
                tr_sa21 = MockAdapterTransport(
                    product="LS-4000 ED",
                    bus_type="firewire",
                    adapter_text="6Strip",
                    max_slots=6,
                    max_bits=14,
                )
                sc.transport = tr_sa21
                snap_sa21 = sc.collect_diagnostics()
                win._on_diagnostics_ready(snap_sa21)

                self.assertEqual(win._btn_diag.text(), "SA-21 진단")
                self.assertEqual(win._btn_scan_strip.text(), "통스트립 프리뷰 스캔 (100 DPI)")
                self.assertEqual(win._strip_len_mm, 232.0)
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


if __name__ == "__main__":
    unittest.main()
