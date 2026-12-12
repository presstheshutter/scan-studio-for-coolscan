# SPDX-License-Identifier: GPL-3.0-or-later
"""Comprehensive unit, hardware-mock, E2E, and headless GUI tests for seamless panorama scanning."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from typing import Optional
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QCoreApplication, QPoint, QSettings, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coolscan import (
    CoolscanScanner,
    SimulatedCoolscanScanner,
    detect_frozen_scanlines,
    estimate_panorama_tile_count,
    plan_panorama_tiles_mm,
    prepare_ir_analysis,
    restore_from_ir_analysis,
    save_image,
    stitch_panorama_tiles,
)
from coolscan.panorama import register_and_blend_seam
from coolscan.gui.main_window import (
    CoolscanMainWindow,
    _export_scan_result,
    _orient_scan_landscape,
)
from coolscan.processing import RenderParams, _compute_oriented_ridge_map, remove_dust_ir_density
from coolscan.scsi_transport import (
    ERROR_IO_PENDING,
    ERROR_OPERATION_ABORTED,
    FILE_FLAG_OVERLAPPED,
    IOCTL_SCSISCAN_CMD,
    IOCTL_SCSISCAN_SET_TIMEOUT,
    SRB_STATUS_SUCCESS,
    ScsiScanTransport,
    ScsiTransportError,
)
from coolscan.sense_codes import SenseInfo, decode_sense
from coolscan.transport import DeviceSummary, ScannerTransport, TransportError


def _ok_sense() -> SenseInfo:
    return decode_sense(bytes(4))


class _MockCoolscanTransport(ScannerTransport):
    """Deterministic mock transport recording SCSI CDBs, validating slot boundaries, and returning synthetic scanlines."""

    def __init__(
        self,
        product: str,
        bcd_device: int = 0x0102,
        eof_on_scan_index: Optional[int] = None,
        eof_sense_bytes: bytes = b"\x02\x02\x3A\x00",
    ):
        self.product = product
        bus = "usb" if "LS-50" in product else "firewire"
        self.summary = DeviceSummary(
            device_path=f"mock://{product}",
            bus_type=bus,
            vendor_id=0x04B0,
            product_id=0x4001 if bus == "usb" else 0x4000,
            bcd_device=bcd_device,
            model_name=product,
            product_code=product,
            max_packet_size=512,
        )
        self._open = True
        self.cdbs: list[tuple[int, bytes, bytes]] = []
        self.set_window_calls: list[dict] = []
        self.boundary_calls: list[list[tuple[int, int]]] = []
        self.frame_table_8f_calls: list[list[int]] = []
        self.af_calls: list[tuple[int, int]] = []
        self.abort_calls: int = 0
        self.release_calls: int = 0
        self.ae_exposures = {1: 111111, 2: 222222, 3: 333333}
        self._active_windows: dict[int, dict] = {}
        self._read_cursor_y = 0
        self._last_scan_windows: list[int] = []
        self._is_ls50 = "LS-50" in product
        self._eof_on_scan_index = eof_on_scan_index
        self._eof_sense_bytes = bytes(eof_sense_bytes)
        self._tile_scan_count = 0

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> DeviceSummary:
        self._open = True
        return self.summary

    def close(self) -> None:
        self._open = False

    def set_timeouts(self, read_s: float = 120.0, write_s: float = 30.0) -> None:
        pass

    def cancel_io(self) -> None:
        pass

    def recover(self) -> None:
        pass

    def _validate_window_in_boundaries(self, y0: int, h_mud: int) -> None:
        if not self.boundary_calls:
            return
        ranges = self.boundary_calls[-1]
        y1 = y0 + max(1, h_mud) - 1
        for slot_y0, slot_y1 in ranges:
            if slot_y0 <= y0 and y1 <= slot_y1:
                return
        raise AssertionError(
            f"{self.product}: window [{y0}, {y1}] not contained in any boundary slot {ranges}"
        )

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = ScannerTransport.DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
    ) -> tuple[bytes, SenseInfo]:
        op = cdb[0]
        self.cdbs.append((op, cdb, data_out))

        if op == 0x00:
            return b"", _ok_sense()

        if op == 0x12:
            evpd = cdb[1] & 0x01
            page = cdb[2]
            if evpd:
                if page == 0x00:
                    return bytes([0x06, 0x00, 0x00, 0x03, 0x01, 0xC0, 0xC1]), _ok_sense()
                if page == 0xC1:
                    buf = bytearray(96)
                    buf[0:4] = bytes([0x06, 0xC1, 0x00, 92])
                    struct.pack_into(">H", buf, 20, 4000)
                    struct.pack_into(">I", buf, 36, 3946)
                    struct.pack_into(">I", buf, 58, 5959)
                    buf[74] = 6
                    buf[75] = 6
                    buf[82] = 14
                    return bytes(buf), _ok_sense()
                buf = bytearray(max(16, alloc_len))
                buf[5:11] = b"6Strip"
                return bytes(buf[:alloc_len]), _ok_sense()
            inq = bytearray(96)
            inq[8:16] = b"Nikon   "
            inq[16:32] = self.product.encode("ascii").ljust(16, b" ")[:16]
            inq[32:36] = b"1.02"
            return bytes(inq[:alloc_len]), _ok_sense()

        if op == 0x1A:
            buf = bytearray(20)
            struct.pack_into(">H", buf, 8, 4000)
            return bytes(buf[:alloc_len]), _ok_sense()

        if op == 0x15 or op == 0x16 or op == 0xC1:
            return b"", _ok_sense()

        if op == 0x17:
            self.release_calls += 1
            return b"", _ok_sense()

        if op == 0xC0:
            self.abort_calls += 1
            return b"", _ok_sense()

        if op == 0xE0:
            sub = cdb[2]
            if sub == 0xA0 and len(data_out) >= 9:
                x_mud, y_mud = struct.unpack(">II", data_out[1:9])
                self.af_calls.append((x_mud, y_mud))
            return b"", _ok_sense()

        if op == 0xE1:
            sub = cdb[2]
            buf = bytearray(max(13, alloc_len))
            if sub == 0xC1:
                struct.pack_into(">I", buf, 1, 1842)
            return bytes(buf[:alloc_len]), _ok_sense()

        if op == 0x2A:
            dtc = cdb[2]
            if dtc == 0x88:
                n_frames = data_out[2]
                ranges = []
                for i in range(n_frames):
                    y0, _, y1, _ = struct.unpack_from(">IIII", data_out, 4 + i * 16)
                    assert y1 >= y0, f"Invalid boundary slot ({y0}, {y1})"
                    assert (y1 - y0 + 1) <= 6000, f"Oversized boundary slot ({y0}, {y1}) width={y1 - y0 + 1}"
                    if ranges:
                        assert y0 > ranges[-1][1], f"Non-monotonic slots: {ranges[-1]} vs {(y0, y1)}"
                    ranges.append((y0, y1))
                self.boundary_calls.append(ranges)
            elif dtc == 0x8F:
                n_frames = data_out[2]
                starts = []
                for i in range(n_frames):
                    origin, _, _ = struct.unpack_from(">IHH", data_out, 4 + i * 8)
                    starts.append(origin)
                self.frame_table_8f_calls.append(starts)
            return b"", _ok_sense()

        if op == 0x24:
            w = data_out[8:58]
            wid = w[0]
            x_res, y_res = struct.unpack_from(">HH", w, 2)
            x_off, y_off, w_mud, h_mud = struct.unpack_from(">IIII", w, 6)
            bpp = w[26]
            scan_kind = w[42]
            exp = struct.unpack_from(">I", w, 46)[0]
            if wid == 1 and scan_kind in (0x01, 0x40):
                self._validate_window_in_boundaries(y_off, h_mud)
            info = {
                "wid": wid,
                "x_res": x_res,
                "y_res": y_res,
                "x_off": x_off,
                "y_off": y_off,
                "w_mud": w_mud,
                "h_mud": h_mud,
                "bpp": bpp,
                "scan_kind": scan_kind,
                "exp": exp,
            }
            self._active_windows[wid] = info
            self.set_window_calls.append(info)
            return b"", _ok_sense()

        if op == 0x25:
            wid = cdb[5]
            buf = bytearray(58)
            if wid in (1, 2, 3):
                struct.pack_into(">I", buf, 54, self.ae_exposures[wid])
            return bytes(buf[:alloc_len]), _ok_sense()

        if op == 0x1B:
            self._last_scan_windows = list(data_out)
            self._read_cursor_y = 0
            w1 = self._active_windows.get(1, {})
            if w1.get("scan_kind") == 0x01:
                if self._eof_on_scan_index is not None and self._tile_scan_count >= self._eof_on_scan_index:
                    return b"", decode_sense(self._eof_sense_bytes)
                self._tile_scan_count += 1
            return b"", _ok_sense()

        if op == 0x28:
            w1 = self._active_windows.get(1, {})
            pitch = max(1, 4000 // max(100, int(w1.get("x_res", 400))))
            lw = max(2, (int(w1.get("w_mud", 4000)) // pitch))
            lh = max(2, (int(w1.get("h_mud", 4000)) // pitch))
            y_off = int(w1.get("y_off", 0))
            bpp = int(w1.get("bpp", 14))
            n_colors = max(1, len(self._last_scan_windows))
            bytes_per_px = 2 if bpp > 8 else 1
            line_bytes = n_colors * lw * bytes_per_px
            n_lines = max(1, min(lh - self._read_cursor_y, alloc_len // max(1, line_bytes)))

            phys_y_off = float(y_off) / 1.0195 if self._is_ls50 else float(y_off)
            ys = (phys_y_off + (self._read_cursor_y + np.arange(n_lines)) * pitch).astype(np.float32)[:, None]
            xs = (np.arange(lw, dtype=np.float32) * pitch)[None, :]
            base = 0.45 + 0.30 * np.sin(ys * 0.0021) * np.cos(xs * 0.0033) + 0.15 * np.sin((ys + xs) * 0.0014)
            self._read_cursor_y += n_lines

            if bytes_per_px == 2:
                vals = np.clip(base * 12000.0, 500, 15000).astype(">u2")
                if self._is_ls50:
                    block = np.zeros((n_colors, n_lines, lw), dtype=">u2")
                    for c in range(n_colors):
                        block[c] = vals
                else:
                    block = np.zeros((n_lines, n_colors, lw), dtype=">u2")
                    for c in range(n_colors):
                        block[:, c, :] = vals
                raw = block.tobytes()
            else:
                vals = np.clip(base * 220.0, 10, 245).astype(np.uint8)
                if self._is_ls50:
                    block = np.zeros((n_colors, n_lines, lw), dtype=np.uint8)
                    for c in range(n_colors):
                        block[c] = vals
                else:
                    block = np.zeros((n_lines, n_colors, lw), dtype=np.uint8)
                    for c in range(n_colors):
                        block[:, c, :] = vals
                raw = block.tobytes()

            if len(raw) < alloc_len:
                raw = raw + bytes(alloc_len - len(raw))
            return raw[:alloc_len], _ok_sense()

        return b"", _ok_sense()


class TestPanoramaPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_tile_planner_counts_and_overlaps(self) -> None:
        self.assertEqual(estimate_panorama_tile_count(36.0, 37.84), 1)
        self.assertEqual(estimate_panorama_tile_count(37.84, 37.84), 1)
        self.assertEqual(estimate_panorama_tile_count(65.0, 37.84), 2)
        self.assertEqual(estimate_panorama_tile_count(95.0, 37.84), 3)
        self.assertEqual(estimate_panorama_tile_count(100.0, 37.84), 3)

        for y0, length in [(2.5, 65.0), (10.0, 80.0), (2.5, 100.0)]:
            plans = plan_panorama_tiles_mm(y_mm=y0, h_mm=length, max_tile_h_mm=37.84)
            self.assertGreaterEqual(len(plans), 2)
            self.assertAlmostEqual(plans[0].req_y_mm, y0, places=3)
            self.assertAlmostEqual(plans[-1].req_y_mm + plans[-1].req_h_mm, y0 + length, places=3)
            for idx, p in enumerate(plans):
                self.assertLessEqual(p.req_h_mm, 37.84 + 1e-6)
                if idx > 0:
                    ov_ratio = p.expected_overlap_prev_mm / p.req_h_mm
                    self.assertGreaterEqual(ov_ratio, 0.149)
                    self.assertLessEqual(ov_ratio, 0.21)

    def test_exhaustive_ls4000_and_ls50_boundary_invariants(self) -> None:
        for h_mud in (3000, 4720, 5600, 5959):
            for y0 in range(0, 36000 - h_mud + 1, 137):
                ranges = CoolscanScanner._build_ls4000_tile_boundaries(y0, h_mud, 6, 6000)
                self.assertIsNotNone(ranges)
                assert ranges is not None
                self.assertEqual(len(ranges), 6)
                anchored = False
                for i, (s0, s1) in enumerate(ranges):
                    self.assertGreaterEqual(s1, s0)
                    self.assertLessEqual(s1 - s0 + 1, 6000)
                    self.assertLessEqual(s1, 35999)
                    if i > 0:
                        self.assertEqual(s0, ranges[i - 1][1] + 1)
                    if s0 == y0 and (y0 + h_mud - 1) <= s1:
                        anchored = True
                self.assertTrue(anchored, f"LS-4000 boundary failed anchored containment for y0={y0}, h={h_mud}")

        for h_mud in (3000, 4720, 5959):
            for y0 in range(0, 38500 - h_mud + 1, 211):
                ranges = CoolscanScanner._build_ls50_frame_table(y0, 6, 6000)
                self.assertEqual(len(ranges), 6)
                self.assertGreaterEqual(ranges[0][0], 0)
                self.assertLessEqual(ranges[0][0], CoolscanScanner.LS50_MAX_BASE_MUD)
                for i, (s0, s1) in enumerate(ranges):
                    self.assertGreaterEqual(s1, s0)
                    self.assertLessEqual(s1 - s0 + 1, 6000)
                    self.assertLessEqual(s1, 38499)
                    if i > 0:
                        self.assertEqual(s0, ranges[i - 1][1] + 1)
                self.assertTrue(any(s0 <= y0 and (y0 + h_mud - 1) <= s1 for s0, s1 in ranges))

    def test_stitcher_accuracy_symmetry_and_edge_cases(self) -> None:
        rng = np.random.default_rng(42)
        full_h, full_w = 2400, 800
        ys = np.linspace(0.0, 12.0, full_h, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 8.0, full_w, dtype=np.float32)[None, :]

        r = 0.50 + 0.28 * np.sin(ys * 1.9 + xs * 0.8) + 0.12 * np.cos(xs * 2.7)
        g = 0.42 + 0.25 * np.cos(ys * 1.4 - xs * 1.1)
        b = 0.36 + 0.22 * np.sin(ys * 2.3 + xs * 1.5)
        noise = rng.normal(0.0, 0.008, size=(full_h, full_w)).astype(np.float32)

        rgb_full = np.clip(np.stack([r + noise, g + noise, b + noise], axis=-1) * 65535.0, 0, 65535).astype(np.uint16)
        ir_full = np.full((full_h, full_w), 58000, dtype=np.uint16)
        ir_full[835:845, 395:405] = 8000
        rgb_full[835:845, 395:405, :] = 9000

        t0_rgb = rgb_full[:920].copy()
        t0_ir = ir_full[:920].copy()

        t1_rgb = np.roll(rgb_full[740:1660].copy(), shift=5, axis=1)
        t1_ir = np.roll(ir_full[740:1660].copy(), shift=5, axis=1)
        t0_rgb[:, :75, :] = 62000
        t0_rgb[:, -75:, :] = 62000
        t1_rgb[:, :75, :] = 4000
        t1_rgb[:, -75:, :] = 4000

        t2_rgb = np.roll(rgb_full[1495:2400].copy(), shift=-4, axis=1)
        t2_ir = np.roll(ir_full[1495:2400].copy(), shift=-4, axis=1)
        t2_rgb[:, :75, :] = 50000
        t2_rgb[:, -75:, :] = 50000

        out_rgb, out_ir, stats = stitch_panorama_tiles(
            tiles_rgb=[t0_rgb, t1_rgb, t2_rgb],
            tiles_ir=[t0_ir, t1_ir, t2_ir],
            expected_overlaps_px=[166, 170],
            dpi=1000,
        )
        self.assertEqual(len(stats), 2)
        self.assertFalse(stats[0].fallback)
        self.assertFalse(stats[1].fallback)
        self.assertEqual(stats[0].dy_px, 14)   # actual=180 vs exp=166
        self.assertEqual(stats[1].dy_px, -5)   # actual=165 vs exp=170
        self.assertEqual(stats[0].dx_px, -5)
        self.assertEqual(stats[1].dx_px, 4)
        self.assertEqual(out_rgb.shape[0], full_h)
        self.assertIsNotNone(out_ir)
        self.assertEqual(out_rgb.shape[:2], out_ir.shape[:2])
        self.assertLess(int(out_ir[840, 400]), 15000)

        # Symmetric search test: -2.23mm smaller & +4.0mm larger overlap at 1000 DPI (exp_ov=245 px)
        t_a = rgb_full[:1200].copy()
        t_b_small = rgb_full[1200 - 157 : 2200].copy()  # -2.23mm overlap
        out_s, _, st_s = stitch_panorama_tiles([t_a, t_b_small], None, [245], dpi=1000)
        self.assertFalse(st_s[0].fallback)
        self.assertEqual(st_s[0].actual_overlap_px, 157)
        self.assertEqual(out_s.shape[0], 2200)

        t_b_large = rgb_full[1200 - 403 : 2200].copy()  # +4.0mm overlap
        out_l, _, st_l = stitch_panorama_tiles([t_a, t_b_large], None, [245], dpi=1000)
        self.assertFalse(st_l[0].fallback)
        self.assertEqual(st_l[0].actual_overlap_px, 403)
        self.assertEqual(out_l.shape[0], 2200)

        # Stage 1/2 ds > 1 test (w=1972 -> ds=3) with 2D non-collinear texture
        wide_h, wide_w = 1200, 1972
        yw = np.linspace(0, 10, wide_h, dtype=np.float32)[:, None]
        xw = np.linspace(0, 16, wide_w, dtype=np.float32)[None, :]
        wide_pat = 0.5 + 0.25 * np.sin(yw * 2.1 + 0.35 * yw * yw + xw * 1.3) + 0.18 * np.cos(yw * 3.7 - xw * 2.3)
        wide_full = np.clip(wide_pat * 65535.0, 0, 65535).astype(np.uint16)
        wide_rgb = np.stack([wide_full, wide_full, wide_full], axis=-1)
        w0 = wide_rgb[:700].copy()
        w1 = np.roll(wide_rgb[510:1200].copy(), shift=7, axis=1)
        out_w, _, st_w = stitch_panorama_tiles([w0, w1], None, [175], dpi=2000)
        self.assertFalse(st_w[0].fallback)
        self.assertEqual(st_w[0].actual_overlap_px, 190)
        self.assertEqual(st_w[0].dx_px, -7)
        self.assertEqual(out_w.shape[0], wide_h)

        # Blank overlap fallback
        flat0 = np.full((300, 200, 3), 20000, dtype=np.uint16)
        flat1 = np.full((300, 200, 3), 20000, dtype=np.uint16)
        out_f, _, st_f = stitch_panorama_tiles([flat0, flat1], None, [60], dpi=400)
        self.assertTrue(st_f[0].fallback)
        self.assertEqual(st_f[0].dx_px, 0)
        self.assertEqual(st_f[0].actual_overlap_px, 60)
        self.assertEqual(out_f.shape[0], 540)

        # Dtype coercion (uint16 + uint8), 2D grayscale, orphan prev_ir, narrow w=10
        u8_tile = (t_b_small >> 8).astype(np.uint8)
        out_mix, _, _ = stitch_panorama_tiles([t_a, u8_tile], None, [157], dpi=1000)
        self.assertEqual(out_mix.dtype, np.uint16)
        self.assertGreater(float(np.mean(out_mix[1500:])), 10000.0)

        gray0 = t_a[..., 0]
        gray1 = t_b_small[..., 0]
        out_g, _, _ = stitch_panorama_tiles([gray0, gray1], None, [157], dpi=1000)
        self.assertEqual(out_g.ndim, 2)
        self.assertEqual(out_g.shape[0], 2200)

        out_orp_rgb, out_orp_ir, _ = stitch_panorama_tiles([t_a, t_b_small], [t0_ir, None], [157], dpi=1000)
        self.assertIsNone(out_orp_ir)
        self.assertEqual(out_orp_rgb.shape[0], 2200)

        narrow0 = t_a[:, :10, :]
        narrow1 = t_b_small[:, :10, :]
        out_n, _, _ = stitch_panorama_tiles([narrow0, narrow1], None, [157], dpi=1000)
        self.assertEqual(out_n.shape[1], 10)

        # P0-3: 1D flat horizon/sea boundary (both same-array and independent tile noise) must trigger fallback
        h_hz, w_hz = 1200, 800
        col_x = np.linspace(0.0, 1.0, w_hz, dtype=np.float32)[None, :]
        horizon_1d = np.where(col_x < 0.45, 0.78, 0.18).astype(np.float32)
        for seed in (11, 22, 33):
            rng_hz = np.random.default_rng(seed)
            hz_img = np.clip(
                (horizon_1d + rng_hz.normal(0.0, 0.008, size=(h_hz, w_hz)).astype(np.float32)) * 65535.0,
                0,
                65535,
            ).astype(np.uint16)
            hz_rgb = np.stack([hz_img, hz_img, hz_img], axis=-1)
            _, _, st_hz = stitch_panorama_tiles([hz_rgb[:700], hz_rgb[500:]], None, [200], dpi=1000)
            self.assertTrue(st_hz[0].fallback)
            self.assertEqual(st_hz[0].dy_px, 0)
            self.assertEqual(st_hz[0].dx_px, 0)

            hz_t0 = np.clip(
                (horizon_1d + rng_hz.normal(0.0, 0.008, size=(700, w_hz)).astype(np.float32)) * 65535.0,
                0,
                65535,
            ).astype(np.uint16)
            hz_t1 = np.clip(
                (horizon_1d + rng_hz.normal(0.0, 0.008, size=(700, w_hz)).astype(np.float32)) * 65535.0,
                0,
                65535,
            ).astype(np.uint16)
            _, _, st_hz_indep = stitch_panorama_tiles(
                [np.stack([hz_t0] * 3, -1), np.stack([hz_t1] * 3, -1)],
                None,
                [200],
                dpi=1000,
            )
            self.assertTrue(st_hz_indep[0].fallback)
            self.assertEqual(st_hz_indep[0].dy_px, 0)
            self.assertEqual(st_hz_indep[0].dx_px, 0)

        # P0-4: 4000 DPI high-grain film (ds=7) must NOT reject Stage 2 1:1 refinement
        hg_h, hg_w = 1800, 3946
        rng_hg = np.random.default_rng(77)
        y_hg = np.linspace(0.0, 16.0, hg_h, dtype=np.float32)[:, None]
        x_hg = np.linspace(0.0, 32.0, hg_w, dtype=np.float32)[None, :]
        clean_hg = 0.50 + 0.18 * np.sin(y_hg * 2.1 + 0.3 * y_hg * y_hg + x_hg * 1.3) + 0.14 * np.cos(y_hg * 3.4 - x_hg * 2.1)
        grain_hg = rng_hg.normal(0.0, 0.08, size=(hg_h, hg_w)).astype(np.float32)
        full_hg = np.clip((clean_hg + grain_hg) * 65535.0, 0, 65535).astype(np.uint16)
        rgb_hg = np.stack([full_hg, full_hg, full_hg], axis=-1)
        t0_hg = rgb_hg[:1000].copy()
        t1_hg = np.roll(rgb_hg[700:1800].copy(), shift=11, axis=1)  # actual_ov=300 vs exp_ov=283 -> dy=+17, dx=-11
        _, _, st_hg = stitch_panorama_tiles([t0_hg, t1_hg], None, [283], dpi=4000)
        self.assertFalse(st_hg[0].fallback)
        self.assertLessEqual(abs(st_hg[0].dx_px - (-11)), 1)
        self.assertLessEqual(abs(st_hg[0].dy_px - 17), 1)

    def test_processing_wide_panorama_ridge_proxy_and_tiff(self) -> None:
        # Corner scratch response at -10 deg must match center on 4:1 wide panorama
        H, W = 986, 3937
        res_D = np.zeros((H, W), dtype=np.float32)
        for k in range(-25, 26):
            res_D[120 + k, 80 + int(round(k * 0.176))] = 0.045
            res_D[H // 2 + k, W // 2 + int(round(k * 0.176))] = 0.045
        valid = np.ones((H, W), dtype=bool)
        damp = np.ones((H, W), dtype=np.float32)
        rmap, _ = _compute_oriented_ridge_map(res_D, valid, damp, dpi=1000)
        corner_peak = float(np.max(rmap[90:150, 50:110]))
        center_peak = float(np.max(rmap[H // 2 - 30 : H // 2 + 30, W // 2 - 30 : W // 2 + 30]))
        self.assertGreater(corner_peak, 0.85 * center_peak)

        # Narrow-height wide crop proxy shape mismatch fix (reconstruct_rgb=True)
        H_ex, W_ex = 180, 4000
        rgb_ex = np.full((H_ex, W_ex, 3), 42000, dtype=np.uint16)
        ir_ex = np.full((H_ex, W_ex), 52000, dtype=np.uint16)
        ir_ex[88:92, 2000:2010] = 9000
        ana = prepare_ir_analysis(rgb_ex, ir_ex, dpi=1000, film_type="slide_positive")
        proxy_rgb = np.full((64, 1400, 3), 42000, dtype=np.uint16)
        cleaned, mask, _ = restore_from_ir_analysis(
            proxy_rgb, ana, sensitivity=0.55, reconstruct_rgb=True, target_max_dim=1400
        )
        self.assertEqual(cleaned.shape[:2], mask.shape[:2])

        # P0-5: slide_positive reconstruct_rgb=True (mutate_d_rgb=True) + _export_scan_result preserves defect_mask
        rgb_sl = np.full((120, 400, 3), 40000, dtype=np.uint16)
        ir_sl = np.full((120, 400), 50000, dtype=np.uint16)
        ir_sl[55:60, 195:205] = 8000
        cleaned_sl, mask_sl, state_sl = remove_dust_ir_density(
            rgb_sl, ir_sl, dpi=1000, film_type="slide_positive", reconstruct_rgb=True
        )
        self.assertEqual(cleaned_sl.shape, rgb_sl.shape)
        self.assertGreater(int((mask_sl > 0).sum()), 0)
        self.assertIsNotNone(state_sl.get("defect_mask"))

        # Uncompressed TIFF + DPI check (actual IFD tag verification)
        with tempfile.TemporaryDirectory() as tmp:
            tif_p = Path(tmp) / "wide.tif"
            save_image(np.full((64, 128, 3), 30000, dtype=np.uint16), str(tif_p), dpi=2000)
            self.assertTrue(tif_p.exists())
            self.assertGreater(tif_p.stat().st_size, 40000)
            from PIL import Image
            with Image.open(tif_p) as im:
                dpi_tag = im.info.get("dpi")
                self.assertIsNotNone(dpi_tag)
                self.assertAlmostEqual(float(dpi_tag[0]), 2000.0, places=1)
                self.assertAlmostEqual(float(dpi_tag[1]), 2000.0, places=1)
                self.assertEqual(im.info.get("compression"), "raw")

    def test_mocked_hardware_ls50_and_ls4000_protocol(self) -> None:
        # Test both 2-tile (65mm) and 3-tile crossing slots 2->3->4 (y=70, h=95mm)
        for product, bcd, ms in [("LS-50 ED", 0x0102, 1), ("LS-4000 ED", 0x0110, 2)]:
            for y_req, h_req, exp_tiles in [(2.5, 65.0, 2), (70.0, 95.0, 3)]:
                transport = _MockCoolscanTransport(product=product, bcd_device=bcd)
                scanner = CoolscanScanner(transport=transport)
                res = scanner.scan_window(
                    x_mm=0.0,
                    y_mm=y_req,
                    w_mm=25.06,
                    h_mm=h_req,
                    dpi=400,
                    bit_depth=14,
                    include_ir=True,
                    autofocus_first=True,
                    multisampling=ms,
                    skip_ae=False,
                )
                self.assertEqual(res.tile_count, exp_tiles)
                self.assertEqual(res.multisampling, ms)
                self.assertIsNotNone(res.ir)
                self.assertEqual(len(transport.af_calls), 1)
                ae_calls = [c for c in transport.set_window_calls if c["scan_kind"] == 0x40]
                self.assertEqual(len(ae_calls), 3)

                tile_rgb_windows = [
                    c for c in transport.set_window_calls
                    if c["scan_kind"] == 0x01 and c["wid"] in (1, 2, 3)
                ]
                self.assertEqual(len(tile_rgb_windows), exp_tiles * ms * 3)
                for w in tile_rgb_windows:
                    self.assertLessEqual(w["h_mud"], 5959)
                    self.assertEqual(w["exp"], transport.ae_exposures[w["wid"]])

                seams = (res.stitch_info or {}).get("seams", [])
                self.assertEqual(len(seams), exp_tiles - 1)
                for s in seams:
                    self.assertFalse(s["fallback"])
                    # LS-50 LS50_Y_SCALE physical overlap accuracy check (dy_px within +/- 2 px at 400 DPI)
                    self.assertLessEqual(abs(s["dy_px"]), 2)

                self.assertGreaterEqual(len(transport.frame_table_8f_calls), exp_tiles)
                self.assertGreaterEqual(len(transport.boundary_calls), exp_tiles)

        # LS-4000 single-frame scan_window uses shifted 0x88 + 0x8F anchored at hw_y (consistent with panorama tiles)
        t_single = _MockCoolscanTransport(product="LS-4000 ED", bcd_device=0x0110)
        s_single = CoolscanScanner(transport=t_single)
        res_single = s_single.scan_window(0.0, 8.0, 25.06, 26.0, dpi=400, skip_ae=True)
        hw_y_single = int(round(res_single.y_mm * 4000 / 25.4))
        self.assertEqual(hw_y_single % 7, 0)
        self.assertGreaterEqual(len(t_single.frame_table_8f_calls), 1)
        expected_8f = [CoolscanScanner._encode_transport_origin(s0)[0] for s0, _ in t_single.boundary_calls[-1]]
        self.assertEqual(t_single.frame_table_8f_calls[-1], expected_8f)
        self.assertIn(hw_y_single, t_single.frame_table_8f_calls[-1])

        # LS-50 must clamp multisampling=4 to 1
        t_ls50 = _MockCoolscanTransport(product="LS-50 ED", bcd_device=0x0102)
        s_ls50 = CoolscanScanner(transport=t_ls50)
        res_ms = s_ls50.scan_window(0.0, 2.5, 25.06, 65.0, dpi=400, multisampling=4, skip_ae=True)
        self.assertEqual(res_ms.multisampling, 1)

        # Cancel mid-tile raises InterruptedError and calls abort() + release()
        cancel_ev = threading.Event()
        t_cancel = _MockCoolscanTransport(product="LS-4000 ED", bcd_device=0x0110)
        s_cancel = CoolscanScanner(transport=t_cancel)
        def _cancel_cb(frac: float, msg: str) -> None:
            if frac > 0.25:
                cancel_ev.set()
        with self.assertRaises(InterruptedError):
            s_cancel.scan_window(0.0, 2.5, 25.06, 65.0, dpi=400, cancel_event=cancel_ev, progress_cb=_cancel_cb, skip_ae=True)
        self.assertGreaterEqual(t_cancel.abort_calls, 1)
        self.assertGreaterEqual(t_cancel.release_calls, 1)

        # P0-1: End-of-film sense matrix + abort() cleanup on Tile 2 EOF
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x02\x02\x3A\x00")))
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x09\x09\x80\x01")))
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x09\x09\x80\x02")))
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x03\x03\x3B\x00")))
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x03\x03\x3B\x0E")))
        self.assertFalse(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x05\x05\x26\x00")))

        for eof_bytes in (b"\x02\x02\x3A\x00", b"\x09\x09\x80\x02", b"\x03\x03\x3B\x00"):
            t_eof = _MockCoolscanTransport(
                product="LS-50 ED",
                bcd_device=0x0102,
                eof_on_scan_index=2,
                eof_sense_bytes=eof_bytes,
            )
            s_eof = CoolscanScanner(transport=t_eof)
            res_eof = s_eof.scan_window(0.0, 70.0, 25.06, 95.0, dpi=400, include_ir=True, skip_ae=True)
            self.assertEqual(res_eof.tile_count, 2)
            self.assertIsNotNone(res_eof.ir)
            self.assertGreaterEqual(t_eof.abort_calls, 1)

        # P0-2: LS-50 slot 5+ (y=155, h=65 and y=130, h=95) keeps base <= 2500 and end <= 38499
        for y_slot5, h_slot5 in ((155.0, 65.0), (130.0, 95.0)):
            t_s5 = _MockCoolscanTransport(product="LS-50 ED", bcd_device=0x0102)
            s_s5 = CoolscanScanner(transport=t_s5)
            res_s5 = s_s5.scan_window(0.0, y_slot5, 25.06, h_slot5, dpi=400, skip_ae=True)
            self.assertGreaterEqual(res_s5.tile_count, 2)
            for bd in t_s5.boundary_calls:
                self.assertLessEqual(bd[0][0], CoolscanScanner.LS50_MAX_BASE_MUD)
                self.assertLessEqual(bd[-1][1], 38499)

    def test_simulator_e2e_ir_and_export(self) -> None:
        sim = SimulatedCoolscanScanner()

        # Full-width (25.06mm) 65mm quick preview must exercise non-zero dx_px registration
        res_prev = sim.scan_window(
            x_mm=0.0,
            y_mm=2.5,
            w_mm=25.06,
            h_mm=65.0,
            dpi=400,
            bit_depth=14,
            include_ir=False,
            autofocus_first=False,
            skip_ae=True,
        )
        self.assertEqual(res_prev.tile_count, 2)
        self.assertIsNone(res_prev.ir)
        self.assertFalse(res_prev.stitch_info["seams"][0]["fallback"])
        self.assertNotEqual(res_prev.stitch_info["seams"][0]["dx_px"], 0)

        # End-of-strip clamping: y=200, h=65 collapses to 1 tile (~32mm)
        res_eof = sim.scan_window(x_mm=0.0, y_mm=200.0, w_mm=25.06, h_mm=65.0, dpi=400, skip_ae=True)
        self.assertEqual(res_eof.tile_count, 1)
        self.assertLessEqual(res_eof.h_mm, 33.0)

        # 8-bit panorama with 4x multisampling
        res_8 = sim.scan_window(
            x_mm=0.0, y_mm=2.5, w_mm=25.06, h_mm=65.0, dpi=400, bit_depth=8, include_ir=True, multisampling=4
        )
        self.assertEqual(res_8.bit_depth, 8)
        self.assertEqual(res_8.rgb.dtype, np.uint8)
        self.assertEqual(res_8.multisampling, 4)

        # Cancel mid-scan on simulator
        cancel_ev = threading.Event()
        def _sim_cancel(frac: float, msg: str) -> None:
            if frac > 0.60:
                cancel_ev.set()
        with self.assertRaises(InterruptedError):
            sim.scan_window(0.0, 2.5, 25.06, 65.0, dpi=400, cancel_event=cancel_ev, progress_cb=_sim_cancel)

        # Full 1000 DPI 95mm 3-tile panorama + IR v3 + Export
        res_full = sim.scan_window(
            x_mm=0.0, y_mm=2.5, w_mm=25.06, h_mm=95.0, dpi=1000, bit_depth=14,
            include_ir=True, autofocus_first=True, multisampling=2,
        )
        self.assertEqual(res_full.tile_count, 3)
        raw_rgb, raw_ir = _orient_scan_landscape(res_full)
        analysis = prepare_ir_analysis(raw_rgb, raw_ir, dpi=res_full.dpi, film_type="color_negative")
        cleaned, mask, state = restore_from_ir_analysis(
            raw_rgb, analysis, sensitivity=0.55, reconstruct_rgb=False, target_max_dim=1400
        )
        self.assertIsNotNone(mask)
        self.assertEqual(max(cleaned.shape[:2]), 1400)
        self.assertIsNotNone(state.get("cleaned_density_f32"))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = _export_scan_result(
                res=res_full,
                params=RenderParams(),
                out_dir=out_dir,
                prefix="xpan_test",
                fmt="both",
                start_num=1,
                prevent_overwrite=True,
                jpeg_quality=95,
                frame_index=1,
                dump_raw_ir=False,
            )
            self.assertEqual(len(saved), 2)
            for fname in saved:
                self.assertTrue((out_dir / fname).exists())
                self.assertGreater((out_dir / fname).stat().st_size, 10000)

    def test_headless_gui_panorama_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "settings.ini")
            settings = QSettings(ini_path, QSettings.IniFormat)
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=settings,
            )
            try:
                win._edit_out_dir.setText(tmp)
                win._chk_sound_alert.setChecked(False)

                # Window minimum size fits 1340x840 (both width and height)
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertLessEqual(win.minimumSizeHint().height(), 840)
                self.assertFalse(win._chk_prepend_lead.isChecked())
                win._chk_prepend_lead.setChecked(True)

                # Normal mode enforces 37.84mm single-pass guard
                self.assertFalse(win._chk_panorama_mode.isChecked())
                self.assertAlmostEqual(win._active_max_frame_length_mm(), 37.84, places=2)

                # XPan preset turns on panorama mode and places 65mm frames
                win._apply_xpan_preset()
                self.assertTrue(win._chk_panorama_mode.isChecked())
                self.assertTrue(win._strip_canvas.panorama_mode)
                self.assertGreaterEqual(len(win._strip_canvas.frames), 2)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 65.0, places=2)

                # Right-edge drag near 232mm must NOT falsely emit maxLengthExceeded
                canvas = win._strip_canvas
                canvas.resize(800, 220)
                exceeded_signals: list[float] = []
                canvas.maxLengthExceeded.connect(exceeded_signals.append)
                last_idx = len(canvas.frames) - 1
                canvas.select_frame(last_idx)
                canvas.frames[last_idx].y_mm = 190.0
                canvas.frames[last_idx].length_mm = 30.0
                sr = canvas._strip_rect()
                r = canvas._box_to_rect(canvas.frames[last_idx], sr)
                press_pt = QPoint(int(round(r.right())), int(round(r.center().y())))
                canvas.mousePressEvent(QMouseEvent(QMouseEvent.MouseButtonPress, press_pt, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
                move_pt = QPoint(int(round(sr.right() + 30)), int(round(r.center().y())))
                canvas.mouseMoveEvent(QMouseEvent(QMouseEvent.MouseMove, move_pt, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
                canvas.mouseReleaseEvent(QMouseEvent(QMouseEvent.MouseButtonRelease, move_pt, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
                self.assertEqual(exceeded_signals, [])
                self.assertAlmostEqual(canvas.frames[last_idx].end_mm(), 232.0, delta=0.5)

                # Toggling panorama mode OFF restores _spin_pitch from 68.0 to 38.0 and clamps frames
                win._chk_panorama_mode.setChecked(False)
                self.assertAlmostEqual(win._spin_pitch.value(), 38.0, places=2)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 37.84, places=2)

                # Re-apply XPan preset, verify _on_strip_ready preserves 65mm length
                win._apply_xpan_preset()
                ov = win.sim_scanner.scan_strip_overview(dpi=100, length_mm=232.0)
                win._on_strip_ready(ov)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 65.0, places=2)

                # Quick preview on XPan frame (400 DPI, unsaved)
                win._strip_canvas.select_frame(0)
                win._on_preview_single_clicked()
                self.assertTrue(win._worker.wait(10000))
                QCoreApplication.processEvents()
                self.assertIn(1, win._scanned_frames)
                self.assertIn(1, win._preview_only_frames)
                self.assertEqual(win._scanned_frames[1].tile_count, 2)

                # Mixed batch scan: F1=36mm single-pass, F3=65mm 2-tile (F2 disabled -> non-contiguous)
                win._strip_canvas.frames[0].length_mm = 36.0
                win._strip_canvas.frames[1].enabled = False
                win._strip_canvas.frames[2].enabled = True
                idx_400 = win._combo_dpi.findData(400)
                win._combo_dpi.setCurrentIndex(idx_400)
                start_before = win._spin_start_num.value()
                win._on_scan_batch_clicked()
                self.assertTrue(win._worker.wait(15000))
                QCoreApplication.processEvents()
                self.assertEqual(win._scanned_frames[1].tile_count, 1)
                self.assertEqual(win._scanned_frames[3].tile_count, 2)
                # Non-contiguous F1 + F3 -> start_num advances past max index (1 + 3 = 4)
                self.assertEqual(win._spin_start_num.value(), start_before + 3)

                # P0-7: Tab 2 meta + long ETA progress label must not blow up window minimum width or height
                win._on_worker_progress(50, "파노라마 타일 2/3 스캔 중 | 경과 01:23 · 남음 약 02:45 (초과 테스트 문자열)")
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertLessEqual(win.minimumSizeHint().height(), 840)

                # P0-5: Stale-gen _on_preview_ready still caches analysis_entry & injects into pending job
                stale_ana = {"D_rgb": np.zeros((4, 4, 3), dtype=np.float32), "meta": {"test": True}}
                stale_key = (3, win._frame_scan_gen[3], "color_negative")
                win._preview_gen += 1
                win._preview_worker.submit(
                    win._preview_gen,
                    {"fidx": 3, "analysis_key": stale_key, "cached_analysis": None},
                )
                win._on_preview_ready(
                    win._preview_gen - 1,
                    {
                        "fidx": 3,
                        "scan_gen": win._frame_scan_gen[3],
                        "analysis_key": stale_key,
                        "analysis_entry": stale_ana,
                        "params": RenderParams(),
                        "disp_u8": np.zeros((4, 4, 3), dtype=np.uint8),
                        "mask": None,
                        "ir_diag": {},
                    },
                )
                self.assertIn(stale_key, win._ir_analysis_cache)
                with win._preview_worker._cond:
                    pending = win._preview_worker._pending_job
                    if pending is not None and pending.get("analysis_key") == stale_key:
                        self.assertIs(pending.get("cached_analysis"), stale_ana)
                win._preview_worker.clear_pending()

                # Frame deletion shifts _scanned_frames keys cleanly
                win._strip_canvas.select_frame(0)
                win._on_del_frame_clicked()
                self.assertNotIn(1, win._scanned_frames)
                self.assertIn(2, win._scanned_frames)

                # Save settings and reload in a fresh window
                win._apply_xpan_preset()
                win._save_settings()
            finally:
                # P0-6: Verify safe closeEvent with active background workers completes without deadlock/crash
                win.close()
                deadline = time.monotonic() + 15.0
                while (win._export_worker.isRunning() or win._preview_worker.isRunning() or win._close_pending) and time.monotonic() < deadline:
                    QCoreApplication.processEvents()
                    time.sleep(0.02)
                self.assertFalse(win._export_worker.isRunning())
                self.assertFalse(win._preview_worker.isRunning())
                self.assertFalse(win._close_pending)

            # Verify ExportWorker actually wrote files
            tifs = list(Path(tmp).glob("*.tif"))
            jpgs = list(Path(tmp).glob("*.jpg"))
            self.assertGreaterEqual(len(tifs), 2)
            self.assertGreaterEqual(len(jpgs), 2)

            # Reload settings round-trip
            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertTrue(win2._chk_panorama_mode.isChecked())
                self.assertTrue(win2._chk_prepend_lead.isChecked())
                self.assertAlmostEqual(win2._spin_flen.value(), 65.0, places=2)
                self.assertAlmostEqual(win2._spin_pitch.value(), 68.0, places=2)
                self.assertEqual(len(win2._strip_canvas.frames), 3)
            finally:
                win2._export_worker.stop()
                win2._export_worker.wait(5000)
                win2._preview_worker.stop()
                win2._preview_worker.wait(5000)
                win2.close()

    def test_detect_frozen_scanlines_and_seam_guard(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 240, 200
        xs = np.linspace(0.0, 4.0 * np.pi, w, dtype=np.float32)[None, :]
        ys = np.linspace(0.0, 5.5 * np.pi, 140, dtype=np.float32)[:, None]
        tex = np.clip((0.5 + 0.35 * np.sin(ys) * np.cos(xs)) * 255.0, 0, 255).astype(np.uint8)
        top = np.repeat(tex[:, :, None], 3, axis=2)
        frozen_line = top[-1:, :, :]
        streak = np.repeat(frozen_line, h - 140, axis=0)
        tile_frozen = np.concatenate([top, streak], axis=0)
        is_f, start_r, run_l = detect_frozen_scanlines(tile_frozen, min_run_rows=32)
        self.assertTrue(is_f)
        self.assertGreaterEqual(start_r, 138)
        self.assertGreaterEqual(run_l, 90)

        # Uniform flat sky / clear border must NOT trigger frozen-scanline detector
        flat_sky = np.full((h, w, 3), 210, dtype=np.uint8)
        flat_sky[:, :, 2] = 235
        noise = rng.integers(-1, 2, size=(h, w, 3), dtype=np.int16)
        flat_sky = np.clip(flat_sky.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        is_flat_f, _, _ = detect_frozen_scanlines(flat_sky, min_run_rows=32)
        self.assertFalse(is_flat_f)

        # Frozen streak tails in adjacent tiles must not produce false ncc=1.0 seam match
        prev_tile = np.repeat(frozen_line, 260, axis=0)
        prev_tile[:140] = top
        next_tile = np.repeat(frozen_line, 260, axis=0)
        _, _, stats = register_and_blend_seam(
            prev_rgb=prev_tile,
            next_rgb=next_tile,
            prev_ir=None,
            next_ir=None,
            expected_overlap_px=100,
            dpi=400,
        )
        self.assertTrue(stats.fallback)

    def test_scan_strip_overview_wait_ready_and_retry(self) -> None:
        class _ContRetryMock(_MockCoolscanTransport):
            def __init__(self) -> None:
                super().__init__(product="LS-4000 ED", bcd_device=0x0110)
                self._failed_first_kind2 = False

            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
            ) -> tuple[bytes, SenseInfo]:
                op = cdb[0]
                if op == 0x24:
                    w = data_out[8:58]
                    if w[42] == 0x02 and not self._failed_first_kind2:
                        self._failed_first_kind2 = True
                        self.cdbs.append((op, cdb, data_out))
                        return b"", decode_sense(b"\x05\x05\x26\x00")
                if op == 0x28:
                    w1 = self._active_windows.get(1, {})
                    if w1.get("scan_kind") == 0x02:
                        self.cdbs.append((op, cdb, data_out))
                        cont_lw = 96
                        line_bytes = cont_lw * 3 * 2
                        n_lines = max(1, alloc_len // line_bytes)
                        vals = np.full((n_lines, 3, cont_lw), 12000, dtype=">u2")
                        raw = vals.tobytes()
                        if len(raw) < alloc_len:
                            raw = raw + bytes(alloc_len - len(raw))
                        return raw[:alloc_len], _ok_sense()
                return super().execute_cdb(cdb, direction=direction, data_out=data_out, alloc_len=alloc_len)

        t = _ContRetryMock()
        scanner = CoolscanScanner(transport=t)
        res = scanner.scan_strip_overview()
        self.assertEqual(res.dpi, 97)
        self.assertGreaterEqual(t.abort_calls, 1)

        # Verify wait_ready (0x00) runs after final E0/B4(0) + C1 before RELEASE (0x17)
        b4_off_indices = [
            idx for idx, (op, cdb, data_out) in enumerate(t.cdbs)
            if op == 0xE0 and len(cdb) > 2 and cdb[2] == 0xB4 and data_out == bytes(9)
        ]
        self.assertGreaterEqual(len(b4_off_indices), 2)
        last_b4_off = b4_off_indices[-1]
        tail_ops = [op for op, _, _ in t.cdbs[last_b4_off:]]
        self.assertIn(0xC1, tail_ops)
        self.assertIn(0x00, tail_ops)
        self.assertIn(0x17, tail_ops)
        self.assertLess(tail_ops.index(0xC1), tail_ops.index(0x00))
        self.assertLess(tail_ops.index(0x00), tail_ops.index(0x17))

    def test_ls4000_overlapped_cancel_and_recover(self) -> None:
        import ctypes
        from unittest.mock import patch

        class _FakeKernel32:
            def __init__(self) -> None:
                self.create_calls: list[tuple[str, int, int]] = []
                self.closed_handles: list[int] = []
                self.cancel_calls: list[int] = []
                self.ioctl_calls: list[tuple[int, int, bool]] = []
                self._next_handle = 100
                self._next_event = 900
                self._last_error = 0
                self.fail_cmd_with_995 = False
                self.pending_once = True
                self._pending_in_buf = None

            def CreateFileW(self, path, access, share, sec, disp, flags, tmpl):
                self.create_calls.append((path, share, flags))
                self._next_handle += 1
                return self._next_handle

            def CloseHandle(self, h):
                val = int(h.value) if hasattr(h, "value") else int(h)
                self.closed_handles.append(val)
                return 1

            def CreateEventW(self, sec, manual_reset, initial_state, name):
                self._next_event += 1
                return self._next_event

            def CancelIoEx(self, handle, lp_overlapped):
                val = int(handle.value) if hasattr(handle, "value") else int(handle)
                self.cancel_calls.append(val)
                return 1

            def DeviceIoControl(self, handle, ioctl, in_buf, in_size, out_buf, out_size, ret_ptr, ov_ptr):
                val = int(handle.value) if hasattr(handle, "value") else int(handle)
                self.ioctl_calls.append((val, int(ioctl), ov_ptr is not None))
                if int(ioctl) == IOCTL_SCSISCAN_SET_TIMEOUT:
                    return 1
                if int(ioctl) == IOCTL_SCSISCAN_CMD:
                    if ov_ptr is not None and self.pending_once:
                        self.pending_once = False
                        self._pending_in_buf = in_buf
                        self._last_error = ERROR_IO_PENDING
                        return 0
                    if self.fail_cmd_with_995:
                        self._last_error = ERROR_OPERATION_ABORTED
                        return 0
                    from coolscan.scsi_transport import _SCSISCAN_CMD
                    cmd = ctypes.cast(in_buf, ctypes.POINTER(_SCSISCAN_CMD)).contents
                    cmd.pSrbStatus[0] = SRB_STATUS_SUCCESS
                    return 1
                return 1

            def GetOverlappedResult(self, handle, ov_ptr, ret_ptr, wait):
                if self.fail_cmd_with_995:
                    self._last_error = ERROR_OPERATION_ABORTED
                    return 0
                if self._pending_in_buf is not None:
                    from coolscan.scsi_transport import _SCSISCAN_CMD
                    cmd = ctypes.cast(self._pending_in_buf, ctypes.POINTER(_SCSISCAN_CMD)).contents
                    cmd.pSrbStatus[0] = SRB_STATUS_SUCCESS
                    self._pending_in_buf = None
                return 1

        fake_k32 = _FakeKernel32()
        summary = DeviceSummary(
            device_path=r"\\.\Scanner0",
            bus_type="firewire",
            model_name="Coolscan 4000 ED (LS-4000)",
            product_code="LS-4000",
        )
        tr = ScsiScanTransport(device_path=r"\\.\Scanner0")
        tr._k32 = fake_k32
        with (
            patch.object(ScsiScanTransport, "discover", return_value=[summary]),
            patch("coolscan.scsi_transport.ctypes.get_last_error", side_effect=lambda: fake_k32._last_error),
        ):
            tr.open()
            self.assertTrue(tr.is_open)
            self.assertEqual(fake_k32.create_calls[-1][2], FILE_FLAG_OVERLAPPED)
            self.assertTrue(any(c[1] == IOCTL_SCSISCAN_SET_TIMEOUT and c[2] for c in fake_k32.ioctl_calls))

            # ERROR_IO_PENDING -> GetOverlappedResult completes cleanly
            _, sense_ok = tr.execute_cdb(bytes(6), direction=ScannerTransport.DIR_NONE)
            self.assertTrue(sense_ok.is_ok)
            self.assertFalse(tr.needs_recovery)

            # ERROR_OPERATION_ABORTED (995) -> ScsiTransportError(aborted=True) and needs_recovery=True
            fake_k32.fail_cmd_with_995 = True
            fake_k32.pending_once = True
            with self.assertRaises(ScsiTransportError) as ctx:
                tr.execute_cdb(bytes(6), direction=ScannerTransport.DIR_NONE)
            self.assertTrue(ctx.exception.is_aborted)
            self.assertFalse(ctx.exception.is_disconnected)
            self.assertEqual(ctx.exception.winerror, ERROR_OPERATION_ABORTED)
            self.assertTrue(tr.needs_recovery)

            # recover() cancels, closes, reopens OVERLAPPED, resets timeouts, clears needs_recovery
            fake_k32.fail_cmd_with_995 = False
            prev_opens = len(fake_k32.create_calls)
            tr.recover()
            self.assertFalse(tr.needs_recovery)
            self.assertTrue(tr.is_open)
            self.assertGreaterEqual(len(fake_k32.cancel_calls), 1)
            self.assertEqual(len(fake_k32.create_calls), prev_opens + 1)
            self.assertEqual(fake_k32.create_calls[-1][2], FILE_FLAG_OVERLAPPED)

        # High-level CoolscanScanner abort/recover across both LS-4000 and LS-50
        class _AbortInjectMock(_MockCoolscanTransport):
            def __init__(self, product: str) -> None:
                super().__init__(product=product, bcd_device=0x0110)
                self.abort_on_op: Optional[int] = None
                self.inject_seq_err_op: Optional[int] = None
                self.needs_recovery: bool = False
                self.recover_calls: int = 0
                self._rd_hits = 0

            def recover(self) -> None:
                self.recover_calls += 1
                self.needs_recovery = False

            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
            ) -> tuple[bytes, SenseInfo]:
                op = cdb[0]
                if self.inject_seq_err_op is not None and op == self.inject_seq_err_op:
                    self.inject_seq_err_op = None
                    self.cdbs.append((op, cdb, data_out))
                    return b"", decode_sense(b"\x05\x05\x2C\x00")
                if self.abort_on_op is not None and op == self.abort_on_op:
                    if op != 0x28 or self._rd_hits >= 1:
                        self.abort_on_op = None
                        self.needs_recovery = True
                        raise ScsiTransportError("Injected WinError 995", winerror=995, aborted=True)
                    self._rd_hits += 1
                if op == 0x28 and self._active_windows.get(1, {}).get("scan_kind") == 0x02:
                    self.cdbs.append((op, cdb, data_out))
                    cont_lw = 96
                    n_lines = max(1, alloc_len // (cont_lw * 6))
                    raw = np.full((n_lines, 3, cont_lw), 12000, dtype=">u2").tobytes()
                    return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()
                return super().execute_cdb(cdb, direction=direction, data_out=data_out, alloc_len=alloc_len)

        for product in ("LS-4000 ED", "LS-50 ED"):
            tm = _AbortInjectMock(product=product)
            sc = CoolscanScanner(transport=tm)

            # 1) Cancel via WinError 995 mid-scan_window -> InterruptedError + recover + abort(0xC0)
            tm.abort_on_op = 0x28
            with self.assertRaises(InterruptedError):
                sc.scan_window(0.0, 2.5, 25.06, 20.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertGreaterEqual(tm.recover_calls, 1)
            self.assertGreaterEqual(tm.abort_calls, 1)
            self.assertFalse(tm.needs_recovery)

            # Subsequent scan recovers even if 0x05/2C/00 lingers on MODE SELECT
            tm.inject_seq_err_op = 0x15
            res_after = sc.scan_window(0.0, 2.5, 25.06, 20.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertGreater(res_after.height_px, 0)

            # 2) Cancel via WinError 995 mid-panorama -> InterruptedError + recover + cleanup
            tm.abort_on_op = 0x28
            tm._rd_hits = 0
            with self.assertRaises(InterruptedError):
                sc.scan_window(0.0, 2.5, 25.06, 65.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertFalse(tm.needs_recovery)

            # 3) Cancel via WinError 995 mid-97-DPI overview -> InterruptedError + recover + B4(0) cleanup
            tm.abort_on_op = 0x28
            tm._rd_hits = 0
            prev_rec = tm.recover_calls
            with self.assertRaises(InterruptedError):
                sc.scan_strip_overview()
            self.assertGreater(tm.recover_calls, prev_rec)
            self.assertFalse(tm.needs_recovery)
            res_ov = sc.scan_strip_overview()
            self.assertEqual(res_ov.dpi, 97)

            # 4) Cancel via WinError 995 in autofocus, measure_auto_exposure, eject_film
            for abort_op, fn in (
                (0xC1, lambda: sc.autofocus(12.0, 20.0)),
                (0x1B, lambda: sc.measure_auto_exposure(0, 0, 1000, 1000, 400)),
                (0xC1, lambda: sc.eject_film()),
            ):
                tm.abort_on_op = abort_op
                with self.assertRaises(InterruptedError):
                    fn()
                self.assertFalse(tm.needs_recovery)

        # Multisampling uint32 path in single-tile scan_window (LS-4000)
        tm_ms = _AbortInjectMock(product="LS-4000 ED")
        sc_ms = CoolscanScanner(transport=tm_ms)
        res_ms2 = sc_ms.scan_window(0.0, 2.5, 25.06, 20.0, dpi=400, include_ir=True, multisampling=2, skip_ae=True)
        self.assertEqual(res_ms2.multisampling, 2)
        self.assertEqual(res_ms2.rgb.dtype, np.uint16)
        self.assertIsNotNone(res_ms2.ir)
        self.assertEqual(res_ms2.ir.dtype, np.uint16)

    def test_qsettings_ls4000_y_offset_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "legacy_settings.ini")
            legacy = QSettings(ini_path, QSettings.IniFormat)
            legacy.setValue("strip/y_offset_LS-4000", -1.50)
            legacy.setValue("strip/y_offset_LS-50", 1.85)
            legacy.sync()

            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertAlmostEqual(
                    win._saved_y_offsets["LS-4000"],
                    float(CoolscanScanner.LS4000_Y_OFFSET_MM),
                    places=2,
                )
                self.assertAlmostEqual(win._saved_y_offsets["LS-50"], 1.85, places=2)
                self.assertNotIn("schema_version", win._saved_y_offsets)

                check_s = QSettings(ini_path, QSettings.IniFormat)
                self.assertEqual(check_s.value("strip/y_offset_schema_version", type=int), 2)
                self.assertAlmostEqual(
                    float(check_s.value("strip/y_offset_LS-4000", type=float)),
                    float(CoolscanScanner.LS4000_Y_OFFSET_MM),
                    places=2,
                )

                # User custom value after migration must be preserved across reloads
                win._saved_y_offsets["LS-4000"] = 4.25
                win._save_settings()
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertAlmostEqual(win2._saved_y_offsets["LS-4000"], 4.25, places=2)
                self.assertAlmostEqual(win2._saved_y_offsets["LS-50"], 1.85, places=2)
            finally:
                win2._export_worker.stop()
                win2._export_worker.wait(5000)
                win2._preview_worker.stop()
                win2._preview_worker.wait(5000)
                win2.close()

    def test_overview_leading_edge_prepend_ls4000_and_ls50(self) -> None:
        from coolscan.scanner import prepend_leading_edge_to_overview

        # 1) Pure function accuracy + tone/brightness match + blank leader skip
        ov_h_mm = 190.0
        probe_h_mm = 22.0
        w_ov = 96
        h_ov = 712
        mm_per_px = ov_h_mm / h_ov
        probe_h_px = int(round(probe_h_mm / (25.4 / 200.0)))
        probe_w_px = 196

        yp = np.linspace(0.0, probe_h_mm, probe_h_px, dtype=np.float32)[:, None]
        xp = np.linspace(0.0, 25.0, probe_w_px, dtype=np.float32)[None, :]
        tex_p = 0.45 + 0.25 * np.sin(yp * 0.85 + 0.04 * yp * yp) * np.cos(xp * 0.42) + 0.14 * np.sin((yp + xp) * 0.55)
        probe_u16 = np.clip(np.stack([tex_p * 1.12, tex_p * 0.92, tex_p * 0.85], axis=-1) * 42000.0 + 4000.0, 0, 65535).astype(np.uint16)

        lead_true_mm = 5.2
        yo = np.linspace(lead_true_mm, lead_true_mm + ov_h_mm, h_ov, dtype=np.float32)[:, None]
        xo = np.linspace(0.0, 25.0, w_ov, dtype=np.float32)[None, :]
        tex_o = 0.45 + 0.25 * np.sin(yo * 0.85 + 0.04 * yo * yo) * np.cos(xo * 0.42) + 0.14 * np.sin((yo + xo) * 0.55)
        ov_u8 = np.clip(np.stack([tex_o, tex_o, tex_o], axis=-1) * 210.0 + 15.0, 0, 255).astype(np.uint8)

        merged, prepended_mm, measured_off, conf = prepend_leading_edge_to_overview(
            overview_rgb=ov_u8,
            overview_h_mm=ov_h_mm,
            probe_rgb=probe_u16,
            probe_h_mm=probe_h_mm,
            y_scale=1.0,
        )
        self.assertIsNotNone(merged)
        assert merged is not None
        self.assertGreater(conf, 0.90)
        self.assertAlmostEqual(prepended_mm, lead_true_mm, delta=0.45)
        self.assertIsNotNone(measured_off)
        self.assertAlmostEqual(float(measured_off), lead_true_mm, delta=0.45)
        self.assertEqual(merged.shape[1:], ov_u8.shape[1:])
        self.assertGreater(merged.shape[0], ov_u8.shape[0])

        # Blank leader must safely skip without merging
        blank_ov = np.full_like(ov_u8, 200)
        m_b, p_b, off_b, _ = prepend_leading_edge_to_overview(blank_ov, ov_h_mm, probe_u16, probe_h_mm)
        self.assertIsNone(m_b)
        self.assertEqual(p_b, 0.0)
        self.assertIsNone(off_b)

        # 2) Mocked hardware E2E for both LS-4000 (lead=5.0mm) and LS-50 (lead=2.5mm)
        class _LeadMockTransport(_MockCoolscanTransport):
            def __init__(self, product: str, overview_start_mm: float) -> None:
                super().__init__(product=product, bcd_device=0x0110)
                self._overview_start_mm = float(overview_start_mm)

            def _pattern(self, phys_y_mud: np.ndarray, phys_x_mud: np.ndarray) -> np.ndarray:
                ym = phys_y_mud * (25.4 / 4000.0)
                xm = phys_x_mud * (25.4 / 4000.0)
                return (
                    0.45
                    + 0.28 * np.sin(ym * 0.72 + 0.025 * ym * ym) * np.cos(xm * 0.35)
                    + 0.14 * np.cos((ym - xm) * 0.50)
                )

            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
            ) -> tuple[bytes, SenseInfo]:
                op = cdb[0]
                if op == 0x28:
                    w1 = self._active_windows.get(1, {})
                    if w1.get("scan_kind") == 0x02:
                        self.cdbs.append((op, cdb, data_out))
                        start_mud = self._overview_start_mm * 4000.0 / 25.4
                        if self._is_ls50:
                            line_bytes = 1024
                            n_lines = max(1, alloc_len // line_bytes)
                            pitch_mud = 4000.0 / 97.0
                            ys = (start_mud + (self._read_cursor_y + np.arange(n_lines)) * pitch_mud).astype(np.float32)[:, None]
                            # _decode_ved_overview_data extracts [6:6+96*3*2] -> (n,3,96) -> [:, -3::-1, :]
                            valid_w = 96
                            xs = np.linspace(0.0, 3946.0, valid_w, dtype=np.float32)[None, :]
                            vals = np.clip(self._pattern(ys, xs) * 12000.0, 400, 15000).astype(">u2")
                            rgb16 = np.zeros((n_lines, 3, valid_w), dtype=">u2")
                            for c in range(3):
                                rgb16[:, c, :] = vals
                            blocks = np.zeros((n_lines, line_bytes), dtype=np.uint8)
                            blocks[:, 6 : 6 + valid_w * 3 * 2] = np.frombuffer(rgb16.tobytes(), dtype=np.uint8).reshape(n_lines, valid_w * 3 * 2)
                            self._read_cursor_y += n_lines
                            raw = blocks.tobytes()
                            return raw[:alloc_len], _ok_sense()
                        else:
                            cont_lw = 96
                            line_bytes = cont_lw * 3 * 2
                            n_lines = max(1, alloc_len // line_bytes)
                            pitch_mud = 42.0
                            ys = (start_mud + (self._read_cursor_y + np.arange(n_lines)) * pitch_mud).astype(np.float32)[:, None]
                            xs = np.linspace(0.0, 3946.0, cont_lw, dtype=np.float32)[None, :]
                            vals = np.clip(self._pattern(ys, xs) * 12000.0, 400, 15000).astype(">u2")
                            block = np.zeros((n_lines, 3, cont_lw), dtype=">u2")
                            for c in range(3):
                                block[:, c, :] = vals
                            self._read_cursor_y += n_lines
                            raw = block.tobytes()
                            return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()

                    # scan_kind == 0x01: share exact same physical pattern function
                    pitch = max(1, 4000 // max(100, int(w1.get("x_res", 400))))
                    lw = max(2, int(w1.get("w_mud", 4000)) // pitch)
                    lh = max(2, int(w1.get("h_mud", 4000)) // pitch)
                    y_off = int(w1.get("y_off", 0))
                    bpp = int(w1.get("bpp", 14))
                    n_colors = max(1, len(self._last_scan_windows))
                    bytes_per_px = 2 if bpp > 8 else 1
                    line_bytes = n_colors * lw * bytes_per_px
                    n_lines = max(1, min(lh - self._read_cursor_y, alloc_len // max(1, line_bytes)))
                    phys_y_off = float(y_off) / 1.0195 if self._is_ls50 else float(y_off)
                    ys = (phys_y_off + (self._read_cursor_y + np.arange(n_lines)) * pitch).astype(np.float32)[:, None]
                    xs = np.linspace(0.0, 3946.0, lw, dtype=np.float32)[None, :]
                    vals = np.clip(self._pattern(ys, xs) * (12000.0 if bytes_per_px == 2 else 220.0), 400 if bytes_per_px == 2 else 10, 15000 if bytes_per_px == 2 else 245)
                    self._read_cursor_y += n_lines
                    if bytes_per_px == 2:
                        vals_q = vals.astype(">u2")
                        block = np.zeros((n_colors, n_lines, lw) if self._is_ls50 else (n_lines, n_colors, lw), dtype=">u2")
                        for c in range(n_colors):
                            if self._is_ls50:
                                block[c] = vals_q
                            else:
                                block[:, c, :] = vals_q
                    else:
                        vals_q = vals.astype(np.uint8)
                        block = np.zeros((n_colors, n_lines, lw) if self._is_ls50 else (n_lines, n_colors, lw), dtype=np.uint8)
                        for c in range(n_colors):
                            if self._is_ls50:
                                block[c] = vals_q
                            else:
                                block[:, c, :] = vals_q
                    raw = block.tobytes()
                    return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()
                return super().execute_cdb(cdb, direction=direction, data_out=data_out, alloc_len=alloc_len)

        for product, true_lead_mm, y_scale in [("LS-4000 ED", 5.0, 1.0), ("LS-50 ED", 2.5, 1.0195)]:
            tm = _LeadMockTransport(product=product, overview_start_mm=true_lead_mm)
            sc = CoolscanScanner(transport=tm)
            default_off = sc.default_y_offset_mm()

            res_ov = sc.scan_strip_overview()
            self.assertGreater(res_ov.lead_prepended_mm, 0.5)
            self.assertAlmostEqual(res_ov.lead_prepended_mm, true_lead_mm, delta=0.55)
            # Leading-edge prepend must NOT overwrite user/default linear y_offset
            self.assertAlmostEqual(sc.get_y_offset_mm(), default_off, places=2)

            # calibrate_strip_y_offset accounts for overview_lead_mm and yields exact linear y_offset
            sw_before = len(tm.set_window_calls)
            cal_m, cal_c, cal_f = sc.calibrate_strip_y_offset(res_ov)
            self.assertGreater(len(tm.set_window_calls), sw_before)
            self.assertEqual(cal_f, 1)
            self.assertGreaterEqual(cal_c, 0.55)
            self.assertIsNotNone(cal_m)
            self.assertAlmostEqual(float(cal_m), true_lead_mm * y_scale, delta=0.55)
            self.assertAlmostEqual(sc.get_y_offset_mm(), float(cal_m), places=2)

            # Single frame at y=0.0 on merged overview must start right near hw_y=0mm
            res_f1 = sc.scan_window(0.0, 0.0, 25.06, 25.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertLess(res_f1.y_mm, 0.6)

            # Downstream frame at y=60.0 must map cleanly to physical 60.0mm
            res_f2 = sc.scan_window(0.0, 60.0, 25.06, 25.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertAlmostEqual(res_f2.y_mm / y_scale, 60.0, delta=0.6)

            # Panorama starting at y=0.0 must also anchor tile 0 near hw_y=0mm
            res_pano = sc.scan_window(0.0, 0.0, 25.06, 65.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertEqual(res_pano.tile_count, 2)
            self.assertLess(res_pano.y_mm, 0.6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
