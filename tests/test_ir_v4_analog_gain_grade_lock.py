# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression & unit tests for IR v4 scratch restoration, slide linear grading,
hardware analog gain, LS-9000 overview dark-floor calibration, strip/cross-strip
grade & orientation locks, overview slide ICC parity, and IT8/eject hardening.
"""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from coolscan.analog_gain import (
    apply_analog_gain_to_exposures,
    snap_analog_gain_ev,
    suggest_analog_gain_ev,
)
from coolscan.grade_lock import ColorGradeSnapshot, OrientationSnapshot
from coolscan.gui.strip_canvas import FrameBox
from coolscan.it8_calibration import (
    D50_XYZ,
    IT8_GRAY_CELLS,
    BuiltinMatrixShaperGenerator,
    IT8PatchSet,
    IT8ReferenceData,
    build_builtin_output_icc,
    validate_icc_profile,
)
from coolscan.processing import (
    RenderParams,
    _compute_oriented_ridge_map,
    develop_film_frame,
    prepare_ir_analysis,
    restore_from_ir_analysis,
)
from coolscan.scanner import CoolscanScanner, ScanResult
from coolscan.sense_codes import decode_sense
from coolscan.simulator import SimulatedCoolscanScanner
from coolscan.spectral import adapt_locked_calibration_for_exposures
from coolscan.transport import DeviceSummary, TransportError

try:
    from PyQt5.QtCore import QSettings
    from PyQt5.QtWidgets import QApplication
    from coolscan.gui.main_window import CoolscanMainWindow

    _HAS_QT = True
except Exception:
    _HAS_QT = False

_QAPP = None
if _HAS_QT:
    _QAPP = QApplication.instance() or QApplication([])


def _make_clean_frame(
    w: int,
    h: int,
    base_rgb: tuple[int, int, int],
    base_ir: int,
) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.empty((h, w, 3), dtype=np.uint16)
    rgb[..., 0] = base_rgb[0]
    rgb[..., 1] = base_rgb[1]
    rgb[..., 2] = base_rgb[2]
    ir = np.full((h, w), base_ir, dtype=np.uint16)
    return rgb, ir


class TestIrV4ScratchRestoration(unittest.TestCase):
    def test_vertical_90deg_subtle_scratch_detected_and_restored(self) -> None:
        w, h = 160, 160
        base_rgb = (44000, 36000, 28000)
        rgb, ir = _make_clean_frame(w, h, base_rgb, 56000)

        # Subtle vertical (90 deg) scratch (~0.042 IR density drop, below point threshold at sens=0.65)
        ir[30:130, 79:81] = 50800
        rgb[30:130, 79:81] = (35000, 28500, 22000)

        analysis = prepare_ir_analysis(rgb, ir, dpi=4000, film_type="color_negative")
        self.assertIsNone(analysis["skip_reason"])
        self.assertEqual(analysis["meta"].get("ir_version"), "v4")

        pt_seed_thr = 0.1185 - 0.070 * 0.65
        max_pt = float(np.max(analysis["det_pt"][30:130, 79:81]))
        self.assertLess(max_pt, pt_seed_thr)

        cleaned, mask, _state = restore_from_ir_analysis(rgb, analysis, sensitivity=0.65, reconstruct_rgb=True)
        self.assertIsNotNone(mask)
        assert mask is not None

        hits = int(np.count_nonzero(mask[30:130, 79:81] > 0))
        self.assertGreaterEqual(hits, int(200 * 0.75))

        base_arr = np.array(base_rgb, dtype=np.int64)[None, None, :]
        err_before = int(np.sum(np.abs(rgb[30:130, 79:81].astype(np.int64) - base_arr)))
        err_after = int(np.sum(np.abs(cleaned[30:130, 79:81].astype(np.int64) - base_arr)))
        self.assertLess(err_after, err_before // 3)

        clean_pixels = mask == 0
        self.assertTrue(np.array_equal(cleaned[clean_pixels], rgb[clean_pixels]))

    def test_diagonal_45deg_subtle_scratch_detected_and_restored(self) -> None:
        w, h = 180, 180
        base_rgb = (44000, 36000, 28000)
        rgb, ir = _make_clean_frame(w, h, base_rgb, 56000)

        coords = []
        for t in range(40, 140):
            for dx in (0, 1):
                ir[t, t + dx] = 50800
                rgb[t, t + dx] = (35000, 28500, 22000)
                coords.append((t, t + dx))

        analysis = prepare_ir_analysis(rgb, ir, dpi=4000, film_type="color_negative")
        self.assertIsNone(analysis["skip_reason"])
        cleaned, mask, _state = restore_from_ir_analysis(rgb, analysis, sensitivity=0.65, reconstruct_rgb=True)
        self.assertIsNotNone(mask)
        assert mask is not None

        hits = sum(1 for y, x in coords if mask[y, x] > 0)
        self.assertGreaterEqual(hits, int(len(coords) * 0.70))
        clean_pixels = mask == 0
        self.assertTrue(np.array_equal(cleaned[clean_pixels], rgb[clean_pixels]))

    def test_refraction_halo_included_into_core_and_defect_masks(self) -> None:
        w, h = 180, 180
        base_rgb = (42000, 35000, 29000)
        rgb, ir = _make_clean_frame(w, h, base_rgb, 45000)

        # Horizontal scratch at y=90..91 (positive IR residual)
        ir[90:92, 45:135] = 39500
        rgb[90:92, 45:135] = (30000, 25000, 20000)
        # Bright refraction halo on flanking rows (negative IR residual < -0.020)
        halo_rows = [87, 88, 89, 92, 93, 94]
        for y in halo_rows:
            ir[y, 45:135] = 48900
            rgb[y, 45:135] = (52000, 45000, 37000)

        analysis = prepare_ir_analysis(rgb, ir, dpi=4000, film_type="slide_positive")
        self.assertIsNone(analysis["skip_reason"])
        cleaned, mask, state = restore_from_ir_analysis(rgb, analysis, sensitivity=0.65, reconstruct_rgb=True)
        self.assertIsNotNone(mask)
        core = state.get("core_mask")
        self.assertIsNotNone(core)
        assert mask is not None and core is not None

        outer_hits = int(np.count_nonzero((core[[87, 94], 45:135] > 0) & (mask[[87, 94], 45:135] > 0)))
        self.assertGreaterEqual(outer_hits, int(2 * 90 * 0.80))

        base_arr = np.array(base_rgb, dtype=np.int64)[None, None, :]
        err_before = int(np.sum(np.abs(rgb[halo_rows, 45:135].astype(np.int64) - base_arr)))
        err_after = int(np.sum(np.abs(cleaned[halo_rows, 45:135].astype(np.int64) - base_arr)))
        self.assertLess(err_after, err_before // 3)
        self.assertTrue(np.array_equal(cleaned[mask == 0], rgb[mask == 0]))

    def test_ds2_nonsquare_omnidirectional_ridge_detects_vertical_and_diagonal(self) -> None:
        h, w = 1000, 1040
        res_d = np.zeros((h, w), dtype=np.float32)
        valid = np.ones((h, w), dtype=bool)
        damp = np.ones((h, w), dtype=np.float32)

        res_d[200:600, 260:264] = 0.045
        for t in range(240):
            res_d[300 + t, 500 + t : 503 + t] = 0.045

        ridge, meta = _compute_oriented_ridge_map(res_d, valid, damp, dpi=4000)
        self.assertEqual(meta["ds"], 2)
        self.assertGreater(float(ridge[400, 261]), 0.025)
        self.assertGreater(float(ridge[420, 621]), 0.0144)
        self.assertLess(abs(float(ridge[100, 100])), 0.002)


class TestSlideLinearGradingAndAnalogGain(unittest.TestCase):
    def test_slide_linear_space_ev_and_cmyd_preserve_chromatic_ratios_it8_on_and_off(self) -> None:
        h, w = 24, 24
        raw = np.empty((h, w, 3), dtype=np.uint16)
        raw[..., 0] = int(round(0.22 * 65535.0))
        raw[..., 1] = int(round(0.14 * 65535.0))
        raw[..., 2] = int(round(0.09 * 65535.0))

        # 1. IT8 OFF (gamma 2.2): +1.0 EV scales linear light by 2.0x and matches cmy_d=-20
        p0 = RenderParams(film_type="slide_positive", slide_auto_levels=False, ir_dust_removal=False)
        p1 = RenderParams(film_type="slide_positive", slide_auto_levels=False, ir_dust_removal=False, exposure_ev=1.0)
        p_cmy = RenderParams(film_type="slide_positive", slide_auto_levels=False, ir_dust_removal=False, cmy_d=-20)
        d0 = develop_film_frame(raw, p0, output_16bit=True)
        d1 = develop_film_frame(raw, p1, output_16bit=True)
        d_cmy = develop_film_frame(raw, p_cmy, output_16bit=True)
        self.assertTrue(np.array_equal(d1, d_cmy))

        lin0 = (d0[12, 12].astype(np.float64) / 65535.0) ** 2.2
        lin1 = (d1[12, 12].astype(np.float64) / 65535.0) ** 2.2
        for c in range(3):
            self.assertAlmostEqual(lin1[c] / lin0[c], 2.0, delta=0.02)
        self.assertAlmostEqual(lin1[0] / lin1[1], lin0[0] / lin0[1], delta=0.01)
        self.assertAlmostEqual(lin1[1] / lin1[2], lin0[1] / lin0[2], delta=0.01)

        # 2. IT8 ON (sRGB Matrix+Shaper): +1.0 EV scales linear sRGB by 2.0x before sRGB EOTF
        with tempfile.TemporaryDirectory() as td:
            icc_path = Path(td) / "srgb_test.icc"
            icc_path.write_bytes(build_builtin_output_icc("sRGB"))
            pi0 = RenderParams(
                film_type="slide_positive",
                icc_profile_path=str(icc_path),
                icc_output_space="sRGB",
                ir_dust_removal=False,
            )
            pi1 = RenderParams(
                film_type="slide_positive",
                icc_profile_path=str(icc_path),
                icc_output_space="sRGB",
                ir_dust_removal=False,
                exposure_ev=1.0,
            )
            o0 = develop_film_frame(raw, pi0, output_16bit=True)
            o1 = develop_film_frame(raw, pi1, output_16bit=True)

            def _srgb_to_lin(u: int) -> float:
                v = float(u) / 65535.0
                return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

            sl0 = [_srgb_to_lin(int(o0[12, 12, c])) for c in range(3)]
            sl1 = [_srgb_to_lin(int(o1[12, 12, c])) for c in range(3)]
            for c in range(3):
                self.assertAlmostEqual(sl1[c] / sl0[c], 2.0, delta=0.03)
            self.assertAlmostEqual(sl1[0] / sl1[1], sl0[0] / sl0[1], delta=0.02)
            self.assertAlmostEqual(sl1[1] / sl1[2], sl0[1] / sl0[2], delta=0.02)

    def test_analog_gain_exposure_scaling_and_model_ceiling(self) -> None:
        slide = {1: 58566, 2: 53629, 3: 45359}
        plus1 = apply_analog_gain_to_exposures(slide, "LS-5000", 1.0)
        self.assertEqual(plus1, {1: 117132, 2: 107258, 3: 90718})

        high = {1: 200000, 2: 300000, 3: 400000}
        capped_5k = apply_analog_gain_to_exposures(high, "LS-5000", 2.0)
        self.assertEqual(capped_5k, {1: 300000, 2: 450000, 3: 600000})

        gained_9k = apply_analog_gain_to_exposures(high, "LS-9000", 2.0)
        self.assertEqual(gained_9k, {1: 800000, 2: 1200000, 3: 1600000})

        self.assertEqual(apply_analog_gain_to_exposures(slide, "LS-5000", 0.0), slide)
        self.assertEqual(apply_analog_gain_to_exposures(slide, "LS-5000", -1.0), slide)
        self.assertEqual(apply_analog_gain_to_exposures(slide, "LS-5000", float("nan")), slide)
        self.assertEqual(snap_analog_gain_ev(0.63), 0.75)

    def test_suggest_analog_gain_ev_and_slide_lock_adaptation(self) -> None:
        ov_h, ov_w = 60, 200
        raw_ov = np.zeros((ov_h, ov_w, 3), dtype=np.uint16)
        cut0_dn = int(round(0.40 * 65535.0))
        cut1_dn = int(round(0.80 * 65535.0))
        # Cut 0: x_col in [5, 95) with bright leak on outer 2px edge (excluded by 5% inset)
        raw_ov[:, 5:95] = (65000, 32500, 21666)
        raw_ov[2:58, 7:93] = (cut0_dn, cut0_dn // 2, cut0_dn // 3)
        # Cut 1: normal exposed
        raw_ov[:, 100:190] = cut1_dn

        frames = [
            FrameBox(index=1, y_mm=2.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
            FrameBox(index=2, y_mm=40.0, length_mm=36.0, x_mm=0.0, height_mm=24.0, enabled=True),
        ]
        sug0 = suggest_analog_gain_ev(raw_ov, 80.0, 24.0, frames, selected_frame_index=1, film_type="slide_positive")
        self.assertIsNotNone(sug0)
        assert sug0 is not None
        self.assertAlmostEqual(sug0.peak_norm, 0.40, delta=0.02)
        self.assertAlmostEqual(sug0.frame_suggested_ev, 1.0, delta=1e-6)
        self.assertEqual(sug0.strip_safe_ev, 0.0)
        self.assertIn("언더 슬라이드", sug0.reason_ko)

        frames[1].enabled = False
        sug0_batch = suggest_analog_gain_ev(raw_ov, 80.0, 24.0, frames, selected_frame_index=1, film_type="slide_positive")
        assert sug0_batch is not None
        self.assertAlmostEqual(sug0_batch.strip_safe_ev, 1.0, delta=1e-6)

        sug_neg = suggest_analog_gain_ev(raw_ov, 80.0, 24.0, frames, selected_frame_index=1, film_type="color_negative")
        assert sug_neg is not None
        self.assertIn("네거티브", sug_neg.reason_ko)

        # Slide pos_lo / pos_hi exposure adaptation & safety clamp
        base_exp = {1: 58566, 2: 53629, 3: 45359}
        gained_exp = {1: 117132, 2: 107258, 3: 90718}
        cal = {"film_type": "slide_positive", "pos_lo": 0.03, "pos_hi": 0.42}
        ad_cal, _ = adapt_locked_calibration_for_exposures(cal, None, base_exp, gained_exp)
        assert ad_cal is not None
        self.assertAlmostEqual(ad_cal["pos_lo"], 0.06, delta=1e-4)
        self.assertAlmostEqual(ad_cal["pos_hi"], 0.84, delta=1e-4)

        bright_cal = {"film_type": "slide_positive", "pos_lo": 0.55, "pos_hi": 0.90}
        cl_cal, _ = adapt_locked_calibration_for_exposures(bright_cal, None, base_exp, gained_exp)
        assert cl_cal is not None
        self.assertGreaterEqual(cl_cal["pos_hi"], cl_cal["pos_lo"] + 0.05 - 1e-6)
        self.assertLessEqual(cl_cal["pos_hi"], 1.0)

    def test_simulator_applies_analog_gain_ev(self) -> None:
        sim = SimulatedCoolscanScanner()
        r0 = sim.scan_window(0.0, 2.5, 24.0, 36.0, dpi=400, include_ir=False, analog_gain_ev=0.0)
        r1 = sim.scan_window(0.0, 2.5, 24.0, 36.0, dpi=400, include_ir=False, analog_gain_ev=1.0)
        self.assertEqual(r1.analog_gain_ev, 1.0)
        self.assertIsNotNone(r1.exposures)
        self.assertGreater(float(np.mean(r1.rgb)), float(np.mean(r0.rgb)) * 1.2)


class TestLs9000DarkFloorAndHardening(unittest.TestCase):
    def test_ls9000_overview_dark_floor_affine_and_flat_roi_fallback(self) -> None:
        ov_h, ov_w = 80, 40
        pr_h, pr_w = 20, 40
        dark = 80.0
        gain = 5.0
        ov_rgb = np.zeros((ov_h, ov_w, 3), dtype=np.uint16)
        pr_rgb = np.zeros((pr_h, pr_w, 3), dtype=np.uint16)

        for r in range(ov_h):
            for c in range(ov_w):
                true_sig = 0.0 if (r < 8 or r >= ov_h - 8) else (100.0 + (c / float(ov_w - 1)) * 25000.0)
                ov_dn = int(round(dark + true_sig / gain))
                ov_rgb[r, c] = (ov_dn, ov_dn, ov_dn)
                if 20 <= r < 40:
                    pr_dn = int(round(true_sig))
                    pr_rgb[r - 20, c] = (pr_dn, pr_dn, pr_dn)

        exp = {1: 277393, 2: 238481, 3: 206353}
        probe = {
            "rgb": pr_rgb,
            "exposures": dict(exp),
            "x_off_mud": 0,
            "w_mud": pr_w * 48,
            "y_off_mud": 20 * 48,
            "h_mud": pr_h * 48,
        }
        cal_ov, _out_exp, _gains = CoolscanScanner._calibrate_ls9000_overview_to_ref(
            ov_rgb, 0, 0, 48, 48, exp, exp, probe
        )
        self.assertLessEqual(int(cal_ov[2, 10, 0]), 15)
        self.assertAlmostEqual(float(cal_ov[30, ov_w - 1, 0]), 25100.0, delta=450.0)

        # Flat ROI fallback
        ov_flat = np.full((ov_h, ov_w, 3), 4100, dtype=np.uint16)
        ov_flat[:6, :] = 100
        ov_flat[-6:, :] = 100
        pr_flat = np.full((pr_h, pr_w, 3), 20000, dtype=np.uint16)
        probe_flat = dict(probe, rgb=pr_flat)
        cal_flat, _, _ = CoolscanScanner._calibrate_ls9000_overview_to_ref(
            ov_flat, 0, 0, 48, 48, exp, exp, probe_flat
        )
        self.assertLessEqual(int(cal_flat[2, 10, 0]), 110)
        self.assertAlmostEqual(float(cal_flat[30, 20, 0]), 20000.0, delta=300.0)

    def test_validate_icc_hybrid_v4_mab_falls_back_to_matrix_shaper_and_filters_nan_gray(self) -> None:
        # Build a valid Matrix+Shaper ICC and inject an unsupported v4 'mAB ' A2B0 tag
        base_icc = build_builtin_output_icc("sRGB")
        tag_count = struct.unpack_from(">I", base_icc, 128)[0]
        tags: list[tuple[bytes, bytes]] = []
        for i in range(tag_count):
            sig, off, sz = struct.unpack_from(">4sII", base_icc, 132 + i * 12)
            tags.append((sig, base_icc[off : off + sz]))
        fake_mab = b"mAB " + bytes(60)
        tags.append((b"A2B0", fake_mab))

        body = bytearray()
        table = bytearray(struct.pack(">I", len(tags)))
        base_off = 128 + 4 + 12 * len(tags)
        for sig, payload in tags:
            off = base_off + len(body)
            table += struct.pack(">4sII", sig, off, len(payload))
            body += payload
            if len(payload) % 4:
                body += bytes(4 - (len(payload) % 4))
        hdr = bytearray(base_icc[:128])
        struct.pack_into(">I", hdr, 0, 128 + len(table) + len(body))
        hybrid_icc = bytes(hdr) + bytes(table) + bytes(body)

        ok, msg = validate_icc_profile(hybrid_icc)
        self.assertTrue(ok, msg)
        self.assertIn("Matrix+Shaper", msg)

        # NaN gray patch filtering in BuiltinMatrixShaperGenerator.generate
        patches_rgb: dict[str, tuple[float, float, float]] = {}
        ref_xyz: dict[str, tuple[float, float, float]] = {}
        for g in range(IT8_GRAY_CELLS):
            t = max(0.01, (IT8_GRAY_CELLS - 1 - g) / float(IT8_GRAY_CELLS - 1))
            lin = t ** 2.2
            patches_rgb[f"GS{g}"] = (t, t, t)
            ref_xyz[f"GS{g}"] = (float(D50_XYZ[0] * lin), float(D50_XYZ[1] * lin), float(D50_XYZ[2] * lin))
        # Corrupt one gray patch with NaN
        patches_rgb["GS5"] = (float("nan"), 0.5, 0.5)
        for r_idx, row_ch in enumerate("ABCDEFGHIJKL"):
            for col in range(1, 23):
                pid = f"{row_ch}{col:02d}"
                rv = 0.1 + 0.8 * ((r_idx + 1) / 12.0)
                gv = 0.1 + 0.8 * (col / 22.0)
                bv = 0.1 + 0.8 * (((r_idx + col) % 12) / 11.0)
                patches_rgb[pid] = (rv, gv, bv)
                lin_r, lin_g, lin_b = rv ** 2.2, gv ** 2.2, bv ** 2.2
                ref_xyz[pid] = (
                    0.4361 * lin_r + 0.3851 * lin_g + 0.1431 * lin_b,
                    0.2225 * lin_r + 0.7169 * lin_g + 0.0606 * lin_b,
                    0.0139 * lin_r + 0.0971 * lin_g + 0.7141 * lin_b,
                )
        ps = IT8PatchSet(
            patches_rgb=patches_rgb,
            corners_xy=np.zeros((4, 2), dtype=np.float32),
            warped_preview_u8=np.zeros((10, 10, 3), dtype=np.uint8),
        )
        ref = IT8ReferenceData(
            target_id="NAN_TEST",
            originator="Test",
            created="2026-12-28",
            patches_xyz_d50=ref_xyz,
            patches_lab={},
        )
        res = BuiltinMatrixShaperGenerator().generate(ps, ref)
        self.assertTrue(np.isfinite(res.report.mean_de2000))
        self.assertLess(res.report.mean_de2000, 1.5)

    def test_eject_film_recovers_from_post_cancel_05_2c_and_transport_error(self) -> None:
        class _RecoveringTransport:
            def __init__(self) -> None:
                self.summary = DeviceSummary(
                    device_path="mock://ls5000",
                    model_name="LS-5000 ED",
                    product_code="LS-5000 ED",
                    bus_type="USB",
                )
                self.needs_recovery = True
                self.is_open = True
                self.open_count = 0
                self.close_count = 0
                self.recover_count = 0
                self.tur_calls = 0

            def open(self) -> DeviceSummary:
                self.open_count += 1
                self.is_open = True
                return self.summary

            def close(self) -> None:
                self.close_count += 1
                self.is_open = False

            def set_timeouts(self, read_s: float = 60, write_s: float = 30) -> None:
                pass

            def recover_pipe(self) -> None:
                self.recover_count += 1
                self.needs_recovery = False

        tr = _RecoveringTransport()
        sc = CoolscanScanner(tr)  # type: ignore[arg-type]
        ok_sense = decode_sense(bytes([0x70, 0x00, 0x00, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0x00, 0x00]))
        seq_err = decode_sense(bytes([0x70, 0x00, 0x05, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0x2C, 0x00]))
        abort_calls: list[bool] = []

        def _fake_settle(timeout_s: float = 15.0, cancel_event=None):
            tr.tur_calls += 1
            if tr.tur_calls in (1, 2):
                raise TransportError("stale post-cancel pipe error")
            if tr.tur_calls == 3:
                return seq_err, False
            return ok_sense, False

        sc.recover_pipe = tr.recover_pipe  # type: ignore[method-assign]

        sc._wait_eject_settle = _fake_settle  # type: ignore[method-assign]
        sc._cleanup_after_abort = lambda needs_transport_recover=False: abort_calls.append(bool(needs_transport_recover))  # type: ignore[method-assign]
        sc.reserve = lambda: ok_sense  # type: ignore[method-assign]
        sc.release = lambda: ok_sense  # type: ignore[method-assign]
        sc.vendor_write_e0 = lambda code, payload: ok_sense  # type: ignore[method-assign]
        sc.vendor_trigger_c1 = lambda: ok_sense  # type: ignore[method-assign]

        sc.eject_film()
        self.assertGreaterEqual(tr.recover_count, 3)
        self.assertGreaterEqual(tr.close_count, 1)
        self.assertGreaterEqual(tr.open_count, 2)
        self.assertEqual(abort_calls, [False])


class TestGradeOrientationLockAndGuiParity(unittest.TestCase):
    def test_grade_and_orientation_snapshots_preserve_orthogonal_fields(self) -> None:
        base = RenderParams(
            film_type="color_negative",
            rotation_deg=90,
            flip_horizontal=True,
            lab_look="noritsu",
            cmy_c=4,
            exposure_ev=0.5,
        )
        g_snap = ColorGradeSnapshot.from_params(base)
        other = RenderParams(film_type="color_negative", rotation_deg=270, flip_horizontal=False, lab_look="kodak")
        applied_g = g_snap.apply_to(other)
        self.assertEqual(applied_g.cmy_c, 4)
        self.assertAlmostEqual(applied_g.exposure_ev, 0.5)
        self.assertEqual(applied_g.rotation_deg, 270)
        self.assertFalse(applied_g.flip_horizontal)
        self.assertEqual(applied_g.lab_look, "kodak")

        o_snap = OrientationSnapshot.from_params(base)
        applied_o = o_snap.apply_to(other)
        self.assertEqual(applied_o.rotation_deg, 90)
        self.assertTrue(applied_o.flip_horizontal)
        self.assertEqual(applied_o.cmy_c, 0)
        self.assertEqual(applied_o.lab_look, "kodak")
        self.assertIn("좌우반전", o_snap.compact_summary())

    @unittest.skipUnless(_HAS_QT, "PyQt5 not available")
    def test_gui_grade_orient_cross_strip_lock_overview_slide_icc_and_width(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ini = Path(td) / "test_settings.ini"
            settings = QSettings(str(ini), QSettings.IniFormat)
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=settings,
            )
            try:
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                # 1. Cross-strip orientation & grade locks survive _clear_film_session_state()
                win._combo_rot.setCurrentIndex(win._combo_rot.findData(90))
                win._chk_flip.setChecked(True)
                win._cmy_c = 6
                win._chk_lock_orient.setChecked(True)
                win._chk_lock_grade.setChecked(True)
                self.assertIsNotNone(win._locked_orientation)
                self.assertIsNotNone(win._locked_grade)

                # Verify flip badge annotation propagated to StripCanvasWidget
                ann = win._strip_canvas._frame_annotations.get(1)
                self.assertIsNotNone(ann)
                assert ann is not None
                self.assertEqual(ann[0], 90)
                self.assertTrue(win._strip_canvas._frame_flips.get(1, False))

                # Clear session (simulate film eject) and simulate new strip arrival
                win._clear_film_session_state()
                self.assertIsNotNone(win._locked_orientation)
                self.assertIsNotNone(win._locked_grade)

                ov_rgb = np.full((60, 200, 3), 18000, dtype=np.uint16)
                fake_ov = ScanResult(
                    rgb=ov_rgb,
                    ir=None,
                    dpi=97,
                    bit_depth=16,
                    width_px=200,
                    height_px=60,
                    x_mm=0.0,
                    y_mm=0.0,
                    w_mm=25.06,
                    h_mm=228.0,
                )
                win._on_strip_ready(fake_ov)
                self.assertEqual(win._frame_params[1].rotation_deg, 90)
                self.assertTrue(win._frame_params[1].flip_horizontal)
                self.assertEqual(win._frame_params[1].cmy_c, 6)

                # 2. Overview Slide ICC parity: loading ICC updates _strip_base_disp_u8
                idx_slide = win._combo_film_type.findData("slide_positive")
                win._combo_film_type.setCurrentIndex(idx_slide)
                win._render_strip_overview()
                before_ov = win._strip_base_disp_u8.copy()
                icc_file = Path(td) / "slide_srgb.icc"
                icc_file.write_bytes(build_builtin_output_icc("sRGB"))
                win._set_icc_profile(str(icc_file), refresh=True)
                after_ov = win._strip_base_disp_u8.copy()
                self.assertIsNotNone(before_ov)
                self.assertIsNotNone(after_ov)
                # sRGB EOTF differs from raw gamma 2.2 at mid-dark linear DN (~18000/65535 = 0.275)
                self.assertFalse(np.array_equal(before_ov, after_ov))

                # 3. Analog gain UI selection & suggestion wiring
                self.assertGreater(win._combo_analog_gain.count(), 1)
                win._set_analog_gain_ev(0.75)
                self.assertAlmostEqual(win._current_analog_gain_ev(), 0.75)
                cfg = win._gather_scan_cfg()
                self.assertAlmostEqual(cfg["analog_gain_ev"], 0.75)
            finally:
                win._poll_timer.stop()
                win._preview_debounce_timer.stop()
                win._overview_overlay_timer.stop()
                for th in (win._worker, win._poll_worker):
                    if th is not None and th.isRunning():
                        th.cancel()
                        th.wait(3000)
                if win._preview_worker.isRunning():
                    win._preview_worker.stop()
                    win._preview_worker.wait(2000)
                if win._export_worker.isRunning():
                    win._export_worker.stop()
                    win._export_worker.wait(2000)
                win.close()
                if _QAPP is not None:
                    _QAPP.processEvents()


if __name__ == "__main__":
    unittest.main()
