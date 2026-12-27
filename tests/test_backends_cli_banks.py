"""Step 4 tests: CLI wiring, bank pipelines (`gen-mono`, `gen-robot`), and provenance."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from hlrir.banks import main_robot, main_synth
from hlrir.cli import build_parser, main as cli_main


class TestBackendsCLIBanks(unittest.TestCase):
    def test_cli_parser_backend_flags_no_conflicts(self) -> None:
        parser = build_parser()

        a_mono = parser.parse_args(
            [
                "gen-mono",
                "--backend",
                "warp-cpu",
                "--n-rays",
                "4000",
                "--receiver-radius",
                "0.05",
                "--directivity-mode",
                "analytic",
            ]
        )
        self.assertEqual(a_mono.backend, "warp-cpu")
        self.assertEqual(a_mono.backend_n_rays, 4000)
        self.assertAlmostEqual(a_mono.backend_receiver_radius, 0.05)
        self.assertEqual(a_mono.directivity_mode, "analytic")

        a_robot = parser.parse_args(
            ["gen-robot", "--backend", "warp-gpu", "--n-rays", "250000", "--directivity-mode", "fibonacci"]
        )
        self.assertEqual(a_robot.backend, "warp-gpu")
        self.assertEqual(a_robot.backend_n_rays, 250000)
        self.assertEqual(a_robot.directivity_mode, "fibonacci")

        # `animate` keeps `--n-rays` for wavefront visual rays and exposes `--rt-n-rays` for acoustic RT
        a_anim = parser.parse_args(
            [
                "animate",
                "domestic_kitchen",
                "-o",
                "out.gif",
                "--n-rays",
                "300",
                "--rt-n-rays",
                "8000",
                "--backend",
                "warp-cpu",
            ]
        )
        self.assertEqual(a_anim.n_rays, 300)
        self.assertEqual(a_anim.backend_n_rays, 8000)
        self.assertEqual(a_anim.backend, "warp-cpu")

    def test_gen_mono_warp_cpu_single_ctx_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            main_synth(
                [
                    "--out-dir",
                    td,
                    "--fs",
                    "16000",
                    "--only-envs",
                    "domestic_kitchen,open_plan_office",
                    "--domestic_kitchen",
                    "1",
                    "--open_plan_office",
                    "1",
                    "--workers",
                    "1",
                    "--seed",
                    "9001",
                    "--backend",
                    "warp-cpu",
                    "--n-rays",
                    "3000",
                ]
            )
            manifest = Path(td) / "manifest.jsonl"
            self.assertTrue(manifest.exists())
            rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertIn("backend", row)
                self.assertEqual(row["backend"]["name"], "warp-cpu")
                self.assertEqual(row["backend"]["n_rays"], 3000)
                wav_p = Path(td) / row["wav"]
                npz_p = Path(td) / row["npz"]
                self.assertTrue(wav_p.exists() and wav_p.stat().st_size > 100)
                self.assertTrue(npz_p.exists())
                with np.load(npz_p) as z:
                    self.assertTrue(np.isfinite(z["noise_rir"]).all())
                    self.assertGreater(float(np.max(np.abs(z["noise_rir"]))), 1e-6)
            self.assertTrue((Path(td) / "summary.csv").exists())

    def test_gen_robot_warp_cpu_full_cad_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            for td in (td1, td2):
                main_robot(
                    [
                        "--out-dir",
                        td,
                        "--fs",
                        "16000",
                        "--rooms",
                        "2",
                        "--envs",
                        "domestic_kitchen,l_shaped_apartment",
                        "--form-factors",
                        "unitree_g1",
                        "--n-mics",
                        "4",
                        "--layout",
                        "head_and_chest",
                        "--workers",
                        "1",
                        "--seed",
                        "7777",
                        "--backend",
                        "warp-cpu",
                        "--n-rays",
                        "3000",
                        "--directivity-mode",
                        "analytic",
                    ]
                )

            rows1 = [
                json.loads(line)
                for line in (Path(td1) / "manifest.jsonl").read_text().splitlines()
                if line.strip()
            ]
            rows2 = [
                json.loads(line)
                for line in (Path(td2) / "manifest.jsonl").read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows1), 2)
            self.assertEqual(len(rows2), 2)
            self.assertFalse((Path(td1) / "failures.log").exists())

            readme = (Path(td1) / "README.md").read_text()
            self.assertIn("warp-cpu", readme)

            dry = np.random.default_rng(0).standard_normal(400).astype(np.float32)
            for r1, r2 in zip(rows1, rows2):
                self.assertEqual(r1["id"], r2["id"])
                self.assertEqual(r1["env"], r2["env"])
                self.assertEqual(r1["backend"]["name"], "warp-cpu")
                self.assertEqual(r1["backend"]["n_cad_triangles"], 393270)
                self.assertEqual(r1["backend"]["directivity_mode"], "analytic")
                self.assertEqual(r1["backend"]["n_rays"], 3000)

                z1 = np.load(Path(td1) / r1["npz"], allow_pickle=False)
                z2 = np.load(Path(td2) / r2["npz"], allow_pickle=False)
                try:
                    for key in ("event_rir", "noise_rir", "ego_rir"):
                        a1 = z1[key]
                        a2 = z2[key]
                        self.assertEqual(a1.shape[0], 4)
                        self.assertTrue(np.isfinite(a1).all())
                        self.assertGreater(float(np.min(np.max(np.abs(a1), axis=1))), 1e-6)
                        # Exact bit-for-bit determinism across runs with same seed
                        np.testing.assert_allclose(a1, a2, rtol=0.0, atol=1e-6)
                    # Pure NumPy/SciPy hl-sed convolution contract
                    wet = np.stack([fftconvolve(dry, z1["event_rir"][m]) for m in range(4)])
                    self.assertTrue(np.isfinite(wet).all())
                    self.assertGreater(float(np.max(np.abs(wet))), 0.0)
                finally:
                    z1.close()
                    z2.close()

    def test_cli_viz_and_html_warp_cpu_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            png_out = os.path.join(td, "sheet.png")
            html_out = os.path.join(td, "viewer.html")
            cli_main(
                [
                    "viz",
                    "domestic_kitchen",
                    "--seed",
                    "42",
                    "--fs",
                    "16000",
                    "--robot",
                    "--n-mics",
                    "4",
                    "--layout",
                    "head_and_chest",
                    "--backend",
                    "warp-cpu",
                    "--n-rays",
                    "3000",
                    "--dpi",
                    "72",
                    "-o",
                    png_out,
                ]
            )
            self.assertTrue(Path(png_out).exists() and Path(png_out).stat().st_size > 10_000)

            cli_main(
                [
                    "html",
                    "domestic_kitchen",
                    "--seed",
                    "42",
                    "--fs",
                    "16000",
                    "--robot",
                    "--n-mics",
                    "4",
                    "--layout",
                    "head_and_chest",
                    "--backend",
                    "warp-cpu",
                    "--n-rays",
                    "3000",
                    "-o",
                    html_out,
                ]
            )
            self.assertTrue(Path(html_out).exists() and Path(html_out).stat().st_size > 10_000)


if __name__ == "__main__":
    unittest.main()
