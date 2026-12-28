"""Wave38 N3060 kit tests (no GL, no network): true one-command kit.

Auto-install spec selection, stdlib DISPLAY probe, single send-back
zip bundle, truthful pip/network recording, wrapper contract.
Synthetic inputs test logic only -- breadth-n3060 / A20-4 stay NO
without a real Celeron N3060/4GB/HD400 run.
"""
import hashlib
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from ashen_easy import n3060_kit as kit


class TestInstallSpec(unittest.TestCase):
    def test_311_312_exact_core_pins_plus_pillow_range(self):
        # Pillow: upstream Ashen child imports PIL; range, not the
        # Pillow==13 pin that has no 3.11/3.12 wheel guarantee
        for v in ((3, 11), (3, 12)):
            self.assertEqual(kit.install_spec(v),
                             ["numpy==1.26.4", "moderngl==5.13.0",
                              "glcontext==3.1.0", "Pillow>=10.4,<12"])

    def test_314_upstream_pins(self):
        self.assertEqual(kit.install_spec((3, 14))[0], "numpy==2.5.4")

    def test_313_ranges_and_old_python_empty(self):
        self.assertTrue(any(s.startswith("numpy>=")
                            for s in kit.install_spec((3, 13))))
        self.assertEqual(kit.install_spec((3, 10)), [])
        self.assertEqual(kit.install_spec((2, 7)), [])

    def test_pillow_always_present_for_upstream_leg(self):
        for v in ((3, 11), (3, 12), (3, 13), (3, 14), (3, 15)):
            self.assertTrue(any(s.startswith("Pillow")
                                for s in kit.install_spec(v)), v)


class TestDisplayProbe(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(kit.parse_display(":0"), (None, 0))
        self.assertEqual(kit.parse_display("unix:1.0"), (None, 1))
        self.assertEqual(kit.parse_display("myhost:10"),
                         ("myhost", 10))
        self.assertIsNone(kit.parse_display(""))
        self.assertIsNone(kit.parse_display("garbage"))
        self.assertIsNone(kit.parse_display(":abc"))

    def test_bogus_local_display_unreachable(self):
        self.assertIs(kit.display_reachable(":987"), False)

    def test_unset_display_unknown(self):
        self.assertIsNone(kit.display_reachable(""))


class TestBundle(unittest.TestCase):
    def test_failed_run_still_one_zip_with_checksums(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "n3060_proof.json").write_text('{"label": "X"}\n')
            (out / "n3060_summary.txt").write_text("FAIL\n")
            (out / "n3060_install.log").write_text("pip failed\n")
            (out / "n3060_run.log").write_text("run log\n")
            (out / "n3060_hero_1280x720.png").write_bytes(b"\x89PNG")
            (out / "_fork_hero.rgb").write_bytes(b"\x00" * 9)
            zip_path, members = kit.bundle_report(out)
            self.assertEqual(zip_path.name, "n3060_report.zip")
            with zipfile.ZipFile(zip_path) as zf:
                names = zf.namelist()
                sums = zf.read("SHA256SUMS.txt").decode()
                send = zf.read("SEND_THIS_FIRST.txt").decode()
            self.assertEqual(set(names), set(members))
            for name in ("n3060_proof.json", "n3060_summary.txt",
                         "n3060_install.log", "n3060_run.log",
                         "n3060_hero_1280x720.png"):
                self.assertIn(name, names)
            self.assertNotIn("n3060_report.zip", names)
            self.assertNotIn("_fork_hero.rgb", names)
            digest = hashlib.sha256(b'{"label": "X"}\n').hexdigest()
            self.assertIn(f"{digest}  n3060_proof.json", sums)
            self.assertIn("Send ONLY the n3060_report.zip", send)

    def test_bundle_empty_dir_still_produced(self):
        with tempfile.TemporaryDirectory() as td:
            zip_path, members = kit.bundle_report(Path(td) / "new")
            self.assertTrue(zip_path.is_file())
            self.assertIn("SEND_THIS_FIRST.txt", members)


class TestTruthfulInstallRecording(unittest.TestCase):
    def test_deps_report_reflects_wrapper_pip(self):
        env = {"N3060_PIP_ATTEMPTED": "1", "N3060_NETWORK_USED": "1"}
        with mock.patch.dict(os.environ, env):
            deps = kit.deps_report()
        self.assertTrue(deps["pip_attempted"])
        self.assertTrue(deps["network_used"])
        self.assertFalse(deps["offline"])
        self.assertEqual(deps["install_spec_core_only"],
                         kit.install_spec())

    def test_deps_report_offline_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in ("N3060_PIP_ATTEMPTED", "N3060_NETWORK_USED"):
                os.environ.pop(key, None)
            deps = kit.deps_report()
        self.assertFalse(deps["pip_attempted"])
        self.assertTrue(deps["offline"])

    def test_one_command_info_from_env(self):
        env = {"N3060_WRAPPER": "wave38",
               "N3060_INSTALL_METHOD": "venv",
               "N3060_INSTALL_LOG": "n3060_install.log"}
        with mock.patch.dict(os.environ, env):
            info = kit.one_command_info()
        self.assertTrue(info["wrapper_used"])
        self.assertEqual(info["install_method"], "venv")
        self.assertEqual(info["send_back_bundle"], "n3060_report.zip")


class TestWrapperContract(unittest.TestCase):
    """The shell wrapper is the one command; pin its contract so a
    future edit cannot silently drop auto-install or the zip."""

    @classmethod
    def setUpClass(cls):
        cls.sh = (kit.HERE / "run_n3060_kit.sh").read_text()

    def test_auto_install_routes_present(self):
        for marker in ("-m venv", "--only-binary=:all:",
                       "pip install --user",
                       "--break-system-packages",
                       "--print-install-spec", "--no-install",
                       "N3060_PIP_ATTEMPTED=1"):
            self.assertIn(marker, self.sh, marker)

    def test_no_sudo_and_bundle_always(self):
        self.assertNotIn("sudo ", self.sh.replace("no sudo", ""))
        self.assertIn("--make-bundle", self.sh)
        self.assertIn("trap interrupted", self.sh)

    def test_display_fallbacks_present(self):
        self.assertIn("--display-reachable", self.sh)
        self.assertIn("N3060_FORCE_XVFB", self.sh)
        self.assertIn("xvfb-run -a", self.sh)


if __name__ == "__main__":
    unittest.main()
