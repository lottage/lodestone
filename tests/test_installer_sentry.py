"""Offline tests for `python -m lodestone.installer --docker --with-sentry` (Hearth's wildlife & presence sentry as one more Compose
service): what is rendered, what is refused, what is never overwritten, and that no secret or house is written into the files."""

import os
import re
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "StoneSage", "backend"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from lodestone import installer as inst  # noqa: E402
from test_installer_docker import load_yaml, machine  # noqa: E402

TAG = "v0.1.0-rc.10"


def render(kind="amd2", **choices):
    base = {"stonesage": True, "tag": TAG, "build": True, "sentry": True, "vision": True}
    if kind == "cpu":
        base.update(gpu="cpu", profile="cpu")
    files, stack = inst.docker_files(machine(kind), dict(base, **choices))
    return files, stack, load_yaml(files["docker-compose.yml"])


class Rendering(unittest.TestCase):
    def test_service_runs_the_hearth_module_with_config_and_data(self):
        files, stack, comp = render()
        s = comp["services"]["sentry"]
        self.assertEqual(s["command"], ["python", "-m", "hearth.sentry"])
        self.assertEqual(s["restart"], "unless-stopped")
        self.assertEqual(s["environment"]["VISION_URL"], "http://vision:8004/v1")
        self.assertEqual(s["environment"]["SENTRY_CONFIG"], "/config/sentry.json")
        self.assertEqual(s["environment"]["SENTRY_DATA_DIR"], "/data/sentry")
        self.assertIn("./sentry.json:/config/sentry.json:ro", s["volumes"])
        self.assertIn("sentry-data:/data", s["volumes"])
        self.assertIn("sentry-data", comp["volumes"])
        self.assertEqual(s["depends_on"], {"vision": {"condition": "service_healthy"}})
        self.assertTrue(s["environment"]["COORDINATOR_URL"].startswith("http://coordinator:"))

    def test_same_image_as_the_cockpit_and_built_once(self):
        _f, _s, comp = render(build=True)
        sen, cockpit = comp["services"]["sentry"], comp["services"]["stonesage"]
        self.assertEqual(sen["image"], cockpit["image"])
        self.assertIn("hearth", sen["image"])
        self.assertNotIn("build", sen)
        self.assertEqual(sen["pull_policy"], "never")           # the cockpit's build makes the image; two builds of one name fail
        self.assertIn("build", cockpit)
        _f, _s, pulled = render(build=False)
        self.assertNotIn("pull_policy", pulled["services"]["sentry"])
        self.assertNotIn("build", pulled["services"]["sentry"])

    def test_the_token_comes_from_env_and_is_required(self):
        files, _s, comp = render()
        self.assertIn("${HASS_TOKEN:?", comp["services"]["sentry"]["environment"]["HASS_TOKEN"])
        for text in files.values():
            self.assertNotRegex(text, r"eyJ[A-Za-z0-9_-]{8,}\.")
        self.assertIn("HASS_TOKEN=\n", files[".env"])             # empty: yours to fill

    def test_without_the_flag_nothing_is_added(self):
        files, stack, comp = render(sentry=False)
        self.assertNotIn("sentry", comp["services"])
        self.assertNotIn("sentry-data", comp["volumes"])
        self.assertNotIn("sentry.json", files)
        self.assertIsNone(stack["sentry"])

    def test_needs_a_vision_model(self):
        with self.assertRaises(inst.InstallerError) as ctx:
            render("cpu")
        self.assertIn("--vision", str(ctx.exception))
        self.assertIn("--sentry-vision-url", str(ctx.exception))

    def test_an_existing_vision_endpoint_can_stand_in(self):
        files, stack, comp = render("cpu", sentry_vision_url="http://192.0.2.10:8080/v1")
        s = comp["services"]["sentry"]
        self.assertEqual(s["environment"]["VISION_URL"], "http://192.0.2.10:8080/v1")
        self.assertNotIn("depends_on", s)                          # nothing of ours to wait for
        self.assertFalse(stack["sentry"]["own_vision"])

    def test_bad_vision_urls_are_refused(self):
        for bad in ("ftp://x/y", "http://x y/", "http://host/${HOME}", "http://host/'x", "not a url", "http://"):
            with self.assertRaises(inst.InstallerError, msg=bad):
                render("cpu", sentry_vision_url=bad)

    def test_the_sentry_belongs_to_hearth(self):
        with self.assertRaises(inst.InstallerError):
            render(stonesage=False)

    def test_sentry_json_starts_with_no_cameras_and_no_house(self):
        files, _s, _c = render()
        text = files["sentry.json"]
        import json
        data = json.loads(text)
        self.assertEqual(data["cameras"], [])
        self.assertNotRegex(text, r"\b192\.168\.|\b10\.\d+\.\d+\.\d+")
        self.assertIn("--discover", data["_help"])

    def test_compose_explains_the_service(self):
        files, _s, _c = render()
        self.assertIn("wildlife & presence sentry", files["docker-compose.yml"])
        self.assertIn("frames", files["docker-compose.yml"])

    def test_lan_addresses_and_secrets_are_not_written(self):
        files, _s, _c = render()
        for name, text in files.items():
            self.assertNotRegex(text, r"\b192\.168\.\d+\.\d+", name)


class Writing(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="sentry-installer-")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def test_an_existing_sentry_json_is_never_overwritten(self):
        files, _s, _c = render()
        quiet = lambda *_a: None
        inst.write_docker_files(files, self.out, "20260101-000000", quiet)
        path = os.path.join(self.out, "sentry.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"cameras": [{"id": "camera.mine", "power": "mains"}]}')
        inst.write_docker_files(files, self.out, "20260101-000001", quiet)
        with open(path, encoding="utf-8") as f:
            self.assertIn("camera.mine", f.read())
        self.assertTrue(os.path.exists(path + ".new"))

    def test_command_line(self):
        lines = []
        code = inst.main(["--docker", "--with-sentry", "--sentry-vision-url", "http://192.0.2.10:8080/v1", "--gpu", "cpu", "--profile", "cpu",
                          "--out", self.out, "--no-garden", "--timezone", "UTC", "--no-build"],
                         detected=machine("cpu"), out=lines.append)
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "sentry.json")))
        self.assertTrue(any(l.startswith("Sentry: add your cameras") for l in lines))
        with open(os.path.join(self.out, "docker-compose.yml"), encoding="utf-8") as f:
            self.assertIn("hearth.sentry", f.read())

    def test_bare_metal_is_pointed_at_the_module(self):
        err = []
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            code = inst.main(["--with-sentry"], detected=machine("cpu"), out=err.append)
        self.assertEqual(code, 2)
        self.assertIn("hearth.sentry --print-unit", buf.getvalue())

    def test_missing_vision_exits_with_the_reason(self):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            code = inst.main(["--docker", "--with-sentry", "--gpu", "cpu", "--profile", "cpu", "--out", self.out, "--no-garden",
                              "--timezone", "UTC"], detected=machine("cpu"), out=lambda _l: None)
        self.assertEqual(code, 1)
        self.assertIn("vision", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
