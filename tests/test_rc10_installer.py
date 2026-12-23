"""rc.10 (Docker installer side): the time zone left unset on a scripted UTC host, the persistent firewall command, and
SearXNG without its Tor engines. The answer guards live in test_rc10_guardrails.py."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "StoneSage", "backend"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from lodestone import installer_grove as ig  # noqa: E402


class InstallerTimezone(unittest.TestCase):
    def setUp(self):
        from test_installer_docker import machine as docker_machine
        from lodestone import installer as inst
        self.inst, self.machine = inst, docker_machine

    def go(self, host_tz="", etc="", ask_text=None, *argv):
        self.tmp = tempfile.mkdtemp(prefix="rc10-tz-")          # a fresh folder: an existing .env is never overwritten
        self.addCleanup(shutil.rmtree, self.tmp, True)
        lines = []
        host = {"env": {"TZ": host_tz}, "read": lambda path: etc or None, "run": lambda argv_: None}
        code = self.inst.main(["--docker", "--out", self.tmp] + list(argv), detected=self.machine("none"), out=lines.append,
                              ask_text=ask_text, host=host)
        self.assertEqual(code, 0, lines)
        return open(os.path.join(self.tmp, ".env"), encoding="utf-8").read(), "\n".join(lines)

    def test_a_scripted_install_on_a_utc_host_leaves_tz_unset_and_says_why(self):
        env, text = self.go(etc="Etc/UTC")
        self.assertNotRegex(env, r"(?m)^TZ=")
        self.assertIn("# TZ=", env)
        self.assertIn("Assistant's own time zone", env)
        self.assertIn("left unset", text)
        self.assertIn("Home Assistant", text)
        compose = open(os.path.join(self.tmp, "docker-compose.yml"), encoding="utf-8").read()
        self.assertIn("TZ: ${TZ:-}", compose.replace('"', ""))                       # empty, not "UTC": nothing shadows Home Assistant's zone

    def test_a_host_with_a_real_zone_or_an_answer_or_a_flag_still_writes_it(self):
        self.assertIn("\nTZ=Europe/Paris\n", self.go(etc="Europe/Paris")[0])
        self.assertIn("\nTZ=Asia/Tokyo\n", self.go(etc="Etc/UTC", ask_text=lambda q, d: "Asia/Tokyo")[0])
        self.assertIn("\nTZ=UTC\n", self.go("", "", None, "--timezone", "UTC")[0])      # asked for UTC outright: kept



class FirewallPersistence(unittest.TestCase):
    def setUp(self):
        self.script = ig.firewall_script()

    def test_persist_installs_the_script_the_unit_and_enables_it(self):
        s = self.script
        self.assertIn('"${1:-}" = "--persist"', s)
        self.assertIn("DEST=/etc/grove/grove-firewall.sh", s)
        self.assertIn('cp "$0" "$DEST"', s)
        self.assertIn("/etc/systemd/system/grove-firewall.service <<'UNIT'", s)
        self.assertIn("systemctl daemon-reload", s)
        self.assertIn("systemctl enable --now grove-firewall.service", s)
        unit = ig.firewall_unit()
        self.assertIn(unit.rstrip("\n"), s)                          # the unit text inside the script is the real unit
        self.assertIn("ExecStart=/bin/sh /etc/grove/grove-firewall.sh\n", s)
        self.assertLess(s.index("--persist"), s.index("remove() {"), "persist is handled before any rule is touched")
        self.assertRegex(s, r"(?m)^UNIT$")

    @unittest.skipUnless(shutil.which("sh"), "sh is not installed")
    def test_it_parses_and_the_heredoc_yields_the_unit_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "grove-firewall.sh")
            with open(path, "w", newline="\n") as f:
                f.write(self.script)
            self.assertEqual(subprocess.run(["sh", "-n", path], capture_output=True, text=True).returncode, 0)
            body = self.script[self.script.index("<<'UNIT'\n") + 9:self.script.index("\nUNIT\n")]
            self.assertEqual(body + "\n", ig.firewall_unit())

    def test_the_installer_prints_one_persistent_command(self):
        from test_installer_grove import machine
        from lodestone import installer as inst
        out = []
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        self.assertEqual(inst.main(["--docker", "--out", tmp, "--with-garden", "--gpu", "cpu"], detected=machine(), out=out.append), 0)
        text = "\n".join(out)
        tail = text[text.rindex("Next, in this order:"):]
        self.assertRegex(tail, r"2\. apply it as root, and keep it across reboots:\s+sudo sh .*grove-firewall\.sh.* --persist")
        self.assertLess(tail.index("--persist"), tail.index("docker compose up"))
        self.assertIn("survive a reboot", tail)
        self.assertEqual(len([l for l in tail.splitlines() if l.strip()[:2] in ("1.", "2.", "3.")]), 3)
        compose = open(os.path.join(tmp, "docker-compose.yml"), encoding="utf-8").read()
        self.assertIn("sudo sh grove-firewall.sh --persist", compose)

    def test_a_yes_runs_the_persistent_form(self):
        from test_installer_grove import machine
        from lodestone import installer as inst
        ran_ = []
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, ig.FIREWALL_SCRIPT), "w") as f:
                f.write(self.script)
            out = []
            ok = inst.firewall_flow(inst.argparse.Namespace(apply_firewall=True), machine(), tmp, out.append, None,
                                    run=lambda argv, **k: ran_.append(argv) or 0, euid=0)
        self.assertTrue(ok)
        self.assertEqual(ran_[0][0], "sh")
        self.assertEqual(ran_[0][-1], "--persist")
        self.assertIn("come back after a reboot", "\n".join(out))



class SearxngNoise(unittest.TestCase):
    def test_the_tor_engines_are_disabled_in_the_rendered_settings(self):
        from test_installer_grove import stack
        files, _st, _keys = stack()
        settings = files[ig.SEARXNG_SETTINGS_PATH]
        self.assertIn("use_default_settings: true", settings)
        engines = re.findall(r"(?m)^  - name: (\w+)\n    disabled: true$", settings)
        self.assertEqual(sorted(engines), ["ahmia", "torch"])
        self.assertRegex(settings, r"(?m)^engines:$")
        try:
            import yaml
        except ImportError:
            return
        data = yaml.safe_load(settings)
        self.assertEqual({e["name"]: e["disabled"] for e in data["engines"]}, {"ahmia": True, "torch": True})
        self.assertEqual(data["search"]["formats"], ["html", "json"])


if __name__ == "__main__":
    unittest.main()
