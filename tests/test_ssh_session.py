"""kjob run from an SSH login: no pod environment, and a home directory that is not the workspace."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kjob import core

ROOT = Path(__file__).resolve().parent.parent


class ApiAddressTests(unittest.TestCase):
    def load(self, env, token=True):
        with tempfile.TemporaryDirectory() as d:
            if token:
                (Path(d) / "token").write_text("t")
            seen = {}
            with mock.patch.object(core, "SA_DIR", Path(d)), mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(core.config, "load_incluster_config",
                                      side_effect=lambda: seen.update(os.environ)):
                core._load_config()
            return seen

    def test_ssh_login_without_the_pod_environment_still_finds_the_api_server(self):
        seen = self.load({"PATH": "/usr/bin"})
        self.assertEqual((seen["KUBERNETES_SERVICE_HOST"], seen["KUBERNETES_SERVICE_PORT"]),
                         ("kubernetes.default.svc", "443"))

    def test_the_pod_environment_is_used_unchanged_when_present(self):
        seen = self.load({"KUBERNETES_SERVICE_HOST": "10.96.0.1", "KUBERNETES_SERVICE_PORT": "6443"})
        self.assertEqual((seen["KUBERNETES_SERVICE_HOST"], seen["KUBERNETES_SERVICE_PORT"]), ("10.96.0.1", "6443"))

    def test_outside_a_notebook_nothing_is_invented(self):
        self.assertNotIn("KUBERNETES_SERVICE_HOST", self.load({"PATH": "/usr/bin"}, token=False))


class DataHomeTests(unittest.TestCase):
    def home(self, home_survives, workspace_survives, env=None):
        with tempfile.TemporaryDirectory() as d:
            home, work = Path(d) / "home", Path(d) / "work"
            home.mkdir(), work.mkdir()
            survives = {home: home_survives, work: workspace_survives}
            with mock.patch.object(core, "WORKSPACE", work), mock.patch.object(core.Path, "home", return_value=home), \
                    mock.patch.object(core, "_survives_restart", side_effect=lambda p: survives.get(p, False)), \
                    mock.patch.dict(os.environ, env or {}, clear=False):
                os.environ.pop("KJOB_HOME", None) if not env else None
                return core.data_home(), home, work

    def test_a_home_directory_on_a_volume_is_kept(self):          # Jupyter terminal: HOME is the workspace
        got, home, _ = self.home(True, True)
        self.assertEqual(got, home)

    def test_a_home_directory_inside_the_container_gives_way_to_the_workspace(self):   # SSH login on some images
        got, _, work = self.home(False, True)
        self.assertEqual(got, work)

    def test_without_a_workspace_the_home_directory_is_all_there_is(self):
        got, home, _ = self.home(False, False)
        self.assertEqual(got, home)

    def test_kjob_home_overrides_everything(self):
        got, _, _ = self.home(False, True, env={"KJOB_HOME": "/somewhere/else"})
        self.assertEqual(got, Path("/somewhere/else"))


class InstallerTests(unittest.TestCase):
    def test_installer_is_valid_posix_shell(self):
        self.assertEqual(subprocess.run(["sh", "-n", str(ROOT / "install.sh")]).returncode, 0)

    def test_installer_refuses_to_run_outside_a_notebook(self):
        if Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace").exists():
            self.skipTest("running inside a pod")
        p = subprocess.run(["sh", str(ROOT / "install.sh")], capture_output=True, text=True)
        self.assertEqual(p.returncode, 1)
        self.assertIn("not a Kubeflow Notebook", p.stderr)


if __name__ == "__main__":
    unittest.main()


class JobIdentityTests(unittest.TestCase):
    """Who a job runs as (report 2026-12-02: jobs from a root remote-desktop ran as root for a non-root user)."""
    def sc(self, **kw):
        return mock.Mock(**{"run_as_user": None, "run_as_group": None, "run_as_non_root": None, **kw})

    def test_the_notebooks_own_user_is_kept(self):
        self.assertEqual(core._job_identity(self.sc(run_as_user=1000, run_as_group=100), None, 0, 0),
                         {"run_as_user": 1000, "run_as_group": 100})
        self.assertEqual(core._job_identity(self.sc(run_as_user=1000), None, 2000, 2000), {"run_as_user": 1000})

    def test_a_pod_level_user_is_left_to_the_pod(self):
        self.assertEqual(core._job_identity(self.sc(), self.sc(run_as_user=1000), 2000, 2000), {})

    def test_root_session_on_a_root_image_stays_as_it_was(self):
        self.assertEqual(core._job_identity(self.sc(), self.sc(), 0, 0), {})
        self.assertEqual(core._job_identity(None, None, 0, 0), {})

    def test_another_login_on_a_root_image_submits_as_itself(self):
        self.assertEqual(core._job_identity(self.sc(), self.sc(), 1000, 1000), {"run_as_user": 1000, "run_as_group": 1000})
        self.assertEqual(core._job_identity(None, None, 1000, 1000), {"run_as_user": 1000, "run_as_group": 1000})


class CapturedOutputTests(unittest.TestCase):
    def test_progress_lines_carry_the_time_when_not_on_a_terminal(self):
        import io
        err = io.StringIO()                                 # StringIO.isatty() is False: captured
        with mock.patch("sys.stderr", err):
            core.status("kjob: train running on n1")
        self.assertRegex(err.getvalue(), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ kjob: train running on n1\n$")

    def test_progress_lines_are_plain_on_a_terminal(self):
        err = mock.Mock(isatty=lambda: True)
        with mock.patch("sys.stderr", err), mock.patch("builtins.print") as p:
            core.status("kjob: train running on n1")
        self.assertEqual(p.call_args[0][0], "kjob: train running on n1")

    def test_the_node_a_run_started_on_is_read_from_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "j.log"
            log.write_text("[kjob 2026-01-01T00:00:00Z] start j on node hs5800-4 run abc123\nhi\n"
                           "[kjob 2026-01-01T00:00:00Z] exit code 0 run abc123\n")
            run = core.log_runs(str(log))[0]
        self.assertEqual((run["node"], run["code"], run["id"]), ("hs5800-4", 0, "abc123"))
