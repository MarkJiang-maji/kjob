"""One image, one version: the cluster workloads, the Dockerfile and pyproject must agree."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = ["deploy/cluster-status.yaml", "fair-scheduler/deploy/scheduler-deployment.yaml",
             "fair-scheduler/deploy/webhook.yaml", "gpu-reaper/deploy/base/resources.yaml"]


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


class ClusterImageTests(unittest.TestCase):
    def test_every_deployment_runs_the_release_image_of_this_version(self):
        version = re.search(r'^version = "([^"]+)"', read("pyproject.toml"), re.M).group(1)
        for path in MANIFESTS:
            with self.subTest(path=path):
                self.assertEqual(re.findall(r"^\s*image:\s*(\S+)", read(path), re.M),
                                 [f"markjiang10/kjob-cluster:{version}"])

    def test_nothing_is_downloaded_or_mounted_as_code_at_start(self):
        for path in MANIFESTS:
            with self.subTest(path=path):
                text = read(path)
                for forbidden in ("pip install", "archive/", "configMap: {name: fair-scheduler"):
                    self.assertNotIn(forbidden, text)

    def test_dockerfile_is_reproducible_and_copies_only_what_exists(self):
        text = read("Dockerfile")
        self.assertRegex(text, r"(?m)^FROM python:3\.12-slim@sha256:[0-9a-f]{64}$")
        self.assertRegex(text, r'"kubernetes==\d+\.\d+\.\d+"')
        self.assertRegex(text, r"(?m)^USER 65534:65534$")
        for src in re.findall(r"(?m)^COPY (\S+) ", text):
            self.assertTrue((ROOT / src).exists(), src)

    def test_commands_point_at_files_the_image_contains(self):
        text = read("Dockerfile")
        self.assertIn("COPY fair-scheduler/controller /app/scheduler", text)
        self.assertIn("COPY fair-scheduler/webhook /app/webhook", text)
        self.assertTrue((ROOT / "fair-scheduler/controller/scheduler.py").is_file())
        self.assertTrue((ROOT / "fair-scheduler/webhook/server.py").is_file())
        self.assertIn("COPY gpu-reaper/controller /app/gpu-reaper", text)
        self.assertTrue((ROOT / "gpu-reaper/controller/reaper.py").is_file())
        self.assertIn('command: ["python", "/app/gpu-reaper/reaper.py"]', read(MANIFESTS[3]))
        self.assertIn('command: ["python", "/app/scheduler/scheduler.py"]', read(MANIFESTS[1]))
        self.assertIn('command: ["python", "/app/webhook/server.py"]', read(MANIFESTS[2]))
        self.assertIn('command: ["python", "-m", "kjob", "publish-status", "--interval", "30"]', read(MANIFESTS[0]))


if __name__ == "__main__":
    unittest.main()
