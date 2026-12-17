"""The launcher's defaults are the paper's run (cloud/paper_run.json, recorded from its files)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "cloud", ROOT / "Ablations"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import arms as arms_module  # noqa: E402
import config  # noqa: E402
import launch  # noqa: E402

PAPER = json.loads((ROOT / "cloud" / "paper_run.json").read_text(encoding="utf-8"))


class PaperRunTest(unittest.TestCase):
    def test_default_jobs_are_the_paper_jobs(self):
        args = launch.parse(["run"])
        for name, paper in PAPER["datasets"].items():
            with self.subTest(dataset=name):
                self.assertEqual(launch.job_for(name, args, False, config.PAPER_GPUS[name]), paper["job"])

    def test_gpus_image_and_fingerprints(self):
        self.assertEqual(set(config.PAPER_GPUS), set(PAPER["datasets"]))
        for name, paper in PAPER["datasets"].items():
            self.assertEqual(config.PAPER_RECORDS_SHA256[name], paper["records_sha256"])
            self.assertTrue(config.IMAGE.endswith(":v" + paper["vllm_version"]))
            job = paper["job"]
            self.assertEqual(len(job["main_gpus"]) + 1, config.PAPER_GPUS[name])

    def test_model_snapshots_are_the_paper_snapshots(self):
        self.assertEqual(config.MODEL_REVISIONS, PAPER["model_revisions"])
        self.assertEqual(set(config.MODEL_REVISIONS), set(config.MODELS))

    def test_arms_are_the_paper_arms(self):
        chosen = sorted({arm.id for arm in arms_module.selected(include_optional=True)})
        self.assertEqual(chosen, PAPER["arms"])


if __name__ == "__main__":
    unittest.main()
