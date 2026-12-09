"""Shared test helpers."""
from __future__ import annotations

import copy

from agent_audit.generated import DockerPythonRunner

IMAGE_ID = "sha256:" + "a" * 64


class InProcessRunner(DockerPythonRunner):
    """Runs the scripted demo's own tools in this process, so end-to-end tests need no Docker.

    Only for the trusted tool sources the tests and the demo backend write;
    generated tools from a model always run in the Docker sandbox.
    """

    def check_available(self):
        self.docker_path, self.image_id, self.docker_host = "docker", IMAGE_ID, "unix:///test.sock"
        return {"image": self.image, "image_id": self.image_id, "docker_host": self.docker_host}

    def run(self, spec, records, reference, params):
        spec = self.validate(spec)
        namespace = {}
        exec(spec["source"], namespace)
        result = namespace["analyze"](copy.deepcopy(records), copy.deepcopy(reference), dict(params))
        with self._lock:
            self.stats["executions"] += 1
        return result
