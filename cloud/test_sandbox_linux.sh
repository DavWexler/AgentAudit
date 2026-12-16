#!/bin/bash
# Runs tests/test_sandbox.py inside a Linux container as root, which is how a vast.ai instance
# runs it: the nobody user and the memory limit are checked there (macOS enforces neither).
set -eu
A=$(cd "$(dirname "$0")/.." && pwd)
docker run --rm --network none -v "$A:/src:ro" python:3.12-slim sh -c \
  'mkdir /work && cd /src && tar cf - agent_audit tests examples | tar xf - -C /work && cd /work && python -m unittest tests.test_sandbox -v 2>&1'
