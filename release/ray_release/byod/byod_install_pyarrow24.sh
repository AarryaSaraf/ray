#!/bin/bash
# Experiment only: PyArrow 24 in place of the image's 25.

set -exo pipefail

pip3 install --no-cache-dir "pyarrow==24.0.0"
