#!/usr/bin/env bash
# Editable per-allocation default; changing/stopping its training step does not end the sleep batch.
set -euo pipefail
exec bash /home/mingfeihangroup/xiaoming/projects/OpenWAM/scripts/cluster/launch_piper_clean_warm500_joint5.sh
