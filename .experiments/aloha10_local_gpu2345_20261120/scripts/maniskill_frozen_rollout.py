"""Register the frozen scene extension, then use the existing native rollout unchanged."""
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.maniskill.frozen_suite import register_suite

if __name__ == '__main__':
    plan = json.loads(Path(sys.argv[sys.argv.index('--plan')+1]).read_text())
    register_suite(plan)
    runpy.run_module('benchmarks.maniskill.archive_eval', run_name='__main__')

