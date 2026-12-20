"""Load an explicitly named frozen diagnostic suite without changing archive defaults."""
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_suite(directory=None):
    if directory is None:
        pointer = json.loads((ROOT/'configs/maniskill_eval_current.json').read_text())
        directory = ROOT/pointer['dataset']
    directory = Path(directory).resolve()
    raw = (directory/'plan.json').read_bytes()
    audit = json.loads((directory/'build_audit.json').read_text())
    if hashlib.sha256(raw).hexdigest() != audit['plan_sha256']:
        raise ValueError('Frozen evaluation plan changed after dataset construction')
    plan = json.loads(raw)
    if plan.get('dataset_role') != 'outcome_selected_diagnostic' or not plan.get('not_unbiased_benchmark'):
        raise ValueError('This entry explicitly requires a labelled diagnostic suite')
    plan['archive_root'] = str(directory)
    plan['frozen_plan_sha256'] = audit['plan_sha256']
    if len(plan['cases']) != 1600 or len({c['id'] for c in plan['cases']}) != 1600:
        raise ValueError('Expected 1600 unique frozen episodes')
    for case in plan['cases']:
        if not (directory/case['media']).is_file():
            raise FileNotFoundError(directory/case['media'])
    return plan


def register_suite(plan):
    from benchmarks.maniskill.archive_protocol import register_environments
    root = Path(plan['archive_root'])
    register_environments(root)
    registration = plan['environment_registration']
    path = root/registration['path']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != registration['sha256']:
        raise ValueError('Frozen scene implementation differs from recorded suite')
    import sys
    name = 'openwam_frozen_diagnostic_env_'+digest
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)

