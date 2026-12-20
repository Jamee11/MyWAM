"""Regression checks against the actual pinned upstream clutter sampler."""
import ast
import inspect
import json
from pathlib import Path
import types

import pytest

from benchmarks.robotwin.scene_protocol import (
    FIXED_PROTOCOL, install_clutter_bounds_fix, install_scene_protocol,
    check_manifest_scene_protocol,
)

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / '.external/robotwin-official-20261018/RoboTwin/envs/_base_task.py'


def native_base(bias=(0.3, 0), fail=False):
    tree = ast.parse(NATIVE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Base_Task')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_cluttered_table')
    samples = []

    def rand():
        local = inspect.currentframe().f_back.f_locals
        samples.append({name: list(local[name]) for name in ('xlim', 'ylim', 'zlim')})
        if fail:
            raise RuntimeError('simulated scene initialization failure')
        return 0

    namespace = {'np': types.SimpleNamespace(random=types.SimpleNamespace(rand=rand))}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(NATIVE), 'exec'), namespace)
    base = type('Base', (), {'get_cluttered_table': namespace['get_cluttered_table']})
    env = base()
    env.table_xy_bias = list(bias)
    env.clean_background_rate = 1
    return base, env, samples


def test_upstream_defect_and_fixed_first_call_equivalence():
    _, legacy, old = native_base()
    legacy.get_cluttered_table()
    legacy.get_cluttered_table()
    assert old[0]['xlim'] == pytest.approx([-.29, .89])
    assert old[1]['xlim'] == pytest.approx([.01, 1.19])
    base, fixed, new = native_base()
    install_clutter_bounds_fix(base)
    for _ in range(150):
        fixed.get_cluttered_table()
    assert all(sample == old[0] for sample in new)


@pytest.mark.parametrize('bias', [(0, 0), (.3, 0), (0, -.2)])
def test_bounds_stay_local_across_expert_policy_and_candidate_seeds(bias):
    base, env, samples = native_base(bias)
    original = base.get_cluttered_table
    defaults = repr(original.__defaults__)
    install_clutter_bounds_fix(base)
    for _seed in (100049, 100050, 100049):
        env.get_cluttered_table()  # Expert setup.
        env.get_cluttered_table()  # Policy rebuild.
    assert all(s == samples[0] for s in samples)
    assert repr(original.__defaults__) == defaults


@pytest.mark.parametrize('positional', [False, True])
def test_explicit_bounds_are_not_modified(positional):
    base, env, samples = native_base()
    install_clutter_bounds_fix(base)
    x, y, z = [-1, 1], [-2, 2], [.8]
    if positional:
        env.get_cluttered_table(10, x, y, z)
    else:
        env.get_cluttered_table(xlim=x, ylim=y, zlim=z)
    assert (x, y, z) == ([-1, 1], [-2, 2], [.8])
    assert samples[0]['xlim'] == pytest.approx([-.7, 1.3])


def test_failed_setup_cannot_change_next_setup_bounds():
    base, env, samples = native_base(fail=True)
    install_clutter_bounds_fix(base)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='simulated'):
            env.get_cluttered_table()
    assert samples[0] == samples[1]


def test_installation_is_shared_and_idempotent():
    base, env, samples = native_base()
    first = install_clutter_bounds_fix(base)
    assert install_clutter_bounds_fix(base) is first
    child = type('PiperOrAloha', (base,), {})()
    child.table_xy_bias = [.3, 0]
    child.clean_background_rate = 1
    for e in (env, child, env):
        e.get_cluttered_table()
    assert samples[0] == samples[1] == samples[2]


@pytest.mark.parametrize('mode', ['fixed_v1', 'legacy'])
def test_entrypoint_installs_before_setup_and_records_protocol(tmp_path, monkeypatch, mode):
    base, env, samples = native_base()
    monkeypatch.setenv('ROBOTWIN_CLUTTER_BOUNDS_MODE', mode)
    module = types.SimpleNamespace(class_decorator=lambda task: env)
    install_scene_protocol(module, tmp_path)
    instance = module.class_decorator('put_bottles_dustbin')
    instance.get_cluttered_table()
    instance.get_cluttered_table()
    assert (samples[0] == samples[1]) == (mode == 'fixed_v1')
    evidence = json.loads((tmp_path / 'scene_protocol.json').read_text())
    assert evidence['protocol'] == (FIXED_PROTOCOL if mode == 'fixed_v1' else 'legacy_upstream')
    assert evidence['seed_filter_modified'] is False


def test_default_entrypoint_uses_fixed_protocol(tmp_path, monkeypatch):
    monkeypatch.delenv('ROBOTWIN_CLUTTER_BOUNDS_MODE', raising=False)
    base, env, samples = native_base()
    module = types.SimpleNamespace(class_decorator=lambda task: env)
    install_scene_protocol(module, tmp_path)
    module.class_decorator('dump_bin_bigbin')
    assert base.get_cluttered_table._openwam_scene_protocol == FIXED_PROTOCOL


def test_result_records_scene_version_without_relabelling_old_runs(tmp_path):
    from benchmarks.robotwin.standard_eval import validate_result
    assert validate_result('', tmp_path, 100, 1)['scene_protocol'] == 'legacy_or_unrecorded'
    (tmp_path / 'scene_protocol.json').write_text(json.dumps({'protocol': FIXED_PROTOCOL}))
    assert validate_result('', tmp_path, 100, 1)['scene_protocol'] == FIXED_PROTOCOL


@pytest.mark.parametrize('task', ['put_bottles_dustbin', 'dump_bin_bigbin'])
def test_affected_legacy_manifest_needs_rebuild(monkeypatch, task):
    monkeypatch.delenv('ROBOTWIN_CLUTTER_BOUNDS_MODE', raising=False)
    manifest = dict(task=task, mode='demo_randomized')
    with pytest.raises(ValueError, match='Rebuild'):
        check_manifest_scene_protocol(manifest)
    check_manifest_scene_protocol(dict(manifest, scene_protocol=FIXED_PROTOCOL))
    check_manifest_scene_protocol(dict(manifest, mode='demo_clean'))
    monkeypatch.setenv('ROBOTWIN_CLUTTER_BOUNDS_MODE', 'legacy')
    check_manifest_scene_protocol(manifest)


def test_unaffected_legacy_manifest_remains_compatible(monkeypatch):
    monkeypatch.delenv('ROBOTWIN_CLUTTER_BOUNDS_MODE', raising=False)
    check_manifest_scene_protocol(dict(task='click_bell', mode='demo_randomized'))


def test_actual_cache_key_versions_only_affected_scenes(monkeypatch):
    # Extract this pure function without importing the optional Labtasker service.
    source = ast.parse((ROOT / 'benchmarks/robotwin/labtasker_runtime.py').read_text())
    fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'manifest_cache_key')
    namespace = {'Any': object}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<actual-cache-key>', 'exec'), namespace)
    key = namespace['manifest_cache_key']
    monkeypatch.delenv('ROBOTWIN_CLUTTER_BOUNDS_MODE', raising=False)
    inputs = dict(task='put_bottles_dustbin', mode='demo_randomized')
    assert key(inputs)['scene_protocol'] == FIXED_PROTOCOL
    assert 'scene_protocol' not in key(dict(task='click_bell', mode='demo_randomized'))
    monkeypatch.setenv('ROBOTWIN_CLUTTER_BOUNDS_MODE', 'legacy')
    assert 'scene_protocol' not in key(inputs)
