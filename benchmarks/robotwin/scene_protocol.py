"""Keep RoboTwin clutter sampling independent of earlier scene setups."""
from __future__ import annotations

import functools
import inspect
import json
import os
from pathlib import Path

FIXED_PROTOCOL = "clutter_bounds_fixed_v1"


def scene_protocol_name():
    mode = os.environ.get("ROBOTWIN_CLUTTER_BOUNDS_MODE", "fixed_v1")
    if mode not in ("fixed_v1", "legacy"):
        raise ValueError("ROBOTWIN_CLUTTER_BOUNDS_MODE must be fixed_v1 or legacy")
    return FIXED_PROTOCOL if mode == "fixed_v1" else "legacy_upstream"


def check_manifest_scene_protocol(manifest):
    """Old expert manifests for affected scenes require rebuilding, not relabelling."""
    affected = (manifest['task'] in ('put_bottles_dustbin', 'dump_bin_bigbin')
                and manifest['mode'].endswith('randomized'))
    recorded = manifest.get('scene_protocol', 'legacy_upstream')
    if affected and recorded != scene_protocol_name():
        raise ValueError('Rebuild the affected Randomized expert manifest with the current scene protocol')


def install_clutter_bounds_fix(base):
    """Copy bounds before upstream adds the table offset in place."""
    original = base.get_cluttered_table
    if getattr(original, "_openwam_scene_protocol", None) == FIXED_PROTOCOL:
        return original
    signature = inspect.signature(original)

    @functools.wraps(original)
    def fixed(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        for name in ("xlim", "ylim", "zlim"):
            bound.arguments[name] = list(bound.arguments[name])
        return original(*bound.args, **bound.kwargs)

    fixed._openwam_scene_protocol = FIXED_PROTOCOL
    base.get_cluttered_table = fixed
    return fixed


def install_scene_protocol(module, runtime_root):
    """Apply the fix before the first setup, and record the evaluation version.

    ``ROBOTWIN_CLUTTER_BOUNDS_MODE=legacy`` is for reproducing archived runs.
    It must be chosen in a fresh process, not changed between episodes.
    """
    protocol = scene_protocol_name()
    original = module.class_decorator

    @functools.wraps(original)
    def create_task(task_name):
        env = original(task_name)
        base = next((cls for cls in type(env).__mro__
                     if "get_cluttered_table" in cls.__dict__), None)
        if base is not None and protocol == FIXED_PROTOCOL:
            install_clutter_bounds_fix(base)
        evidence = dict(
            protocol=protocol,
            task=task_name,
            clutter_sampler_present=base is not None,
            official_source_modified=False,
            seed_filter_modified=False,
        )
        Path(runtime_root, "scene_protocol.json").write_text(
            json.dumps(evidence, indent=2) + "\n"
        )
        print("ROBOTWIN_SCENE_PROTOCOL", json.dumps(evidence), flush=True)
        return env

    module.class_decorator = create_task
