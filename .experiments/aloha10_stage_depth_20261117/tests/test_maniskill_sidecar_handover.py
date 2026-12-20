"""ManiSkill Sidecar reuses the CPU handover only when explicitly requested."""
import sys
import subprocess
from types import SimpleNamespace

import pytest

from scripts import train_maniskill_archive_patchwam as launcher


@pytest.mark.parametrize('handover,check_only,expected', [
    (False, False, 'baseline'),
    (True, False, 'handover'),
    (True, True, 'baseline'),
])
def test_selects_handover_without_changing_normal_or_config_launch(
    monkeypatch, tmp_path, handover, check_only, expected
):
    calls = []

    class Architecture:
        def save_assets_for_deployment(self, output_path, cfg):
            pass

    modules = {
        'train_maniskill_baseline': SimpleNamespace(main=lambda: calls.append('baseline')),
        'train_relational_sidecar_formal': SimpleNamespace(main=lambda: calls.append('handover')),
        'openwam.dataloader.maniskill_archive': SimpleNamespace(ManiSkillArchiveDataset=object),
        'openwam.dataloader.registry': SimpleNamespace(register_dataset=lambda name: lambda cls: cls),
        'openwam.model.architectures.dual_system.relational_sidecar': SimpleNamespace(
            RelationalSidecarArchitecture=Architecture),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv('EA_HANDOVER_DIR', raising=False)
    if handover:
        monkeypatch.setenv('EA_HANDOVER_DIR', str(tmp_path/'handover'))
    monkeypatch.setattr(sys, 'argv', ['launcher'] + (['--cfg', 'job'] if check_only else []))
    launcher.main()
    assert calls == [expected]


@pytest.mark.parametrize('enabled,fail', [(False, False), (True, False), (True, True)])
def test_gradient_probe_runs_after_capacity_check_before_gpu_release(monkeypatch, tmp_path, enabled, fail):
    from scripts import train_relational_sidecar_formal as formal

    monkeypatch.delenv('EA_PREDECESSOR_DONE_FILE', raising=False)
    monkeypatch.delenv('EA_GAS_CHECK_DIR', raising=False)
    if enabled:
        monkeypatch.setenv('EA_GAS_CHECK_DIR', str(tmp_path/'gradient_check'))
    times = iter([0, 91])
    monkeypatch.setattr(formal.time, 'monotonic', lambda: next(times))
    monkeypatch.setattr(formal, 'selected_gpu_memory', lambda: {str(i): 75000 for i in range(4)})
    calls = []

    def probe(command, check):
        assert (tmp_path/'cpu_ready.json').exists()
        assert not (tmp_path/'gpu_release.json').exists()
        assert check is True
        calls.append(command)
        if fail:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(formal.subprocess, 'run', probe)
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            formal.wait_for_gpu_release(tmp_path)
        assert not (tmp_path/'gpu_release.json').exists()
    else:
        formal.wait_for_gpu_release(tmp_path)
        assert (tmp_path/'gpu_release.json').exists()
    assert len(calls) == int(enabled)
    if calls:
        assert calls[0][1:] == [str(formal.ROOT/'scripts/cluster/check_grad_accumulation.py'),
                                str(tmp_path/'gradient_check')]
