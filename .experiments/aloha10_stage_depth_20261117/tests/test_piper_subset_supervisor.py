from scripts.supervise_piper_subset import select_gpus
import json
import os
import sys
from types import SimpleNamespace

import pytest


def test_selects_any_four_idle_a100s_without_using_busy_or_small_cards():
    output = '\n'.join([
        '0, NVIDIA A100-SXM4-80GB, 81920, 5000, 100',
        '1, NVIDIA A100-SXM4-80GB, 81920, 78000, 0',
        '2, NVIDIA A100-SXM4-80GB, 81920, 77000, 1',
        '3, NVIDIA A100-SXM4-80GB, 81920, 77000, 0',
        '4, NVIDIA A100-SXM4-80GB, 81920, 76000, 0',
        '5, NVIDIA A100-SXM4-80GB, 81920, 75000, 0',
        '6, NVIDIA A100-SXM4-80GB, 81920, 79000, 99',
        '7, NVIDIA A100-SXM4-40GB, 40960, 40000, 0',
    ])
    assert select_gpus(output) == [1, 2, 3, 4]
    assert select_gpus('\n'.join(output.splitlines()[:4])) == []


@pytest.mark.parametrize('direct,expected', [(False, 'handover'), (True, 'direct')])
def test_piper_direct_start_keeps_legacy_default(monkeypatch, direct, expected):
    from scripts import train_piper_archive_patchwam as entry
    calls = []

    class Architecture:
        def save_assets_for_deployment(self, output_path, cfg):
            pass

    for name, module in {
        'openwam.dataloader.piper_archive': SimpleNamespace(PiperArchiveDataset=object),
        'openwam.dataloader.registry': SimpleNamespace(register_dataset=lambda name: lambda cls: cls),
        'openwam.model.architectures.dual_system.relational_sidecar': SimpleNamespace(RelationalSidecarArchitecture=Architecture),
        'train_maniskill_baseline': SimpleNamespace(main=lambda: calls.append('direct')),
        'train_relational_sidecar_formal': SimpleNamespace(main=lambda: calls.append('handover')),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, 'argv', ['piper'])
    monkeypatch.delenv('PIPER_DIRECT_START', raising=False)
    if direct:
        monkeypatch.setenv('PIPER_DIRECT_START', '1')
    entry.main()
    assert calls == [expected]


@pytest.mark.parametrize('probe_code,first_oom', [(0, False), (1, False), (0, True)])
def test_supervisor_waits_for_stable_four_gpus_and_checks_gradients_before_launch(tmp_path, monkeypatch, probe_code, first_oom):
    from scripts import supervise_piper_subset as supervisor
    checkpoint = tmp_path/'weights'
    checkpoint.write_bytes(b'checkpoint-fixture')
    spec = tmp_path/'spec.json'
    (tmp_path/'config').mkdir()
    (tmp_path/'config/config.yaml').write_text('output_path: '+str(tmp_path/'runs'))
    spec.write_text(json.dumps(dict(checkpoint=str(checkpoint), python='/env/python')))
    monkeypatch.setattr(sys, 'argv', ['supervisor', '--spec', str(spec)])
    snapshot = '\n'.join(f'{i}, A100, 81920, 78000, 0' for i in [1, 3, 5, 7])
    monkeypatch.setattr(supervisor, 'gpu_snapshot', lambda: snapshot)
    calls = []
    monkeypatch.setattr(supervisor.time, 'sleep', lambda seconds: calls.append('wait'))

    def probe(command, **kwargs):
        assert 'wait' in calls
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '1,3,5,7'
        calls.append('probe')
        return SimpleNamespace(returncode=probe_code)

    class Child:
        pid = os.getpid()

        def __init__(self, command, **kwargs):
            assert calls[-1] == 'probe'
            assert kwargs['env']['PIPER_DIRECT_START'] == '1'
            assert 'EA_HANDOVER_DIR' not in kwargs['env']
            calls.append('launch')
            if first_oom and calls.count('launch') == 1:
                kwargs['stdout'].write('CUDA out of memory\n')

        def wait(self):
            return 1 if first_oom and calls.count('launch') == 1 else 0

    monkeypatch.setattr(supervisor.subprocess, 'run', probe)
    monkeypatch.setattr(supervisor.subprocess, 'Popen', Child)
    if probe_code:
        with pytest.raises(RuntimeError, match='probe failed'):
            supervisor.main()
        assert 'launch' not in calls
    else:
        supervisor.main()
        assert calls.count('launch') == calls.count('probe') == (2 if first_oom else 1)
        assert (tmp_path/'attempts/001/train.log').exists()
        if first_oom:
            assert (tmp_path/'attempts/001/launch.json').exists()
            assert (tmp_path/'attempts/002/train.log').exists()


@pytest.mark.parametrize('updates,expected', [(0, True), (1, False)])
def test_only_oom_before_any_update_can_restart_from_source(tmp_path, updates, expected):
    from scripts.supervise_piper_subset import retryable_oom
    (tmp_path/'train.log').write_text('torch.OutOfMemoryError: CUDA out of memory')
    metrics = tmp_path/'runs/run/metrics_rank0.jsonl'
    metrics.parent.mkdir(parents=True)
    metrics.write_text(json.dumps(dict(optimizer_step=updates))+'\n')
    assert retryable_oom(tmp_path) is expected
    (tmp_path/'train.log').write_text('ValueError: bad configuration')
    assert not retryable_oom(tmp_path)
