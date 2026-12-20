"""Lifecycle wrapper tests use fake hardware; no CAN or SDK import required."""
import importlib.util
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import pytest


@pytest.mark.parametrize('action', ['status', 'enable', 'disable'])
def test_only_explicit_power_operation_is_sent(action, tmp_path, monkeypatch):
    root=Path(__file__).resolve().parents[2]/'benchmarks/real_robot/piper/client_repo'
    spec=importlib.util.spec_from_file_location('arm_power_test',root/'scripts/arm_power.py')
    app=importlib.util.module_from_spec(spec);spec.loader.exec_module(app)
    calls=[]
    class Arm:
        def __init__(self,can_name):self.name=can_name;self.enabled=action=='disable'
        def ConnectPort(self,**kwargs):assert kwargs==dict(piper_init=False)
        def DisconnectPort(self):pass
        def EnableArm(self,value):calls.append(('enable',self.name,value));self.enabled=True
        def DisableArm(self,value):calls.append(('disable',self.name,value));self.enabled=False
    def snapshot(arm):
        return dict(stamps=[time.time()]*4,enabled=[arm.enabled]*6,status=dict(arm_status=0,err_code=0))
    monkeypatch.setitem(sys.modules,'piper_sdk',NS(C_PiperInterface=Arm))
    monkeypatch.setitem(sys.modules,'feedback_snapshot',NS(snapshot=snapshot))
    monkeypatch.setattr(app,'__file__',str(tmp_path/'scripts/arm_power.py'))
    monkeypatch.setattr(app.time,'sleep',lambda _:None)
    monkeypatch.setattr(sys,'argv',['arm_power',action])
    app.main()
    assert calls == ([] if action=='status' else [(action,'can_left',7),(action,'can_right',7)])
