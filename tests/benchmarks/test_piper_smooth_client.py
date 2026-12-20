"""Hardware-free regression of full-chunk timing, tracking gates and raw IO."""
import json
from pathlib import Path
import sys,hashlib
import numpy as np
import pytest

DIR=Path(__file__).resolve().parents[2]/'benchmarks/real_robot/piper/client_repo/inference'
sys.path.insert(0,str(DIR))
from kinematic_frames import KinematicFrames
from smooth_trajectory import build_trajectory,_warp
from agilex_inference_openwam_smooth import governed_step,model_state_from_feedback

@pytest.fixture(scope='module')
def fixture(tmp_path_factory):
    root=tmp_path_factory.mktemp('piper_smooth')
    axes=['0 0 1','0 1 0','0 1 0','1 0 0','0 1 0','1 0 0']
    limits=[(-3,3),(0,3),(-3,0),(-1.8,1.8),(-1.4,1.4),(-2.1,2.1)]
    parts=['<robot name="piper"><link name="base"/>']
    for i,(axis,(lo,hi)) in enumerate(zip(axes,limits),1):
        parent='base' if i==1 else f'link{i-1}'
        parts.append(f'<link name="link{i}"/><joint name="joint{i}" type="revolute"><parent link="{parent}"/><child link="link{i}"/><origin xyz="0.05 0 0.02" rpy="0 0 0"/><axis xyz="{axis}"/><limit lower="{lo}" upper="{hi}" effort="10" velocity="2"/></joint>')
    parts.append('</robot>');urdf=root/'piper.urdf';urdf.write_text(''.join(parts))
    k=KinematicFrames(urdf,urdf,[np.eye(4),np.eye(4)])
    q0=np.array([[.1,.6,-.6,.1,.3,.1],[.1,.6,-.6,.1,.3,.1]])
    actions=[]
    for x in np.linspace(.02,1,32):
        q=q0.copy();q[0,0]+=.06*x;q[0,1]+=.025*x;q[0,2]-=.02*x
        actions.append(k.state20(q,[1-.3*x,1]))
    actions=np.array(actions,np.float32);before=actions.copy();g=np.array([70.,70.])
    trajectory=build_trajectory(k,actions,q0,g)
    return dict(root=root,k=k,urdf=urdf,q0=q0,g=g,actions=actions,before=before,t=trajectory)

def test_full32_raw_actions_unchanged(fixture):
    f=fixture
    assert np.array_equal(f['actions'],f['before'])
    assert f['t'].diagnostics['source_rows']==32
    assert f['t'].raw_joint_knots.shape==(33,14)
    assert len(f['t'].knot_times)==33 and np.all(np.diff(f['t'].knot_times)>0)

def test_dynamic_bounds_and_endpoint_continuity(fixture):
    f=fixture;t=f['t'];dt=np.diff(t.times);v=np.diff(t.positions,axis=0)/dt[:,None];a=np.diff(v,axis=0)/dt[1:,None];j=np.diff(a,axis=0)/dt[2:,None]
    assert np.rad2deg(abs(v[:,:12])).max()<=25*1.01
    assert np.rad2deg(abs(a[:,:12])).max()<=100*1.01
    assert np.rad2deg(abs(j[:,:12])).max()<=2000*1.01
    assert np.allclose(t.positions[0,:12],f['q0'].ravel())
    assert np.allclose(t.positions[-1],t.raw_joint_knots[-1])
    h=1e-5
    assert _warp(np.array([h]),t.duration,.4)[0]/h<1e-5
    assert (t.duration-_warp(np.array([t.duration-h]),t.duration,.4)[0])/h<1e-5

def test_joint_limits_and_gripper_phase(fixture):
    f=fixture;t=f['t'];k=f['k']
    assert np.all(t.positions[:,:12]>=np.tile(k.lower,2)-1e-9)
    assert np.all(t.positions[:,:12]<=np.tile(k.upper,2)+1e-9)
    # Gaussian acts only on joint coordinates; grippers keep source timing.
    at_knots=np.stack([np.interp(t.knot_times,t.times,t.positions[:,i]) for i in (12,13)],axis=1)
    assert np.max(abs(at_knots-t.raw_joint_knots[:,12:]))<.1

@pytest.mark.parametrize('lag',[0.,11.])
def test_tracking_clock_moves_or_holds(fixture,lag):
    t=fixture['t'];phase=.5;last=t.sample(phase);candidate,next_phase,held=governed_step(t,phase,1/30,last,last.copy(),lag)
    assert held==(lag>10)
    if held:
        assert next_phase==phase and np.array_equal(candidate,last)
    else:assert next_phase>phase

def test_joint_lag_holds_gripper_clock(fixture):
    t=fixture['t'];last=t.sample(.5);measured=last.copy();measured[0]-=np.deg2rad(5)
    candidate,phase,held=governed_step(t,.5,1/30,last,measured,0)
    assert held and phase==.5 and np.array_equal(candidate,last)

def test_no_burst_after_scheduler_stall(fixture):
    t=fixture['t'];last=t.sample(.5)
    _,phase,_=governed_step(t,.5,10.,last,last.copy(),0)
    assert phase<=.55+1e-9

def test_corrupt_command_jump_rejected():
    class Bad:
        duration=1.
        def sample(self,t):
            a=np.zeros(14);a[0]=np.deg2rad(2);return a
    with pytest.raises(RuntimeError,match='command jump'):
        governed_step(Bad(),0,1/30,np.zeros(14),np.zeros(14),0)

def test_model_input_is_measured_state(fixture):
    f=fixture;measured=np.r_[f['q0'].ravel(),[69.8,69.3]]
    actual=model_state_from_feedback(f['k'],measured)
    expected=f['k'].state20(f['q0'],np.array([69.8,69.3])/70)
    assert np.array_equal(actual,expected)

@pytest.mark.parametrize('kwargs',[dict(action_hz=40,control_hz=30),dict(velocity_deg_s=0),dict(jerk_deg_s3=-1)])
def test_invalid_limits_rejected(fixture,kwargs):
    f=fixture
    with pytest.raises(ValueError):build_trajectory(f['k'],f['actions'],f['q0'],f['g'],**kwargs)

def test_full_chunk_contract_rejects_short_input(fixture):
    f=fixture
    with pytest.raises(ValueError):build_trajectory(f['k'],f['actions'][:31],f['q0'],f['g'])

def test_replay_never_constructs_policy_or_robot(fixture,monkeypatch,tmp_path):
    import agilex_inference_openwam_smooth as app
    f=fixture;p=tmp_path/'replay';p.mkdir();out=tmp_path/'out'
    config=tmp_path/'robot.json';config.write_text(json.dumps({s:dict(model_from_base=np.eye(4).tolist()) for s in ('left','right')}))
    req=dict(kind='request',round=0,states={s:dict(joints_deg=np.rad2deg(f['q0'][i]).tolist()) for i,s in enumerate(('left','right'))},gripper_mm=dict(left=70.,right=70.))
    (p/'events.jsonl').write_text(json.dumps(req)+'\n');np.save(p/'actions_0.npy',f['actions'])
    def forbidden(*args,**kwargs):raise AssertionError('Offline replay attempted hardware/network')
    monkeypatch.setattr(app,'Policy',forbidden)
    monkeypatch.setitem(sys.modules,'rospy',None);monkeypatch.setitem(sys.modules,'piper_sdk',None)
    monkeypatch.setattr(sys,'argv',['smooth','--replay',str(p),'--record-dir',str(out),'--config',str(config),'--sim-urdf',str(f['urdf']),'--real-urdf',str(f['urdf'])])
    app.main()
    assert json.loads((out/'events.jsonl').read_text().splitlines()[-1])['hardware_connected'] is False

def test_spawned_planner_is_hardware_free(fixture):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from agilex_inference_openwam_smooth import plan_in_process
    f=fixture;job=dict(sim_urdf=f['urdf'],real_urdf=f['urdf'],base=[np.eye(4),np.eye(4)],options={})
    start=np.r_[f['q0'].ravel(),f['g']]
    with ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn')) as pool:
        trajectory=pool.submit(plan_in_process,job,f['actions'],start).result(timeout=30)
    assert trajectory.diagnostics['source_rows']==32
    assert trajectory.positions.shape[1]==14
