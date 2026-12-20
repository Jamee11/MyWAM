"""Hardware-free checks for rolling fusion, path-clock continuity and raw IO."""
import copy,json,sys
from pathlib import Path
import numpy as np
import pytest
from test_piper_smooth_client import fixture

DIR=Path(__file__).resolve().parents[2]/'benchmarks/real_robot/piper/client_repo/inference'
sys.path.insert(0,str(DIR))
from rolling_trajectory import SmoothPathClock,fk_many,fuse_trajectories
from smooth_trajectory import build_trajectory


def test_clock_does_not_toggle_stop_start_with_noisy_feedback():
    clock=SmoothPathClock(.30);rates=[]
    for n in range(600):
        clock.advance(1/30,2.7,9 if n%2 else 13);rates.append(clock.rate)
    rates=np.array(rates)
    assert rates.min()>=0 and rates.max()<=1
    assert np.max(np.abs(np.diff(rates)))<.05
    # Old binary gate alternated 0/1 at these exact pose-lag values.
    assert np.ptp(rates[-100:])<.01 and np.min(rates[-100:])>.7


def test_clock_smoothly_slows_on_tracking_loss_without_fastforward():
    clock=SmoothPathClock(.3)
    for _ in range(150):clock.advance(1/30,0,0)
    old=clock.rate;distance,_=clock.advance(1/30,8,35)
    assert 0<clock.rate<old and distance<=1/30
    for _ in range(180):clock.advance(1/30,8,35)
    assert clock.rate<1e-5


def test_vectorized_fk_matches_original(fixture):
    k=fixture['k'].real
    q=np.tile(fixture['q0'][0],(12,1));q[:,0]+=np.linspace(-.05,.05,12)
    np.testing.assert_allclose(fk_many(k,q),np.stack([k.fk(v) for v in q]),atol=1e-12)


@pytest.fixture(scope='module')
def rolling_pair(fixture):
    f=fixture
    old=build_trajectory(f['k'],f['actions'],f['q0'],f['g'],
        velocity_deg_s=15,acceleration_deg_s2=35,jerk_deg_s3=700)
    new=copy.deepcopy(old);new.positions[:,0]+=.0005
    return old,new


def test_fusion_keeps_boundary_and_raw_plans_unchanged(fixture,rolling_pair):
    old,new=rolling_pair;before=new.positions.copy()
    merged,detail=fuse_trajectories(old,.3,new,.1,fixture['k'].real)
    assert merged is not None,detail
    np.testing.assert_allclose(merged.positions[0],old.sample(.3))
    np.testing.assert_allclose(merged.positions[-1],new.positions[-1])
    assert np.array_equal(new.positions,before)
    assert detail['trimmed_path_seconds']==.1 and detail['all_rows_preserved'] is False
    assert max(detail['ratios'].values())<=1.01


def test_late_prediction_does_not_replace_accepted_path(fixture,rolling_pair):
    old,new=rolling_pair;before=old.positions.copy()
    merged,detail=fuse_trajectories(old,0,new,new.duration,fixture['k'].real)
    assert merged is None and detail['reason']=='prediction_outdated'
    assert np.array_equal(old.positions,before)


def test_moving_overlap_uses_path_seconds_not_publication_row_count(fixture,rolling_pair):
    old,_=rolling_pair
    merged,detail=fuse_trajectories(old,.8,old,.8,fixture['k'].real)
    assert merged is not None,detail
    np.testing.assert_allclose(merged.positions[0],old.sample(.8))
    np.testing.assert_allclose(merged.positions[-1],old.positions[-1])
    assert detail['trimmed_path_seconds']==.8
    # Publication count at30Hz would be24, but this is not24 action rows.
    assert detail['trimmed_source_rows']<24


def test_replay_does_not_import_ros_or_sdk(fixture,monkeypatch,tmp_path):
    import agilex_inference_openwam_temporal as app
    f=fixture;src=tmp_path/'src';src.mkdir()
    states={s:dict(joints_deg=np.rad2deg(f['q0'][i]).tolist(),gripper_mm=float(f['g'][i])) for i,s in enumerate(('left','right'))}
    (src/'events.jsonl').write_text(json.dumps(dict(kind='request',round=0,states=states))+'\n')
    np.save(src/'actions_0.npy',f['actions'])
    config=tmp_path/'robot.json';config.write_text(json.dumps({s:dict(model_from_base=np.eye(4).tolist()) for s in ('left','right')}))
    def forbidden(*args,**kwargs):raise AssertionError('Offline replay attempted a network/hardware connection')
    monkeypatch.setattr(app,'Policy',forbidden)
    monkeypatch.setitem(sys.modules,'rospy',None);monkeypatch.setitem(sys.modules,'piper_sdk',None)
    out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['temporal','--replay',str(src),'--record-dir',str(out),'--config',str(config),'--sim-urdf',str(f['urdf']),'--real-urdf',str(f['urdf'])])
    app.main()
    assert json.loads((out/'events.jsonl').read_text().splitlines()[-1])['hardware_connected'] is False
