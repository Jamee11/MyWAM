"""Post-disable start correction must be small; all commands stay within limits."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'benchmarks/real_robot/piper/client_repo/scripts'))
from reset_joint_plan import reset_start

LOW=np.array([-150,0,-170,-100,-70,-120.])
HIGH=np.array([150,180,0,100,70,120.])

@pytest.mark.parametrize('measured',[
    [.173,-2.005,1.782,.527,17.535,.432],
    [0,-2.086,1.045,.393,21.202,.419],
    [0,0,0,0,0,0]])
def test_logged_start_has_bounded_small_correction_and_legal_full_reset(measured):
    legal,offset=reset_start(measured,LOW,HIGH)
    assert np.max(np.abs(offset))<=3
    for u in np.linspace(0,1,301):
        q=legal*(1-(10*u**3-15*u**4+6*u**5))
        assert np.all(q>=LOW-1e-10) and np.all(q<=HIGH+1e-10)
    assert np.array_equal(legal[[0,3,4,5]],np.asarray(measured)[[0,3,4,5]])

def test_large_start_error_is_not_silently_clipped():
    with pytest.raises(RuntimeError,match='J2.*4.000deg'):
        reset_start([0,-4,0,0,0,0],LOW,HIGH)

def test_legal_start_is_unchanged():
    q=np.array([-28,117,-84,2,57,-38.])
    legal,offset=reset_start(q,LOW,HIGH)
    assert np.array_equal(legal,q) and np.count_nonzero(offset)==0
