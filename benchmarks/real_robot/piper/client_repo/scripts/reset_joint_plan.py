"""Hardware-free handling of small post-disable offsets at nominal URDF limits."""
import numpy as np


def reset_start(measured_deg, lower_deg, upper_deg, tolerance_deg=3.):
    measured=np.asarray(measured_deg,float)
    lower=np.asarray(lower_deg,float)
    upper=np.asarray(upper_deg,float)
    if measured.shape!=(6,) or lower.shape!=(6,) or upper.shape!=(6,) or not np.isfinite(measured).all():
        raise ValueError('Expected six finite measured joints and six joint limits')
    if np.any(lower>0) or np.any(upper<0):
        raise ValueError('Zero reset target is outside nominal joint limits')
    legal=np.clip(measured,lower,upper)
    offset=legal-measured
    if np.max(np.abs(offset))>tolerance_deg:
        i=int(np.argmax(np.abs(offset)))
        raise RuntimeError(f'J{i+1} measured {measured[i]:.3f}deg outside nominal '
                           f'[{lower[i]:.3f}, {upper[i]:.3f}] by {abs(offset[i]):.3f}deg; '
                           f'reset start tolerance is {tolerance_deg:.1f}deg')
    return legal,offset
