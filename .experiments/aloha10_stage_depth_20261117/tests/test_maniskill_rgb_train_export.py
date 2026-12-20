import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest

from scripts.prepare_maniskill_rgb_train import export_episode


@pytest.mark.parametrize('cameras', [
    ['traj_0/obs/sensor_data/front_camera/rgb', 'traj_0/obs/sensor_data/hand_camera/rgb'],
    ['observation/head_camera/rgb', 'observation/left_camera/rgb', 'observation/right_camera/rgb'],
])
def test_only_rgb_is_copied_losslessly_and_paths_are_self_contained(tmp_path, cameras):
    source, destination = tmp_path/'source', tmp_path/'output'
    source.mkdir()
    (destination/'rgb').mkdir(parents=True)
    (destination/'numeric').mkdir()
    pixels = np.random.default_rng(17).integers(0, 256, (5, 8, 8, 3), dtype=np.uint8)
    with h5py.File(source/'episode.h5', 'w') as f:
        for name in cameras:
            f.create_dataset(name, data=pixels, compression='gzip', chunks=(2, 4, 4, 3))
        f.create_dataset('traj_0/obs/depth', data=np.ones((5, 8, 8)))
        f.create_dataset('traj_0/env_states/actor', data=np.ones((5, 13)))
    np.savez(source/'episode.npz', action=np.ones((4, 20)), targets=np.zeros((4, 130)))
    record = dict(id='test', media='episode.h5', numeric='episode.npz',
                  media_size=(source/'episode.h5').stat().st_size, steps=4, camera_paths=cameras,
                  numeric_sha256=hashlib.sha256((source/'episode.npz').read_bytes()).hexdigest())
    result = export_episode((str(source), str(destination), record))
    assert record['media'] == 'episode.h5'
    assert (destination/result['numeric']).read_bytes() == (source/'episode.npz').read_bytes()
    with h5py.File(destination/result['media'], 'r') as f:
        for name in cameras:
            np.testing.assert_array_equal(f[name][:], pixels)
        assert 'traj_0/env_states' not in f and 'traj_0/obs/depth' not in f
    assert not Path(result['media']).is_absolute()
    assert result['media_mtime_ns'] == (destination/result['media']).stat().st_mtime_ns
    with pytest.raises(FileExistsError):
        export_episode((str(source), str(destination), record))
