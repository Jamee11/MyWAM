"""Multi-view geometry for camera-to-world USD/OpenGL camera transforms.

Reconstruction requires corresponding visible points supplied by annotation.
This module does not infer object identity, orientation, contact or visibility.
"""
import numpy as np

CAMERA_AXES = np.diag([1., -1., -1.])  # USD/OpenGL -> OpenCV optical

def masked_depth_points(depth_mm, mask, intrinsic, camera_to_world):
    """Observed surface points from official uint16 image-plane millimeters."""
    depth = np.asarray(depth_mm)
    if depth.shape != np.asarray(mask).shape or depth.dtype != np.uint16:
        raise ValueError('Expected aligned uint16 depth and mask')
    y, x = np.nonzero(mask & (depth > 0) & (depth < 65535))
    rays = np.stack((x, y, np.ones(len(x))), axis=-1) @ np.linalg.inv(intrinsic).T
    optical = rays * (depth[y, x, None].astype(np.float64) / 1000.)
    return optical @ CAMERA_AXES.T @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def projection_matrix(intrinsic, camera_to_world):
    world_to_camera = np.linalg.inv(camera_to_world)
    return np.asarray(intrinsic) @ CAMERA_AXES @ world_to_camera[:3]


def project(points_world, intrinsic, camera_to_world):
    points = np.asarray(points_world, dtype=np.float64)
    homogeneous = np.concatenate((points, np.ones(points.shape[:-1] + (1,))), axis=-1)
    pixel_h = homogeneous @ projection_matrix(intrinsic, camera_to_world).T
    depth = pixel_h[..., 2]
    pixels = np.full(pixel_h.shape[:-1] + (2,), np.nan)
    np.divide(pixel_h[..., :2], depth[..., None], out=pixels, where=depth[..., None] > 0)
    return pixels, depth


def triangulate(pixels, intrinsics, camera_to_worlds, max_reprojection_px=3.):
    pixels = np.asarray(pixels, dtype=np.float64)
    if len(pixels) < 2 or len(intrinsics) != len(pixels) or len(camera_to_worlds) != len(pixels):
        raise ValueError('Need corresponding pixels from at least two calibrated views')
    rows = []
    for (u, v), intrinsic, transform in zip(pixels, intrinsics, camera_to_worlds):
        matrix = projection_matrix(intrinsic, transform)
        rows.extend((u * matrix[2] - matrix[0], v * matrix[2] - matrix[1]))
    if not np.isfinite(rows).all():
        raise ValueError('Correspondences and calibration must be finite')
    _, singular, right = np.linalg.svd(rows)
    if singular[-2] < 1e-8 or abs(right[-1, 3]) < 1e-10:
        raise ValueError('Degenerate triangulation')
    point = right[-1, :3] / right[-1, 3]
    residuals = []
    for pixel, intrinsic, transform in zip(pixels, intrinsics, camera_to_worlds):
        projected, depth = project(point, intrinsic, transform)
        if depth <= 0:
            raise ValueError('Point behind camera')
        residuals.append(float(np.linalg.norm(projected - pixel)))
    if max(residuals) > max_reprojection_px:
        raise ValueError(f'Inconsistent correspondences: reprojection errors {residuals}')
    return point, np.asarray(residuals)
