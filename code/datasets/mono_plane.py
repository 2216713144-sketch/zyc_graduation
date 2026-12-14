"""Fit supported room planes to confirmed mono depths without using evaluation depth."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull


def load_regions(path, scan, shape, n_views):
    spec = json.loads(Path(path).read_text(encoding='utf-8'))
    if spec['scan'] != scan or list(spec['image_size_hw']) != list(shape):
        raise ValueError('Plane regions do not match the loaded scene and image size.')
    h, w = shape
    regions = {}
    for item in spec['regions']:
        name = item['name']
        if name in regions:
            raise ValueError(f'Duplicate plane region: {name}')
        masks = regions[name] = {}
        for key, polygon in item['polygons'].items():
            view = int(key)
            xy = np.asarray(polygon, dtype=np.int32)
            if not 0 <= view < n_views or xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3:
                raise ValueError(f'Invalid region for {name}, image {view}.')
            if (xy < 0).any() or (xy >= [w, h]).any():
                raise ValueError(f'Plane region {name}, image {view} leaves the image.')
            masks[view] = cv2.fillPoly(np.zeros((h, w), np.uint8), [xy], 1).ravel().astype(bool)
    return regions


def camera_z_rays(ids, width, intrinsics, pose):
    """World-space directions whose parameter equals camera z, without unit length scaling."""
    y, x = np.divmod(ids, width)
    uv = np.column_stack((x, y, np.ones_like(x)))
    return uv @ np.linalg.inv(intrinsics[:3, :3]).T @ pose[:3, :3].T


def fit_supported_plane(points, views, tolerance=0.012, min_per_view=12, min_extent=0.06):
    """Robustly fit a plane with two-dimensional support in at least two views."""
    if (np.unique(views, return_counts=True)[1] >= min_per_view).sum() < 2:
        return None
    rng = np.random.default_rng(0)
    best = None
    for _ in range(384):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-6:
            continue
        normal /= length
        inliers = np.abs((points - a) @ normal) <= tolerance
        counts = np.unique(views[inliers], return_counts=True)[1]
        if (counts >= min_per_view).sum() >= 2 and (best is None or inliers.sum() > best.sum()):
            best = inliers
    if best is None or best.mean() < 0.6:
        return None
    for _ in range(2):
        center = points[best].mean(axis=0)
        _, _, axes = np.linalg.svd(points[best] - center, full_matrices=False)
        best = np.abs((points - center) @ axes[2]) <= tolerance
        if (np.unique(views[best], return_counts=True)[1] >= min_per_view).sum() < 2 or best.mean() < 0.6:
            return None
    uv = (points[best] - center) @ axes[:2].T
    if (np.ptp(np.quantile(uv, (0.05, 0.95), axis=0), axis=0) < min_extent).any():
        return None
    return center, axes, ConvexHull(uv).equations, best


def fill_planes(depths, valid, verified, certainty, intrinsics, poses, shape, regions,
                cert_thresh=0.5):
    """Add targets only inside a supplied planar region with confirmed geometric support."""
    h, w = shape
    filled = [np.zeros(h * w, dtype=np.float32) for _ in depths]
    # Sample uniformly across each view before fitting so dense patches cannot dominate as easily.
    anchor_grid = np.zeros(shape, dtype=bool)
    anchor_grid[2::5, 2::5] = True
    reports = {}
    for name, masks in regions.items():
        parts, labels = [], []
        for i, roi in masks.items():
            ids = np.flatnonzero(roi & verified[i] & anchor_grid.ravel())
            rays = camera_z_rays(ids, w, intrinsics[i], poses[i])
            parts.append(poses[i][:3, 3] + rays * depths[i][ids, None])
            labels.extend([i] * len(ids))
        points, views = np.concatenate(parts), np.asarray(labels, dtype=int)
        report = reports[name] = {'anchors': len(points), 'anchors_by_view': {
            str(i): int((views == i).sum()) for i in masks}, 'filled_by_view': {str(i): 0 for i in masks}}
        fit = fit_supported_plane(points, views)
        if fit is None:
            report.update(status='insufficient verified support', filled=0)
            continue
        center, axes, hull, inliers = fit
        normal = axes[2]
        for i, roi in masks.items():
            ids = np.flatnonzero(roi & valid[i] & ~verified[i] & (certainty[i] < cert_thresh))
            rays = camera_z_rays(ids, w, intrinsics[i], poses[i])
            origin = poses[i][:3, 3]
            denom = rays @ normal
            plane_z = np.zeros(len(ids), dtype=np.float64)
            np.divide((center - origin) @ normal, denom, out=plane_z, where=np.abs(denom) > 0.1)
            # Use the input depth only as an occlusion guard. Do not replace the original verified targets.
            near_prior = (plane_z > 0) & (np.abs(plane_z - depths[i][ids]) <= 0.12 * plane_z)
            inside = np.zeros(len(ids), dtype=bool)
            uv = (origin + rays[near_prior] * plane_z[near_prior, None] - center) @ axes[:2].T
            inside[near_prior] = (uv @ hull[:, :2].T + hull[:, 2] <= 0.02).all(axis=1)
            keep = near_prior & inside & (filled[i][ids] == 0)
            filled[i][ids[keep]] = plane_z[keep]
            report['filled_by_view'][str(i)] = int(keep.sum())
        report.update(status='fit', filled=sum(report['filled_by_view'].values()),
                      normal=normal.tolist(), center=center.tolist(), inliers=int(inliers.sum()))
    return filled, reports
