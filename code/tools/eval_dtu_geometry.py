"""Evaluate Sparis zero sets against DTU scans, in millimetres.

From the repository root, with the same compiler/CUDA environment as training:
    python code/tools/eval_dtu_geometry.py --run-dir RUN --epoch 50 --output OUT
    python code/tools/eval_dtu_geometry.py --run-dir RUN --epoch 50 --extract-only --output MESH
CPU-only reevaluation of a previously extracted mesh:
    python code/tools/eval_dtu_geometry.py --mesh MESH/surface_mm.ply --mesh-space mm --scan-id 24 --output OUT

Sampling, asymmetric visibility masks and directional distances follow
https://github.com/autonomousvision/monosdf/blob/main/dtu_eval/eval.py .
The random thinning order is seeded. F-scores use the full denominators,
including distances outside the 20 mm cutoff used for the directional means.
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import trimesh


CODE = Path(__file__).resolve().parents[1]
DATA = CODE.parent / 'data' / 'DTU'
MARGIN_MM = 10.0
PATCH_MM = 60.0
RADIUS_MM = 0.2
CUTOFF_MM = 20.0


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(data)
    return value.hexdigest()


def load_geometry(data, scan_id):
    cameras = data / f'scan{scan_id}' / 'cameras.npz'
    mask_path = data / 'evaluation' / 'ObsMask' / f'ObsMask{scan_id}_10.mat'
    with np.load(cameras) as cam:
        scale = cam['scale_mat_0'].astype(np.float64)
        for key in cam.files:
            if key.startswith('scale_mat_') and not np.allclose(cam[key], scale):
                raise ValueError('Camera normalization changes across views')
    if not (np.isfinite(scale).all() and scale[0, 0] > 0
            and np.allclose(scale[:3, :3], np.eye(3) * scale[0, 0])
            and np.allclose(scale[3], [0, 0, 0, 1])):
        raise ValueError('Expected positive, uniform DTU scene normalization')
    info = loadmat(mask_path)
    bb = info['BB'].astype(np.float64)
    if int(info['cSet'].item()) != scan_id or bb.shape != (2, 3) or (bb[0] >= bb[1]).any():
        raise ValueError('Observation mask belongs to the wrong scan or has invalid bounds')
    return scale, bb, info['Res'].item(), info['ObsMask'].astype(bool)


def extraction_bounds(bb, scale):
    corners = np.asarray(list(itertools.product(*bb.T)))
    xyz = trimesh.transform_points(corners, np.linalg.inv(scale))
    pad = MARGIN_MM / scale[0, 0]
    return np.stack((xyz.min(0) - pad, xyz.max(0) + pad))


def extract_mesh(sdf, bounds, resolution, chunk_size):
    """Allocate the scalar volume only. Coordinates are generated in XYZ order."""
    step = (bounds[1] - bounds[0]) / (resolution - 1)
    values = np.empty((resolution,) * 3, dtype=np.float32)
    for start in range(0, values.size, chunk_size):
        end = min(start + chunk_size, values.size)
        ijk = np.stack(np.unravel_index(np.arange(start, end), values.shape), axis=1)
        batch = sdf((bounds[0] + ijk * step).astype(np.float32))
        if not np.isfinite(batch).all():
            raise ValueError('Non-finite SDF values')
        values.flat[start:end] = batch
    if not (values.min() < 0 < values.max()):
        return None
    vertices, faces, _, _ = marching_cubes(values, level=0, spacing=step, allow_degenerate=False)
    return trimesh.Trimesh(vertices=vertices + bounds[0], faces=faces, process=False)


def checkpoint_mesh(config, path, args, bounds):
    # hashencoder builds relative to the working directory on import.
    import torch
    sys.path.insert(0, str(CODE))
    prev = Path.cwd()
    try:
        os.chdir(CODE)
        from utils.general import get_class
        model = get_class(config['train.model_class'])(conf=config['model']).cuda().eval()
    finally:
        os.chdir(prev)
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['epoch'] != args.epoch:
        raise ValueError(f'Expected epoch {args.epoch}, got {state["epoch"]}')
    model.load_state_dict(state['model_state_dict'], strict=True)

    @torch.no_grad()
    def sdf(xyz):
        return model.implicit_network(torch.from_numpy(xyz).cuda())[:, 0].cpu().numpy()

    return extract_mesh(sdf, bounds, args.resolution, args.chunk_size)


def surface_samples(mesh, radius=RADIUS_MM):
    """Sample the triangle interiors on a barycentric grid plus mesh vertices."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(mesh.faces) == 0 or not np.isfinite(vertices).all():
        raise ValueError('Expected a finite triangular mesh')
    origin, b, c = vertices[mesh.faces].transpose(1, 0, 2)
    u, v = b - origin, c - origin
    twice_area = np.linalg.norm(np.cross(u, v), axis=1)
    valid = twice_area > 0
    if not valid.any():
        raise ValueError('No non-degenerate triangles')
    origin, u, v = origin[valid], u[valid], v[valid]
    lengths = np.column_stack((np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)))
    spacing = radius * np.sqrt(lengths.prod(1) / twice_area[valid])
    sizes = np.maximum(1, np.floor(lengths / spacing[:, None]).astype(np.int64))
    offsets = np.r_[0, np.cumsum(sizes.prod(axis=1))]
    samples = [vertices]
    # Bound the intermediate grid even for a single large triangle.
    for start in range(0, offsets[-1], 250_000):
        flat = np.arange(start, min(start + 250_000, offsets[-1]))
        face = np.searchsorted(offsets, flat, side='right') - 1
        i, j = np.divmod(flat - offsets[face], sizes[face, 1])
        uv = (np.column_stack((i, j)) + 0.5) / sizes[face]
        inside = uv.sum(axis=1) < 1.0
        f = face[inside]
        samples.append(origin[f] + uv[inside, :1] * u[f] + uv[inside, 1:] * v[f])
    return np.concatenate(samples, axis=0)


def thin(points, seed, radius=RADIUS_MM):
    """Greedy exclusion in seeded order, resolving independent winners together."""
    rank = np.empty(len(points), dtype=np.int64)
    rank[np.random.default_rng(seed).permutation(len(points))] = np.arange(len(points))
    pairs = cKDTree(points).query_pairs(radius, output_type='ndarray')
    reverse = rank[pairs[:, 0]] > rank[pairs[:, 1]]
    pairs[reverse] = pairs[reverse, ::-1]
    live = np.ones(len(points), dtype=bool)
    while len(pairs):
        # A point with no earlier live neighbour is guaranteed to be kept.
        winners = live.copy()
        winners[pairs[:, 1]] = False
        live[pairs[winners[pairs[:, 0]], 1]] = False
        pairs = pairs[live[pairs[:, 0]] & live[pairs[:, 1]]]
    return points[live]


def prediction_subsets(points, bb, res, mask):
    inbound = ((points >= bb[0] - PATCH_MM) & (points < bb[1] + 2 * PATCH_MM)).all(1)
    cropped = points[inbound]
    ijk = np.rint((cropped - bb[0]) / res).astype(np.int32)
    inside = ((ijk >= 0) & (ijk < mask.shape)).all(axis=1)
    seen = mask[tuple(ijk[inside].T)]
    return cropped, cropped[inside][seen]


def distances(src, dst, workers):
    """A 20 mm miss remains in the array as infinity for F-score denominators."""
    tree = cKDTree(dst)
    out = np.empty(len(src))
    for start in range(0, len(src), 200_000):
        batch = src[start:start + 200_000]
        out[start:start + len(batch)] = tree.query(
            batch, k=1, distance_upper_bound=CUTOFF_MM, workers=workers)[0]
    return out


def summarize(pred_to_ref, ref_to_pred):
    metrics = {}
    for name, vals in [('accuracy', pred_to_ref), ('completeness', ref_to_pred)]:
        if len(vals) == 0:
            raise ValueError(f'Empty {name} evaluation region')
        valid = vals < CUTOFF_MM
        metrics[name + '_count'] = len(vals)
        metrics[name + '_rejected_fraction'] = float((~valid).mean())
        metrics[name + '_mm'] = float(vals[valid].mean()) if valid.any() else None
    metrics['cd_mm'] = None
    if metrics['accuracy_mm'] is not None and metrics['completeness_mm'] is not None:
        metrics['cd_mm'] = (metrics['accuracy_mm'] + metrics['completeness_mm']) / 2
    for threshold in (1, 2):
        p = float((pred_to_ref <= threshold).mean())
        r = float((ref_to_pred <= threshold).mean())
        metrics[f'precision_{threshold}mm'] = p
        metrics[f'recall_{threshold}mm'] = r
        metrics[f'fscore_{threshold}mm'] = (2 * p * r / (p + r)) if p + r else 0.0
    return metrics


def score(mesh, bb, res, mask, reference, plane, seed, workers):
    # A metric export erroneously tagged as normalized inflates the area by
    # >300,000x. Catch this before constructing the dense barycentric grid.
    if (mesh.bounds[1] < bb[0]).any() or (mesh.bounds[0] > bb[1]).any():
        raise ValueError('Mesh misses DTU BB. Check the scan ID and --mesh-space')
    if mesh.area / RADIUS_MM**2 > 50_000_000:
        raise ValueError('Estimated >50M samples. Check units and crop the mesh to the fixed DTU bounds')
    samples = surface_samples(mesh)
    count = len(samples)
    print(f'Thinning {count:,} samples at {RADIUS_MM} mm', flush=True)
    points = thin(samples, seed)
    del samples
    cropped, seen = prediction_subsets(points, bb, res, mask)
    above = reference @ plane[:3] + plane[3] > 0
    if not len(seen) or not above.any():
        raise ValueError('No observed prediction points or no above-plane reference points')
    print(f'Querying {len(seen):,} observed samples and {above.sum():,} above-plane points', flush=True)
    stats = summarize(distances(seen, reference, workers),
                      distances(reference[above], cropped, workers))
    stats.update(sample_count=count, thinned_count=len(points), cropped_count=len(cropped),
                 reference_count=len(reference))
    return stats


def evaluate(args, report):
    config = None
    if args.run_dir:
        from pyhocon import ConfigFactory
        conf_path = args.run_dir / 'runconf.conf'
        config = ConfigFactory.parse_file(str(conf_path))
        scan_id = config.get_int('dataset.scan_id')
        if config.get_string('dataset.data_dir') != 'DTU' or args.scan_id not in (None, scan_id):
            raise ValueError('DTU scan mismatch in runconf.conf')
        ckpt = args.run_dir / 'checkpoints' / 'ModelParameters' / f'{args.epoch}.pth'
        report.update(run_dir=str(args.run_dir.resolve()), epoch=args.epoch,
                      config_sha256=digest(conf_path), checkpoint_sha256=digest(ckpt))
    else:
        scan_id = args.scan_id
        report.update(mesh=str(args.mesh.resolve()), mesh_space=args.mesh_space,
                      mesh_sha256=digest(args.mesh))
    report['scan_id'] = scan_id
    scale, bb, res, mask = load_geometry(args.data, scan_id)
    report.update(scale_mat_0=scale.tolist(), bb_mm=bb.tolist())
    if config is not None:
        bounds = extraction_bounds(bb, scale)
        report.update(bounds_normalized=bounds.tolist(), resolution=args.resolution,
                      margin_mm=MARGIN_MM, chunk_size=args.chunk_size)
        mesh = checkpoint_mesh(config, ckpt, args, bounds)
        if mesh is None:
            report['no_mesh_count'] = 1
            raise ValueError('No zero crossing inside the fixed DTU extraction bounds')
        mesh.export(args.output / 'surface_normalized.ply')
        mesh.apply_transform(scale)
    else:
        mesh = trimesh.load(args.mesh, process=False)
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
            report['no_mesh_count'] = 1
            raise ValueError('Expected one nonempty mesh')
        if args.mesh_space == 'normalized':
            mesh.apply_transform(scale)
    report.update(vertices=len(mesh.vertices), faces=len(mesh.faces),
                  watertight=bool(mesh.is_watertight))
    if config is not None:
        out_mesh = args.output / 'surface_mm.ply'
        mesh.export(out_mesh)
        report['mesh_sha256'] = digest(out_mesh)
        # Score the persisted coordinates so --mesh can reproduce the score.
        mesh = trimesh.load(out_mesh, process=False)
    if args.extract_only:
        report['status'] = 'extracted'
        return
    base = args.data / 'evaluation'
    gt = base / 'Points' / 'stl' / f'stl{scan_id:03}_total.ply'
    plane = loadmat(base / 'ObsMask' / f'Plane{scan_id}.mat')['P'].reshape(4)
    reference = np.asarray(trimesh.load(gt, process=False).vertices)
    report.update(seed=args.seed, radius_mm=RADIUS_MM, cutoff_mm=CUTOFF_MM,
                  patch_mm=PATCH_MM, reference_sha256=digest(gt), plane=plane.tolist())
    report.update(score(mesh, bb, res, mask, reference, plane, args.seed, args.workers))
    if report['cd_mm'] is None:
        raise ValueError('At least one direction has no distances below the cutoff')
    report['status'] = 'ok'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run-dir', type=Path)
    source.add_argument('--mesh', type=Path)
    parser.add_argument('--epoch', type=int)
    parser.add_argument('--scan-id', type=int)
    parser.add_argument('--mesh-space', choices=('normalized', 'mm'))
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--data', type=Path, default=DATA, help='DTU root containing evaluation/')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolution', type=int, default=256)
    parser.add_argument('--chunk-size', type=int, default=32768)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    if args.mesh and (args.scan_id is None or not args.mesh_space or args.epoch is not None or args.extract_only):
        parser.error('--mesh requires --scan-id and --mesh-space, without --epoch or --extract-only')
    if args.run_dir and (args.epoch is None or args.mesh_space):
        parser.error('--run-dir requires --epoch, without --mesh-space')
    if args.resolution < 2 or args.chunk_size < 1 or args.workers < 1 or args.seed < 0:
        parser.error('Invalid resolution, chunk size, worker count or seed')
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(status='failed', no_mesh_count=0)
    try:
        evaluate(args, report)
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        (args.output / 'geometry.json').write_text(text + '\n', encoding='utf-8')
        print(text)


if __name__ == '__main__':
    main()
