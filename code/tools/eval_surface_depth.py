"""Score first SDF intersections against paired ScanNet camera-z depth (metres).

From the repository root in the training environment:
  python code/tools/eval_surface_depth.py --run-dir RUN --epoch 200 --output OUT --seed 7
Use --roi-only to replay the scan710 polygons, --baseline OUT to report paired
changes, or --views 4 9 13 --stride 25 for a quick development check.
"""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from pyhocon import ConfigFactory
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / 'code'
sys.path.insert(0, str(CODE))
from datasets.mono_plane import camera_z_rays, load_regions
from utils.rend_util import load_K_Rt_from_P


def uniform_scale(matrix):
    s = float(matrix[0, 0])
    if not (np.isfinite(matrix).all() and s > 0
            and np.allclose(matrix[:3, :3], s * np.eye(3))
            and np.allclose(matrix[3], [0, 0, 0, 1])):
        raise ValueError('Expected uniform positive camera scale and translation')
    return s


def collect_samples(scene, scan, shape, n_views, views, stride, max_cm, regions, roi_only):
    """Build the fixed, model-independent denominator before querying the SDF."""
    h, w = shape
    grid = np.zeros(shape, dtype=bool)
    grid[2 % stride::stride, 2 % stride::stride] = True
    frames = []
    cameras = {}
    with np.load(scene / 'cameras.npz') as cam:
        scale_matrix = cam['scale_mat_0']
        scale = uniform_scale(scale_matrix)
        for i in range(n_views):
            if not np.allclose(scale_matrix, cam[f'scale_mat_{i}']):
                raise ValueError(f'Inconsistent camera scale matrix in view {i}')
            if i not in views:
                continue
            P = (cam[f'world_mat_{i}'] @ scale_matrix)[:3, :4].astype(np.float32)
            if not np.isfinite(P).all():
                raise ValueError(f'Invalid camera in view {i}')
            cameras[i] = load_K_Rt_from_P(None, P)
            depth = np.load(scene / 'depth' / f'{i:06d}.npy')
            with np.load(scene / 'match_roma' / f'match_dict_{i}.npz') as match:
                c = match['certainty']
            if depth.shape != (h, w) or c.size != h*w or not np.isfinite(c).all():
                raise ValueError(f'Invalid paired depth or match confidence in view {i}')
            valid = grid & np.isfinite(depth) & (depth >= 0.05) & (depth <= max_cm / 100)
            ids = np.flatnonzero(valid).astype(np.int32)
            frame = dict(view=np.full(len(ids), i, dtype=np.int32), pixel_id=ids,
                         reference_m=depth.ravel()[ids], weak=c.ravel()[ids] < 0.5)
            inside = np.zeros(len(ids), dtype=bool)
            annotated = False
            for name, masks in regions.items():
                mask = masks[i][ids] if i in masks else np.zeros(len(ids), dtype=bool)
                frame[f'roi/{name}'] = mask
                inside |= mask
                annotated |= i in masks
            if regions:
                # Other views have unknown plane labels. Never call them non-planar.
                frame['roi_inside'] = inside
                frame['roi_outside'] = ~inside & annotated
            if roi_only:
                frame = {k: v[inside] for k, v in frame.items()}
            frames.append(frame)
    samples = {k: np.concatenate([f[k] for f in frames]) for k in frames[0]}
    if not len(samples['pixel_id']):
        raise ValueError('No valid reference pixels in requested evaluation')
    return samples, cameras, scale


@torch.no_grad()
def first_hits(sdf, rays, center, scale, max_cm=1000, device='cuda', ray_batch=1024, slab=64):
    """March in 1 cm axial steps. Overlap slabs by one sample and retire hit rays."""
    dirs = torch.as_tensor(rays, dtype=torch.float32, device=device)
    center = torch.as_tensor(center, dtype=torch.float32, device=device)
    depths = torch.arange(5, max_cm + 1, dtype=torch.float32, device=device) / 100
    hits = torch.full((len(dirs),), torch.nan, device=device)
    finite = torch.tensor(True, device=device)
    for lo in range(0, len(dirs), ray_batch):
        active = torch.arange(lo, min(lo + ray_batch, len(dirs)), device=device)
        for start in range(0, len(depths) - 1, slab):
            z = depths[start:start + slab + 1]
            xyz = center + dirs[active, None, :] * (z[None, :, None] / scale)
            values = sdf(xyz.reshape(-1, 3))[:, 0].reshape(len(active), len(z))
            finite &= torch.isfinite(values).all()
            left, right = values[:, :-1], values[:, 1:]
            crossed = ((left < 0) != (right < 0)) | (left == 0) | (right == 0)
            has_hit, col = crossed.to(torch.int32).max(dim=1)
            found = has_hit.bool()
            row = torch.arange(len(active), device=device)
            a, b = left[row, col], right[row, col]
            t = a / torch.where(a == b, torch.ones_like(a), a - b)
            candidate = z[col] + t * (z[col + 1] - z[col])
            hits[active[found]] = candidate[found]
            active = active[~found]
            if not len(active):
                break
    if not finite.item():
        raise ValueError('Non-finite SDF prediction')
    return hits.cpu().numpy()


def summarize(reference, hits, baseline=None):
    error = hits - reference
    hit = np.isfinite(error)
    correct = hit & (np.abs(error) <= 0.05)
    n = len(error)
    stats = dict(count=n, within_5cm=int(correct.sum()), no_hit=int((~hit).sum()),
                 misplaced=int((hit & ~correct).sum()))
    for k in ('within_5cm', 'no_hit', 'misplaced'):
        stats[k + '_fraction'] = stats[k] / n if n else None
    stats['median_signed_cm'] = float(np.median(error[hit]) * 100) if hit.any() else None
    stats['median_absolute_cm'] = float(np.median(np.abs(error[hit])) * 100) if hit.any() else None
    if baseline is not None:
        old = np.abs(baseline - reference) <= 0.05
        stats.update(recovered_vs_baseline=int((correct & ~old).sum()),
                     recovered_no_hit=int((correct & ~np.isfinite(baseline)).sum()),
                     lost_vs_baseline=int((old & ~correct).sum()),
                     delta_coverage_pp=float(100 * (correct.mean() - old.mean())) if n else None)
    return stats


def paired_baseline(directory, digest, count):
    if directory is None:
        return None
    with np.load(directory / 'samples.npz') as archive:
        hits = archive['hit_m']
        if archive['sample_sha256'].item() != digest or hits.shape != (count,):
            raise ValueError('Baseline and evaluation must use identical scene, cameras, pixels and protocol')
    return hits


def load_run(directory, epoch, expected_scan):
    conf = ConfigFactory.parse_file(str(directory / 'runconf.conf'))
    scan = conf.get_int('dataset.scan_id')
    if expected_scan is not None and scan != expected_scan:
        raise ValueError(f'Expected scan{expected_scan}, runconf specifies scan{scan}')
    if conf.get_string('dataset.data_dir') != 'ScanNet' or conf.get_string('dataset.center_crop_type') != 'no_crop':
        raise ValueError('This evaluation requires ScanNet paired depths and no_crop cameras')
    if conf.get_string('train.model_class') != 'model.network.MonoSDFNetwork':
        raise ValueError('Unsupported network class')
    parent = directory.parent.name
    if parent.rsplit('_', 1)[-1].isdigit() and not parent.endswith(f'_{scan}'):
        raise ValueError(f'Run directory {parent} conflicts with scan{scan}')
    path = directory / 'checkpoints' / 'ModelParameters' / f'{epoch}.pth'
    if not path.is_file():
        raise FileNotFoundError(path)
    return conf, scan, path


def evaluate(args):
    run = args.run_dir.resolve()
    output = args.output.resolve()
    conf, scan, checkpoint = load_run(run, args.epoch, args.scan_id)
    shape = tuple(conf.get_list('dataset.img_res'))
    scene = ROOT / 'data' / 'ScanNet' / f'scan{scan}'
    n = len(list(scene.glob('*_rgb.png')))
    if not n:
        raise ValueError(f'No ScanNet training frames in {scene}')
    views = list(range(n)) if args.views is None else sorted(args.views)
    if len(set(views)) != len(views) or min(views) < 0 or max(views) >= n:
        raise ValueError('Expected unique, in-range view IDs')
    roi = args.regions
    if roi is None and scan == 710:
        roi = CODE / 'confs' / 'scan710_plane_regions.json'
    regions = load_regions(roi, scan, shape, n) if roi else {}
    if args.roi_only and not regions:
        raise ValueError('--roi-only requires region annotations')
    max_cm = round(args.max_depth_m * 100)
    if args.stride < 1 or max_cm < 6 or abs(max_cm / 100 - args.max_depth_m) > 1e-7:
        raise ValueError('Use a positive stride and a depth ceiling in whole cm (at least 6 cm)')
    if args.baseline and output == args.baseline.resolve():
        raise ValueError('Use a separate output directory for comparisons')
    samples, cameras, scale = collect_samples(scene, scan, shape, n, views, args.stride, max_cm, regions, args.roi_only)
    reference = samples['reference_m']
    protocol = dict(dataset='ScanNet', scan_id=scan, views=views, img_res=shape, scale_m_per_unit=scale,
                    min_depth_m=0.05, max_depth_m=max_cm / 100, step_m=0.01, stride=args.stride,
                    offset=2 % args.stride, tolerance_m=0.05, weak_below=0.5, roi_only=args.roi_only,
                    regions_sha256=sha256(roi.read_bytes()).hexdigest() if roi else None,
                    cameras_sha256=sha256((scene / 'cameras.npz').read_bytes()).hexdigest())
    digest = sha256(json.dumps(protocol, sort_keys=True).encode())
    for key, arr in sorted(samples.items()):
        digest.update(key.encode())
        digest.update(arr.tobytes())
    sample_hash = digest.hexdigest()
    baseline = paired_baseline(args.baseline, sample_hash, len(reference))
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['epoch'] != args.epoch or state.get('scan_id', scan) != scan:
        raise ValueError('Checkpoint metadata conflicts with requested run')
    # The repository's CUDA extension expects its build cache under code/.
    cwd = Path.cwd()
    try:
        os.chdir(CODE)
        from model.network import MonoSDFNetwork
        model = MonoSDFNetwork(conf=conf['model'])
    finally:
        os.chdir(cwd)
    model.load_state_dict(state['model_state_dict'], strict=True)
    model.cuda().eval().requires_grad_(False)
    hits = np.full_like(reference, np.nan)
    for i in views:
        select = samples['view'] == i
        if not select.any():
            continue
        K, pose = cameras[i]
        rays = camera_z_rays(samples['pixel_id'][select], shape[1], K, pose)
        hits[select] = first_hits(model.implicit_network, rays, pose[:3, 3], scale, max_cm)
        print(f'scan{scan} view {i}: {select.sum()} reference pixels', flush=True)

    masks = {'all': np.ones(len(reference), dtype=bool), 'weak': samples['weak']}
    masks.update({k: v for k, v in samples.items() if k.startswith('roi')})
    rows, metrics = [], {}
    for name, subset in masks.items():
        def score(mask):
            return summarize(reference[mask], hits[mask], None if baseline is None else baseline[mask])
        metrics[name] = score(subset)
        for i in views:
            mask = subset & (samples['view'] == i)
            if mask.any():
                rows.append(dict(view=i, subset=name, **score(mask)))

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'samples.npz', sample_sha256=sample_hash, hit_m=hits, **samples)
    with (output / 'per_view.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = dict(protocol=protocol, sample_sha256=sample_hash, run_dir=str(run), epoch=args.epoch,
                  seed=args.seed, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                  runconf_sha256=sha256((run / 'runconf.conf').read_bytes()).hexdigest(),
                  baseline=str(args.baseline.resolve()) if args.baseline else None, metrics=metrics)
    (output / 'geometry.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--epoch', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--scan-id', type=int, help='Assert this scene ID against runconf.conf.')
    p.add_argument('--regions', type=Path, help='Polygon file. scan710 uses the repository polygons by default.')
    p.add_argument('--roi-only', action='store_true', help='Restrict the denominator to annotated pixels.')
    p.add_argument('--views', type=int, nargs='+', help='Zero-based view subset. Default: every training view.')
    p.add_argument('--stride', type=int, default=5, help='Pixel grid spacing. Use 1 for dense samples.')
    p.add_argument('--max-depth-m', type=float, default=10.0)
    p.add_argument('--baseline', type=Path, help='Previous evaluator output directory for paired comparisons.')
    evaluate(p.parse_args())


if __name__ == '__main__':
    main()
