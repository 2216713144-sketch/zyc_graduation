"""Evaluate a single saved Sparis model on its full held-out RGB split.

From the repository root (with the training CUDA build environment active):
    python code/tools/eval_heldout.py --run-dir RUN --epoch 500 --output OUT

Use a separate output for --num-views 1 smoke tests. Repeating an identical
command resumes from verified per-frame JSON records. Scores include misses.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image
from pyhocon import ConfigFactory
from skimage.metrics import structural_similarity
import torch

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
from tools.eval_tnt_baseline import load_cameras


# IDs of the 12 previously previewed frames, fixed before evaluation.
PREVIEWS = {1: (0, 21, 42, 63), 2: (0, 17, 34, 51), 3: (0, 46, 92, 138)}
METRICS = ('psnr_db', 'ssim', 'lpips', 'rgb_l1', 'surface_hit_fraction', 'no_hit_fraction')


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(part)
    return sha.hexdigest()


def atomic_text(path, content):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(content, encoding='utf-8', newline='')
    temp.replace(path)


def save_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


def select_views(count, num_views=None, view_ids=None):
    if view_ids is not None:
        if not view_ids or len(set(view_ids)) != len(view_ids) or min(view_ids) < 0 or max(view_ids) >= count:
            raise ValueError('Expected distinct zero-based test view IDs in range')
        return sorted(view_ids)
    if num_views is None:
        return list(range(count))
    if not 1 <= num_views <= count:
        raise ValueError(f'--num-views must be between 1 and {count}')
    return np.linspace(0, count - 1, num_views).round().astype(int).tolist()


def read_split(scene, size, manifest_entry):
    """Check original names, decoded pixels, camera indices and world transform."""
    test = scene / 'test'
    names = [i['name'] for i in json.loads((scene / 'metadata.json').read_text('utf-8'))['images']]
    frames = json.loads((test / 'frames.json').read_text('utf-8'))
    files = sorted(frames)
    originals = names + [frames[f] for f in files]
    if len(set(originals)) != len(originals):
        raise ValueError('Duplicate original RGB names in training/test data')
    if (not names or not files or manifest_entry['training_views'] != len(names)
            or manifest_entry['held_out_views'] != len(files)
            or tuple(manifest_entry['image_size_hw']) != tuple(size)):
        raise ValueError('Image dimensions or train/test counts disagree with the manifest')
    pixel_hashes, cam_hashes = [], []
    for folder, count in ((scene, len(names)), (test, len(files))):
        expected = [f'{i:06d}_rgb.png' for i in range(count)]
        if sorted(p.name for p in folder.glob('*_rgb.png')) != expected or (folder == test and files != expected):
            raise ValueError(f'Unexpected RGB filenames or indices in {folder}')
        for name in expected:
            with Image.open(folder / name) as image:
                if image.size != tuple(reversed(size)):
                    raise ValueError(f'Unexpected image size for {folder / name}')
                pixel_hashes.append(hashlib.sha256(image.convert('RGB').tobytes()).hexdigest())
        cam_path = folder / 'cameras.npz'
        with np.load(cam_path) as cams:
            if folder == scene:
                scale = cams['scale_mat_0']
            for i in range(count):
                world = cams[f'world_mat_{i}']
                current_scale = cams[f'scale_mat_{i}']
                if (world.shape != (4, 4) or current_scale.shape != (4, 4)
                        or not np.isfinite(world).all() or not np.isfinite(current_scale).all()
                        or not np.allclose(current_scale, scale, atol=1e-6, rtol=1e-6)):
                    raise ValueError(f'Invalid camera or mismatched normalization at {cam_path} [{i}]')
                cam_hashes.append(hashlib.sha256(world[:3].astype('<f8').tobytes()).hexdigest())
    if len(set(pixel_hashes)) != len(originals):
        raise ValueError('Duplicate decoded RGB pixels in training/test data')
    if len(set(cam_hashes)) != len(originals):
        raise ValueError('Duplicate projection matrices in training/test data')
    _, poses, _ = load_cameras(scene / 'cameras.npz', len(names))
    intrinsics, targets, _ = load_cameras(test / 'cameras.npz', len(files))
    centers = np.stack([pose[:3, 3].numpy() for pose in poses])
    if not np.isfinite(centers).all() or not all(torch.isfinite(x).all() for x in intrinsics + targets):
        raise ValueError('Invalid camera decompositions')
    nearest = [int(np.argmin(np.linalg.norm(centers - p[:3, 3].numpy(), axis=1))) for p in targets]
    split = dict(train_names=names, test_frames=frames, nearest_train_idx=nearest,
                 rgb_sha256=pixel_hashes, camera_sha256=cam_hashes, scale_mat=scale.tolist())
    return split, intrinsics, targets


def make_lpips(device):
    """Load only cached official weights. Do not start a download during evaluation."""
    import lpips
    base = Path(torch.hub.get_dir()) / 'checkpoints' / 'alexnet-owt-7be5be79.pth'
    head = Path(lpips.__file__).parent / 'weights' / 'v0.1' / 'alex.pth'
    if not base.is_file() or not head.is_file():
        raise FileNotFoundError(f'LPIPS requires cached weights {base} and {head}. '
                                'Use --skip-lpips only for partial evaluation.')
    base_hash = digest(base)
    if not base_hash.startswith('7be5be79'):
        raise ValueError(f'Unexpected AlexNet weights at {base}')
    metric = lpips.LPIPS(net='alex', version='0.1', model_path=str(head), verbose=False)
    metric.to(device).eval().requires_grad_(False)
    return metric, dict(package=version('lpips'), torchvision=version('torchvision'),
                        net='alex', version='0.1', device=device, alexnet_sha256=base_hash,
                        calibration_sha256=digest(head))


def image_scores(pred, gt, lpips_metric=None, device='cpu'):
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError('Expected matching H x W x 3 RGB images')
    for rgb in (pred, gt):
        if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError('Expected finite RGB intensities in [0,1]')
    diff = pred.astype(np.float64) - gt
    mse = float(np.mean(diff ** 2))
    ssim = structural_similarity(gt, pred, channel_axis=-1, data_range=1.0, win_size=11,
                                 gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    perceptual = None
    if lpips_metric is not None:
        with torch.inference_mode():
            pair = torch.from_numpy(np.stack([pred, gt])).permute(0, 3, 1, 2).contiguous()
            pair = pair.to(device=device, dtype=torch.float32) * 2 - 1
            perceptual = float(lpips_metric(pair[:1], pair[1:]).item())
    # Same 100 dB cap as eval_tnt_baseline for exactly matching images.
    return dict(psnr_db=-10 * math.log10(max(mse, 1e-10)), ssim=float(ssim),
                lpips=perceptual, rgb_l1=float(np.abs(diff).mean()))


def first_hits(z, sdf):
    """First positive distance along each unit ray. Misses remain +inf."""
    a, b = sdf[:, :-1], sdf[:, 1:]
    t0, t1 = z[:, :-1], z[:, 1:]
    valid = ((a < 0) != (b < 0)) & (t1 > t0)
    t = t0 + a / torch.where(valid, a - b, 1.) * (t1 - t0)
    crossing = torch.where(valid & (t > 0), t, torch.inf).amin(dim=1)
    exact = torch.where((sdf == 0) & (z > 0), z, torch.inf).amin(dim=1)
    return torch.minimum(crossing, exact)


def render(model, intrinsics, pose, nearest, size, chunk_size):
    """Match base renderer RGB and compute first-hit statistics from the same rays."""
    h, w = size
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    uv = torch.from_numpy(np.stack((xx, yy), axis=-1).reshape(-1, 2)).cuda()
    inp = {'intrinsics': intrinsics[None].cuda(), 'pose': pose[None].cuda()}
    code = torch.tensor([nearest], device='cuda')
    rgb, hits, finite = [], [], []
    for part in uv.split(chunk_size):
        # get_outputs differentiates with respect to position even at inference.
        with torch.enable_grad():
            out = model({**inp, 'uv': part[None]}, code)
        z, sdf = out['z_vals'].detach(), out['sdf'].detach()
        rgb.append(out['rgb_values'].detach())
        hits.append(first_hits(z, sdf))
        finite.append(torch.isfinite(z).all() & torch.isfinite(sdf).all())
        del out
    if not torch.stack(finite).all():
        raise ValueError('Non-finite SDF or sampled distance')
    image = torch.cat(rgb).cpu().numpy().reshape(h, w, 3)
    if not np.isfinite(image).all():
        raise ValueError('Non-finite RGB prediction')
    distances = torch.cat(hits)
    hit_count = int(torch.isfinite(distances).sum().item())
    hit_fraction = hit_count / (h * w)
    return image.clip(0., 1.), dict(surface_hit_fraction=hit_fraction, no_hit_fraction=1. - hit_fraction,
                                    texture_fallback_fraction=None)


def load_model(conf, checkpoint, epoch):
    from utils.general import get_class
    ckpt = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if ckpt['epoch'] != epoch:
        raise ValueError(f'Epoch mismatch for {checkpoint}')
    model = get_class(conf.get_string('train.model_class'))(conf=conf['model'])
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    return model.cuda().eval().requires_grad_(False)


def write_summary(output, rows, expected, total, family, scan_id, epoch):
    def means(items):
        if not items:
            return None
        return {k: float(np.mean([r[k] for r in items])) if items[0][k] is not None else None
                for k in METRICS}

    unseen = [r for r in rows if not r['previously_previewed']]
    summary = dict(dataset=family, scan_id=scan_id, epoch=epoch,
                   complete=len(rows) == len(expected), full_split=len(rows) == total,
                   evaluated_views=len(rows), requested_views=len(expected), available_views=total,
                   mean=means(rows), unpreviewed_views=len(unseen), mean_unpreviewed=means(unseen),
                   lpips_available=rows[0]['lpips'] is not None,
                   texture_fallback_fraction=None,
                   fallback_note='Base renderer only. No-hit fraction is a geometric lower bound '
                                 'for forced fallback in a later texture model.')
    csv_text = io.StringIO(newline='')
    writer = csv.DictWriter(csv_text, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(output / 'per_view.csv', csv_text.getvalue())
    save_json(output / 'summary.json', summary)
    return summary


def evaluate(args):
    run = args.run_dir.resolve()
    output = args.output.resolve()
    cfg_path = run / 'runconf.conf'
    conf = ConfigFactory.parse_file(str(cfg_path))
    checkpoint = run / 'checkpoints' / 'ModelParameters' / f'{args.epoch}.pth'
    family, scan_id = conf.get_string('dataset.data_dir'), conf.get_int('dataset.scan_id')
    size = tuple(conf.get_list('dataset.img_res'))
    manifest = json.loads(args.manifest.read_text('utf-8-sig'))
    matches = [d for d in manifest['scenes'] if (d['dataset'], d['scan_id']) == (family, scan_id)]
    if len(matches) != 1 or not matches[0].get('held_out_views'):
        raise ValueError(f'Expected exactly one held-out split for {family}/scan{scan_id}')
    scene = ROOT / matches[0]['path']
    split, intr, poses = read_split(scene, size, matches[0])
    files = sorted(split['test_frames'])
    selected = select_views(len(files), args.num_views, args.view_ids)
    preview = PREVIEWS.get(scan_id, ()) if family == 'TanksAndTemples' else ()
    if args.chunk_size < 1:
        raise ValueError('chunk size must be positive')
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    metric, metric_spec = (None, None) if args.skip_lpips else make_lpips(args.lpips_device)
    sources = ('tools/eval_heldout.py', 'tools/eval_tnt_baseline.py', 'model/network.py',
               'model/embedder.py', 'model/density.py', 'model/ray_sampler.py', 'utils/rend_util.py')
    protocol = dict(dataset=family, scan_id=scan_id, run_dir=str(run), epoch=args.epoch, size=list(size),
                    config_sha256=digest(cfg_path), checkpoint_sha256=digest(checkpoint),
                    sources_sha256={p: digest(CODE / p) for p in sources}, split=split,
                    selected=selected, seed=args.seed, chunk_size=args.chunk_size,
                    torch=version('torch'), skimage=version('scikit-image'), lpips=metric_spec)
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / 'manifest.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text('utf-8')) != protocol:
            raise ValueError(f'Evaluation inputs changed. Use a new output folder instead of {output}')
    elif any(output.iterdir()):
        raise ValueError(f'Refusing to mix with untracked results in {output}')
    else:
        save_json(protocol_path, protocol)
    records = output / 'views'
    records.mkdir(exist_ok=True)
    rows, model = [], None
    for idx in selected:
        filename = files[idx]
        nearest = split['nearest_train_idx'][idx]
        info = dict(test_idx=idx, test_file=filename, orig_name=split['test_frames'][filename],
                    nearest_train_idx=nearest, source_name=split['train_names'][nearest],
                    previously_previewed=idx in preview)
        path = records / f'{idx:06d}.json'
        if path.is_file():
            row = json.loads(path.read_text('utf-8'))
            if (any(row[k] != v for k, v in info.items())
                    or any(not math.isfinite(row[k]) for k in METRICS if k != 'lpips')
                    or (row['lpips'] is None) != args.skip_lpips):
                raise ValueError(f'Invalid saved record {path}')
        else:
            if model is None:
                # The project's CUDA extension uses a build path relative to code/.
                os.chdir(CODE)
                model = load_model(conf, checkpoint, args.epoch)
            pred, stats = render(model, intr[idx], poses[idx], nearest, size, args.chunk_size)
            with Image.open(scene / 'test' / filename) as image:
                gt = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.
            row = {**info, **image_scores(pred, gt, metric, args.lpips_device), **stats}
            save_json(path, row)
        rows.append(row)
        summary = write_summary(output, rows, selected, len(files), family, scan_id, args.epoch)
        print(f"{family}/scan{scan_id} {len(rows)}/{len(selected)} test={idx} "
              f"PSNR={row['psnr_db']:.3f} SSIM={row['ssim']:.4f} LPIPS={row['lpips']}", flush=True)
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--epoch', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/reconstruction_dataset.json')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--chunk-size', type=int, default=1024)
    parser.add_argument('--lpips-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--skip-lpips', action='store_true', help='Partial scores only; LPIPS will be null.')
    select = parser.add_mutually_exclusive_group()
    select.add_argument('--num-views', type=int, help='Preview N evenly spaced views; default all.')
    select.add_argument('--view-ids', nargs='+', type=int, help='Preview selected zero-based test IDs.')
    return parser.parse_args()


if __name__ == '__main__':
    evaluate(parse_args())
