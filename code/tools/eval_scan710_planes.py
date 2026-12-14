"""Compare reconstructed plane coverage and axial offset against scan710 reference depth."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import torch

from compare_scan710_200 import ARMS, read_runs, summarize_training
from datasets.mono_plane import camera_z_rays, load_regions
from utils.general import get_class


def ray_intersections(model, rays, reference, center, scale, max_meters):
    """Find the first hit and report any crossing within 5 cm of the reference."""
    depths = torch.as_tensor(np.arange(0.05, max_meters + 0.01, 0.01), dtype=torch.float32, device='cuda')
    origin = torch.as_tensor(center, dtype=torch.float32, device='cuda')
    found, near_ref = [], []
    depth_ref = torch.as_tensor(reference, dtype=torch.float32, device='cuda')
    with torch.no_grad():
        for start in range(0, len(rays), 128):
            dirs = torch.as_tensor(rays[start:start + 128], dtype=torch.float32, device='cuda')
            points = origin + dirs[:, None, :] * (depths[None, :, None] / scale)
            sdf = model.implicit_network(points.reshape(-1, 3))[:, 0].reshape(len(dirs), -1)
            a, b = sdf[:, :-1], sdf[:, 1:]
            changes = (a < 0) != (b < 0)
            denominator = torch.where(changes, a - b, 1.)
            candidates = depths[:-1] + a / denominator * (depths[1:] - depths[:-1])
            ref = depth_ref[start:start + len(dirs), None]
            near_ref.append((changes & (torch.abs(candidates - ref) <= 0.05)).any(dim=1).cpu().numpy())
            index = changes.to(torch.int32).argmax(dim=1)
            hit = candidates[torch.arange(len(dirs), device='cuda'), index]
            hit = torch.where(changes.any(dim=1), hit, torch.nan)
            found.append(hit.cpu().numpy())
    return np.concatenate(found), np.concatenate(near_ref)


def summarize(reference, hits, baseline, mask):
    if not mask.any():
        return {'count': 0}
    offset = hits[mask] - reference[mask]
    valid = np.isfinite(offset)
    covered = valid & (np.abs(offset) <= 0.05)
    base = baseline[mask] - reference[mask]
    base_covered = np.isfinite(base) & (np.abs(base) <= 0.05)
    recovered = covered & ~base_covered
    true_hole = ~np.isfinite(base)
    result = dict(count=len(offset), within_5cm=int(covered.sum()), within_5cm_fraction=float(covered.mean()),
                  no_hit=int((~valid).sum()), misplaced=int((valid & ~covered).sum()),
                  recovered_vs_baseline=int(recovered.sum()), recovered_no_hit=int((recovered & true_hole).sum()),
                  lost_vs_baseline=int((base_covered & ~covered).sum()))
    if valid.any():
        result.update(median_signed_cm=float(np.median(offset[valid]) * 100),
                      median_absolute_cm=float(np.median(np.abs(offset[valid])) * 100))
    return result


def plot_errors(dataset, samples, predictions, root):
    fig, axes = plt.subplots(len(samples), 4, figsize=(12, 2.9 * len(samples)), layout='constrained')
    colors = ListedColormap(['#255085', '#2A9D69', '#CB5B38', '#263039'])
    for row, sample in enumerate(samples):
        view, ids, reference = sample['view'], sample['ids'], sample['reference']
        h, w = dataset.img_res
        y, x = np.divmod(ids, w)
        y0, y1, x0, x1 = max(0, y.min() - 10), min(h, y.max() + 11), max(0, x.min() - 10), min(w, x.max() + 11)
        rgb = dataset.rgb_images[view].numpy().reshape(h, w, 3)[y0:y1, x0:x1]
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f'{sample["region"]}, view {view:02}')
        for col, name in enumerate(predictions, 1):
            pred = predictions[name][row]
            err = pred - reference
            category = np.where(~np.isfinite(pred), 3, np.where(err < -0.05, 0, np.where(err > 0.05, 2, 1)))
            axes[row, col].imshow(rgb, alpha=0.42)
            axes[row, col].scatter(x - x0, y - y0, c=category, cmap=colors,
                                   norm=BoundaryNorm(np.arange(-0.5, 4), 4), s=2.8, linewidths=0)
            axes[row, col].set_title(ARMS[name])
    for ax in axes.flat:
        ax.set_axis_off()
    fig.suptitle('First reconstructed surface vs. reference depth\n'
                 'Blue: too near · Green: within 5 cm · Orange: too far · Dark gray: no surface found')
    fig.savefig(root / 'plane_reference_comparison.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    root = args.experiment.resolve()
    runs = read_runs(root)
    torch.set_num_threads(1)
    cls = get_class(runs['off']['config'].get_string('train.dataset_class'))
    model_class = get_class(runs['off']['config'].get_string('train.model_class'))
    data = cls(**runs['verified']['config']['dataset'])
    plan_conf = runs['verified_plane']['config']['dataset']
    scene = Path(data.instance_dir)
    for entry in json.loads((root / 'data_manifest.json').read_text(encoding='utf-8-sig')):
        actual = sha256((scene / entry['file']).read_bytes()).hexdigest()
        if actual.upper() != entry['sha256'].upper():
            raise ValueError(f'Input changed after experiment: {entry["file"]}')
    plan_data = cls(**plan_conf)
    plane_stats = plan_data.mono_plane_stats
    added_pixels = [(a.numpy().ravel() > 0.5) & ~(b.numpy().ravel() > 0.5)
                    for a, b in zip(plan_data.mono_valid_images, data.mono_valid_images)]
    added_depths = [np.where(mask, d.numpy().ravel(), np.nan)
                    for mask, d in zip(added_pixels, plan_data.mono_depth_images)]
    del plan_data
    scale_matrix = data.get_scale_mat()
    scale = float(scale_matrix[0, 0])
    if scale <= 0 or not np.allclose(scale_matrix[:3, :3], np.eye(3) * scale):
        raise ValueError('Expected a uniform scene scale for this metric-depth evaluation.')
    regions = load_regions(plan_conf['mono_plane_regions'], 710, data.img_res, len(data))
    h, w = data.img_res
    grid = np.zeros((h, w), dtype=bool)
    grid[2::5, 2::5] = True
    samples = []
    for region, masks in regions.items():
        for i, roi in masks.items():
            d = np.load(scene / 'depth' / f'{i:06d}.npy')
            if d.shape != (h, w):
                raise ValueError(f'Reference depth dimensions differ in view {i}.')
            d = d.ravel()
            ids = np.flatnonzero(roi & grid.ravel() & np.isfinite(d) & (d > 0))
            confidence = data.match_dicts[i]['certainty'].numpy().ravel()
            verified = data.mono_valid_images[i].numpy().ravel() > 0.5
            samples.append(dict(region=region, view=i, ids=ids, reference=d[ids],
                                unconfirmed=(confidence[ids] < 0.5) & ~verified[ids], added=added_pixels[i][ids],
                                plane_meters=added_depths[i][ids] * scale))
    max_meters = max(float(s['reference'].max()) for s in samples) + 0.5

    predictions, any_near = {}, {}
    for name, run in runs.items():
        model = model_class(conf=run['config']['model']).cuda().eval()
        ckpt = torch.load(run['path'] / 'checkpoints' / 'ModelParameters' / '200.pth',
                          weights_only=True, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        answers, hidden = [], []
        for sample in samples:
            i = sample['view']
            pose = data.pose_all[i].numpy()
            rays = camera_z_rays(sample['ids'], w, data.intrinsics_all[i].numpy(), pose)
            first, has_near = ray_intersections(model, rays, sample['reference'], pose[:3, 3], scale, max_meters)
            answers.append(first)
            hidden.append(has_near)
        predictions[name] = answers
        any_near[name] = np.concatenate(hidden)
        print(f'Evaluated {name} on {sum(len(s["ids"]) for s in samples)} common reference pixels.', flush=True)
        del model

    ref = np.concatenate([s['reference'] for s in samples])
    outputs = {name: np.concatenate(values) for name, values in predictions.items()}
    result = {'reference': 'Local paired depth/*.npy, in meters; excluded from plane fits and training',
              'sampling_stride_px': 5, 'surface_search_max_m': max_meters, 'coverage_tolerance_m': 0.05,
              'plane_fit': plane_stats, 'plane_targets_vs_reference': {}, 'metrics': {}}
    plane_targets = np.concatenate([s['plane_meters'] for s in samples])
    for region in regions:
        in_region = np.concatenate([np.full(len(s['ids']), s['region'] == region) for s in samples])
        unconfirmed = np.concatenate([s['unconfirmed'] for s in samples])
        added = np.concatenate([s['added'] for s in samples])
        result['plane_targets_vs_reference'][region] = summarize(ref, plane_targets, plane_targets, in_region & added)
        slices = {'whole_region': in_region, 'weak_unconfirmed': in_region & unconfirmed,
                  'plane_added_only': in_region & added}
        table = result['metrics'][region] = {}
        for subset, mask in slices.items():
            table[subset] = {}
            for name, values in outputs.items():
                stats = table[subset][name] = summarize(ref, values, outputs['off'], mask)
                if mask.any():
                    stats['any_surface_within_5cm'] = int((any_near[name] & mask).sum())
                    assert stats['any_surface_within_5cm'] >= stats['within_5cm']
    result['training_mean_last_20_epochs'] = summarize_training(runs, root)
    (root / 'plane_comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    plot_errors(data, samples, predictions, root)


if __name__ == '__main__':
    main()
