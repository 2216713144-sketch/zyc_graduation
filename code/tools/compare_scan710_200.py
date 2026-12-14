"""Summarize paired ScanNet scan710 runs and evaluate their epoch-200 models."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pyhocon import ConfigFactory
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.mono_align import tri_points_to_cam_z
from utils.general import get_class
from utils.plots import get_surface_trace


ARMS = {'off': 'Sparis', 'uniform': 'Uniform mono', 'gated': 'Confidence gated',
        'verified': 'Cross-view verified', 'verified_random': 'Matched random',
        'verified_plane': 'Verified + plane fill'}
METRICS = {
    'Statistics/psnr': 'Training PSNR (dB)',
    'Loss/color_loss': 'Training RGB L1',
    'Loss/tri_depth_loss': 'Triangulation loss',
    'Loss/reproj_loss': 'Reprojection loss',
    'Loss/mono_depth_weighted': 'Weighted mono loss',
    'Statistics/mono_active_fraction': 'Active mono-ray fraction',
    'Statistics/lr1': 'MLP learning rate',
}


def read_runs(root):
    state = json.loads((root / 'status.json').read_text(encoding='utf-8-sig'))
    if state['status'] != 'complete':
        raise RuntimeError('All requested runs must finish before evaluation.')
    runs = {}
    common = None
    for arm in state['run_order']:
        path = Path(state['arms'][arm]['directory'])
        config = ConfigFactory.parse_file(str(path / 'runconf.conf'))
        baseline_controls = (config['train'], config['model'], config['plot'],
                             {k: v for k, v in config['loss'].items() if not k.startswith('mono_')},
                             {k: v for k, v in config['dataset'].items()
                              if k != 'use_mono_depth' and not k.startswith(('mono_verify_', 'mono_plane_'))})
        if common is None:
            common = baseline_controls
        if common != baseline_controls:
            raise ValueError(f'Shared training configuration differs for {arm}.')
        checkpoints = path / 'checkpoints'
        hashes = {key: sha256((checkpoints / key / '0.pth').read_bytes()).hexdigest()
                  for key in ('ModelParameters', 'OptimizerParameters', 'SchedulerParameters')}
        end_schedule = torch.load(checkpoints / 'SchedulerParameters' / '200.pth',
                                  weights_only=True, map_location='cpu')
        assert end_schedule['epoch'] == 200 and end_schedule['scheduler_state_dict']['last_epoch'] == 3600
        log = EventAccumulator(str(path / 'plots' / 'logs'), size_guidance={'scalars': 0}).Reload()
        series = {}
        for tag in METRICS:
            events = log.Scalars(tag)
            assert [e.step for e in events] == list(range(1, 3601)), (arm, tag, len(events))
            series[tag] = np.array([e.value for e in events])
            assert np.isfinite(series[tag]).all(), (arm, tag)
        runs[arm] = dict(path=path, config=config, hashes=hashes, series=series)
        print(f'Verified {arm}: 3,600 finite training steps, epoch-200 checkpoint.', flush=True)
    for run in runs.values():
        assert run['hashes'] == runs['off']['hashes'], 'Initial checkpoint hashes differ.'
        assert np.array_equal(run['series']['Statistics/lr1'], runs['off']['series']['Statistics/lr1'])
    if 'verified' in runs:
        if 'gated' in runs:
            assert runs['verified']['config']['loss'] == runs['gated']['config']['loss'], 'Verification must use the same loss.'
        assert runs['verified']['config'].get_bool('dataset.mono_verify_views')
    if 'verified_random' in runs:
        assert runs['verified_random']['config']['loss'] == runs['verified']['config']['loss']
        assert runs['verified_random']['config'].get_bool('dataset.mono_verify_random_control')
    if 'verified_plane' in runs:
        assert runs['verified_plane']['config']['loss'] == runs['verified']['config']['loss']
        assert runs['verified_plane']['config'].get_string('dataset.mono_plane_regions')
    return runs


def render(model, dataset, index, pixels):
    _, sample, _ = dataset[index]
    inputs = {key: sample[key][None].cuda() for key in ('intrinsics', 'pose')}
    image_index = torch.tensor([index], device='cuda')
    rgbs, depths, surfaces = [], [], []
    for part in pixels.split(512):
        inputs['uv'] = sample['uv'][part][None].cuda()
        result = model(inputs, image_index)
        sdf = result['sdf'].detach()
        rgbs.append(result['rgb_values'].detach().cpu().numpy())
        depths.append(result['depth_values'].detach().cpu().numpy().reshape(-1))
        surfaces.append(((sdf > 0).any(dim=-1) & (sdf < 0).any(dim=-1)).cpu().numpy())
    return np.concatenate(rgbs), np.concatenate(depths), np.concatenate(surfaces)


def evaluate(runs, root, mesh_resolution):
    torch.set_num_threads(1)
    conf = runs['off']['config']
    dataset = get_class(conf.get_string('train.dataset_class'))(**conf['dataset'])
    h, w = dataset.img_res
    y, x = np.mgrid[6:h:12, 6:w:12]
    metrics_pixels = torch.from_numpy((y * w + x).ravel())
    verified_pixels = None
    if 'verified' in runs:
        verify_conf = runs['verified']['config']
        verified_data = get_class(verify_conf.get_string('train.dataset_class'))(**verify_conf['dataset'])
        verified_pixels = np.concatenate([v[metrics_pixels].numpy().reshape(-1) > 0.5
                                          for v in verified_data.mono_valid_images])
        del verified_data
    y, x = np.mgrid[3:h:6, 3:w:6]
    preview_pixels = torch.from_numpy((y * w + x).ravel())
    preview_views = (4, 10, 15)
    preview_shape = x.shape
    metrics, previews = {}, {}
    for arm, run in runs.items():
        model = get_class(conf.get_string('train.model_class'))(conf=conf['model']).cuda().eval()
        checkpoint = torch.load(run['path'] / 'checkpoints' / 'ModelParameters' / '200.pth',
                                weights_only=True, map_location='cpu')
        assert checkpoint['epoch'] == 200
        model.load_state_dict(checkpoint['model_state_dict'])
        model.requires_grad_(False)
        squared, absolute, certainty, tri_errors, crossings, per_view = [], [], [], [], [], []
        for i in range(len(dataset)):
            rgb, depth, surface = render(model, dataset, i, metrics_pixels)
            target = dataset.rgb_images[i][metrics_pixels].numpy()
            c = dataset.match_dicts[i]['certainty'][metrics_pixels].numpy().reshape(-1)
            z = tri_points_to_cam_z(dataset.match_dicts[i]['points_A'][metrics_pixels].numpy(),
                                    dataset.pose_all[i].numpy())
            strong = (c > 0.8) & (z > 1e-6) & np.isfinite(z)
            rgb_error = rgb - target
            squared.append(np.square(rgb_error).mean(axis=-1))
            absolute.append(np.abs(rgb_error).mean(axis=-1))
            certainty.append(c)
            tri_errors.append(np.abs(depth[strong] - z[strong]) / z[strong])
            crossings.append(surface)
            per_view.append(float(-10 * np.log10(squared[-1].mean())))
            if i in preview_views:
                pv_rgb, pv_depth, _ = render(model, dataset, i, preview_pixels)
                previews[arm, i] = (pv_rgb.reshape(*preview_shape, 3), pv_depth.reshape(preview_shape))
        squared, absolute, certainty, tri_errors, crossings = map(
            np.concatenate, (squared, absolute, certainty, tri_errors, crossings))
        low = certainty <= 0.5
        assert np.isfinite(squared).all() and np.isfinite(tri_errors).all()
        metrics[arm] = dict(rgb_psnr_db=float(-10 * np.log10(squared.mean())),
                            low_match_rgb_psnr_db=float(-10 * np.log10(squared[low].mean())),
                            rgb_l1=float(absolute.mean()),
                            trusted_tri_depth_absrel=float(tri_errors.mean()),
                            trusted_tri_depth_median_absrel=float(np.median(tri_errors)),
                            low_match_surface_hit_fraction=float(crossings[low].mean()),
                            view_psnr_db=per_view, ray_count=len(squared),
                            low_match_ray_count=int(low.sum()), strong_tri_ray_count=len(tri_errors))
        if verified_pixels is not None:
            for name, mask in (('verified_pixels', verified_pixels), ('rejected_low_match_pixels', low & ~verified_pixels)):
                if mask.any():
                    metrics[arm][f'{name}_count'] = int(mask.sum())
                    metrics[arm][f'{name}_psnr_db'] = float(-10 * np.log10(squared[mask].mean()))
        if mesh_resolution:
            with torch.no_grad():
                mesh = get_surface_trace(str(root), arm, lambda p: model.implicit_network(p)[:, 0],
                                         resolution=mesh_resolution, grid_boundary=conf['plot']['grid_boundary'],
                                         return_mesh=True)
            if mesh is not None:
                mesh.apply_transform(dataset.get_scale_mat())
                mesh.export(root / f'surface_{arm}.ply')
                metrics[arm]['mesh_vertices'] = len(mesh.vertices)
                metrics[arm]['mesh_faces'] = len(mesh.faces)
        print(arm, metrics[arm], flush=True)
        del model
        torch.cuda.empty_cache()
    plot_previews(dataset, preview_pixels, preview_shape, preview_views, previews, runs, root)
    return metrics


def plot_previews(dataset, pixels, shape, views, previews, runs, root):
    ncols = len(runs) + 1
    fig, axes = plt.subplots(len(views) * 2, ncols, figsize=(2.5 * ncols, 10), layout='constrained')
    for row, view in enumerate(views):
        rgb_axes, depth_axes = axes[row * 2:row * 2 + 2]
        rgb_axes[0].imshow(dataset.rgb_images[view][pixels].numpy().reshape(*shape, 3))
        rgb_axes[0].set_title(f'View {view:02d} | Input RGB', fontsize=9)
        depths = [previews[arm, view][1] for arm in runs]
        lo, hi = np.nanpercentile(np.stack(depths), (2, 98))
        if hi <= lo:
            hi = lo + 1e-6
        low = dataset.match_dicts[view]['certainty'][pixels].numpy().reshape(shape) <= 0.5
        depth_axes[0].imshow(low, vmin=0, vmax=1, cmap='gray')
        depth_axes[0].set_title('Low match confidence in white', fontsize=8)
        for j, arm in enumerate(runs, 1):
            rgb, depth = previews[arm, view]
            rgb_axes[j].imshow(rgb.clip(0, 1))
            rgb_axes[j].set_title(ARMS[arm], fontsize=9)
            im = depth_axes[j].imshow(depth, vmin=lo, vmax=hi, cmap='viridis')
        fig.colorbar(im, ax=list(depth_axes[1:]), shrink=0.85, label='Depth in scene coordinates')
    for ax in axes.flat:
        ax.set_axis_off()
    fig.savefig(root / 'paired_render_depth.png', dpi=165)
    plt.close(fig)


def summarize_training(runs, root):
    tags = list(METRICS)[:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.1), layout='constrained')
    for ax, tag in zip(axes.flat, tags):
        for arm in runs:
            y = runs[arm]['series'][tag].reshape(-1, 180).mean(1)
            ax.plot(np.arange(1, len(y) + 1) * 10 - 5, y, label=ARMS[arm])
        ax.set(xlabel='Completed epochs', title=METRICS[tag])
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('scan710 | Training curves, 10-epoch means')
    fig.savefig(root / 'training_comparison.png', dpi=165)
    plt.close(fig)
    return {arm: {label: float(run['series'][tag][-360:].mean()) for tag, label in METRICS.items()}
            for arm, run in runs.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment', type=Path, nargs='?', default=Path('../exp/scan710_ablation_200_s7'))
    parser.add_argument('--mesh-resolution', type=int, default=192)
    args = parser.parse_args()
    root = args.experiment.resolve()
    runs = read_runs(root)
    training = summarize_training(runs, root)
    (root / 'training_summary.json').write_text(json.dumps(training, indent=2), encoding='utf-8')
    evaluation = evaluate(runs, root, args.mesh_resolution)
    result = dict(initial_sha256=runs['off']['hashes'], seed=7, completed_epochs=200,
                  training_mean_last_20_epochs=training, fixed_training_view_samples=evaluation,
                  evaluation_note='The RGB images are training views. Trusted triangulation points are a proxy, not ground truth.')
    (root / 'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
