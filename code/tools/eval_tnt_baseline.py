"""Render held-out test views and export 3D meshes for trained outdoor baseline models."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pyhocon import ConfigFactory
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / 'code'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--experiment',
        type=Path,
        default=REPO_ROOT / 'exp' / 'tnt_baseline_500_s7',
        help='Experiment queue directory containing status.json.',
    )
    parser.add_argument('--num-views', type=int, default=4, help='Number of evenly spaced held-out test views.')
    parser.add_argument('--mesh-resolution', type=int, default=256, help='Marching cubes grid resolution.')
    parser.add_argument('--chunk-size', type=int, default=1024, help='Pixels per rendering forward chunk.')
    return parser.parse_args()


def load_cameras(cam_path, count):
    from utils import rend_util

    intrinsics_list, pose_list = [], []
    with np.load(cam_path) as cam:
        scale_mat_0 = cam['scale_mat_0'].astype(np.float64)
        for i in range(count):
            P = (cam[f'world_mat_{i}'] @ cam[f'scale_mat_{i}'])[:3, :4].astype(np.float32)
            K, pose = rend_util.load_K_Rt_from_P(None, P)
            intrinsics_list.append(torch.from_numpy(K).float())
            pose_list.append(torch.from_numpy(pose).float())
    return intrinsics_list, pose_list, scale_mat_0


def render_view(model, intrinsics, pose, img_res, nearest_train_idx, chunk_size=1024):
    h, w = img_res
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    uv = torch.from_numpy(np.stack((xx, yy), axis=-1).reshape(-1, 2))
    total = h * w

    intr = intrinsics[None].cuda()
    p = pose[None].cuda()
    image_index = torch.tensor([nearest_train_idx], device='cuda')

    rgbs, normals, depths, hits = [], [], [], []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        inputs = {'intrinsics': intr, 'pose': p, 'uv': uv[start:end][None].cuda()}
        out = model(inputs, image_index)
        sdf = out['sdf'].detach()
        rgbs.append(out['rgb_values'].detach().cpu().numpy())
        normals.append(out['normal_map'].detach().cpu().numpy())
        depths.append(out['depth_values'].detach().cpu().numpy().reshape(-1))
        hits.append(((sdf > 0.0).any(dim=-1) & (sdf < 0.0).any(dim=-1)).cpu().numpy())
        del out, sdf

    rgb = np.concatenate(rgbs, axis=0).reshape(h, w, 3).clip(0.0, 1.0)
    normal = ((np.concatenate(normals, axis=0).reshape(h, w, 3) + 1.0) * 0.5).clip(0.0, 1.0)
    depth = np.concatenate(depths, axis=0).reshape(h, w)
    hit_frac = float(np.concatenate(hits, axis=0).mean())
    return rgb, normal, depth, hit_frac


def plot_scene_test_views(scene_label, records, output_path):
    n = len(records)
    fig, axes = plt.subplots(n, 4, figsize=(15.5, 2.55 * n), layout='constrained')
    if n == 1:
        axes = axes[None, :]

    for row, rec in enumerate(records):
        axes[row, 0].imshow(rec['gt_rgb'])
        axes[row, 0].set_title(f"Test {rec['test_idx']:02d} ({rec['orig_name']}) GT", fontsize=9)

        axes[row, 1].imshow(rec['pred_rgb'])
        axes[row, 1].set_title(f"Rendered RGB | PSNR {rec['psnr_db']:.2f} dB", fontsize=9)

        axes[row, 2].imshow(rec['pred_normal'])
        axes[row, 2].set_title(f"Normal | surface hit {rec['surface_hit_fraction']:.1%}", fontsize=9)

        d = rec['pred_depth']
        lo, hi = np.percentile(d, (2, 98))
        if hi <= lo:
            hi = lo + 1e-6
        axes[row, 3].imshow(d, vmin=lo, vmax=hi, cmap='viridis')
        axes[row, 3].set_title(f"Depth (median {np.median(d):.2f})", fontsize=9)

    for ax in axes.flat:
        ax.set_axis_off()
    fig.suptitle(f'{scene_label}: Held-Out Test View Renders', fontsize=12)
    fig.savefig(output_path, dpi=155, bbox_inches='tight')
    plt.close(fig)


def rotation_matrix(azim_deg, elev_deg):
    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    rz = np.array([[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(el), -np.sin(el)], [0.0, np.sin(el), np.cos(el)]])
    return rx @ rz


def plot_mesh_gallery(mesh_entries, output_path):
    n_rows = len(mesh_entries)
    if n_rows == 0:
        return
    view_angles = [
        ('View A (azim -45, elev 25)', -45.0, 25.0),
        ('View B (azim 45, elev 25)', 45.0, 25.0),
        ('View C (azim 135, elev 55)', 135.0, 55.0),
    ]
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 3.8 * n_rows), layout='constrained')
    if n_rows == 1:
        axes = axes[None, :]

    rng = np.random.default_rng(0)
    light_dir = np.array([0.4, -0.5, 0.77], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    for r, item in enumerate(mesh_entries):
        mesh = item['mesh']
        label = item['label']
        if mesh is None or len(mesh.vertices) == 0:
            for c in range(3):
                axes[r, c].text(0.5, 0.5, f'{label}\n(No 0-level surface found)', ha='center', va='center')
                axes[r, c].set_axis_off()
            continue

        verts = np.asarray(mesh.vertices, dtype=np.float64)
        norms = np.asarray(mesh.vertex_normals, dtype=np.float64)
        center = (verts.max(axis=0) + verts.min(axis=0)) * 0.5
        verts_c = verts - center
        scale = max(float(np.linalg.norm(verts_c, axis=1).max()), 1e-6)
        verts_c = verts_c / scale

        if len(verts_c) > 65000:
            sel = rng.choice(len(verts_c), 65000, replace=False)
            verts_c = verts_c[sel]
            norms = norms[sel]

        for c, (vtitle, az, el) in enumerate(view_angles):
            rot = rotation_matrix(az, el)
            p = verts_c @ rot.T
            n_rot = norms @ rot.T
            shade = np.clip(0.28 + 0.72 * np.abs(n_rot @ light_dir), 0.15, 1.0)
            order = np.argsort(p[:, 2])
            p_ord = p[order]
            sh_ord = shade[order]
            axes[r, c].scatter(p_ord[:, 0], p_ord[:, 1], c=sh_ord, cmap='Greys_r', vmin=0.0, vmax=1.0, s=0.9, linewidths=0)
            axes[r, c].set_aspect('equal')
            axes[r, c].set_xlim(-1.05, 1.05)
            axes[r, c].set_ylim(-1.05, 1.05)
            axes[r, c].set_title(f'{label}\n{vtitle} ({len(mesh.vertices):,} verts)', fontsize=9)
            axes[r, c].set_axis_off()

    fig.suptitle('Reconstructed 3D Meshes (Normalized Viewpoints)', fontsize=12)
    fig.savefig(output_path, dpi=155, bbox_inches='tight')
    plt.close(fig)


def evaluate_checkpoint(scene_name, scan_id, run_dir, ckpt_epoch, preview_dir, num_views, mesh_res, chunk_size):
    from utils.general import get_class
    from utils.plots import get_surface_trace

    conf = ConfigFactory.parse_file(str(run_dir / 'runconf.conf'))
    img_res = tuple(conf.get_list('dataset.img_res'))
    h, w = img_res
    scene_dir = REPO_ROOT / 'data' / conf.get_string('dataset.data_dir') / f'scan{scan_id}'

    # Load training cameras (just to match nearest training index for per_image_code)
    n_train = len(sorted(scene_dir.glob('*_rgb.png')))
    _, train_poses, scale_mat_0 = load_cameras(scene_dir / 'cameras.npz', n_train)
    train_centers = np.stack([p[:3, 3].numpy() for p in train_poses])

    # Load held-out test views
    test_dir = scene_dir / 'test'
    frames = json.loads((test_dir / 'frames.json').read_text(encoding='utf-8'))
    test_files = sorted(frames.keys())
    test_intrinsics, test_poses, _ = load_cameras(test_dir / 'cameras.npz', len(test_files))

    chosen_ids = np.linspace(0, len(test_files) - 1, num_views).round().astype(int).tolist()

    model_class = get_class(conf.get_string('train.model_class'))
    model = model_class(conf=conf['model']).cuda().eval()
    ckpt_path = run_dir / 'checkpoints' / 'ModelParameters' / f'{ckpt_epoch}.pth'
    ckpt = torch.load(ckpt_path, weights_only=True, map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'])
    model.requires_grad_(False)

    view_records = []
    view_metrics = []
    for tid in chosen_ids:
        fname = test_files[tid]
        gt_rgb = np.asarray(Image.open(test_dir / fname).convert('RGB'), dtype=np.float32) / 255.0
        if gt_rgb.shape[:2] != (h, w):
            raise ValueError(f'Test image shape mismatch for {fname}: {gt_rgb.shape[:2]} vs {(h, w)}')
        test_center = test_poses[tid][:3, 3].numpy()
        nearest_train_idx = int(np.argmin(np.linalg.norm(train_centers - test_center, axis=1)))

        pred_rgb, pred_normal, pred_depth, hit_frac = render_view(
            model, test_intrinsics[tid], test_poses[tid], img_res, nearest_train_idx, chunk_size=chunk_size
        )
        mse = float(np.mean((pred_rgb - gt_rgb) ** 2))
        psnr = float(-10.0 * np.log10(max(mse, 1e-10)))
        l1 = float(np.mean(np.abs(pred_rgb - gt_rgb)))

        view_records.append({
            'test_idx': tid,
            'orig_name': frames[fname],
            'gt_rgb': gt_rgb,
            'pred_rgb': pred_rgb,
            'pred_normal': pred_normal,
            'pred_depth': pred_depth,
            'psnr_db': psnr,
            'rgb_l1': l1,
            'surface_hit_fraction': hit_frac,
        })
        view_metrics.append({
            'test_idx': tid,
            'test_file': fname,
            'orig_name': frames[fname],
            'nearest_train_idx': nearest_train_idx,
            'psnr_db': psnr,
            'rgb_l1': l1,
            'surface_hit_fraction': hit_frac,
        })

    tag = f'{scene_name}_ep{ckpt_epoch}'
    plot_scene_test_views(f'{scene_name} (scan{scan_id}, epoch {ckpt_epoch})', view_records, preview_dir / f'{tag}_test_views.png')

    # Extract 3D mesh
    mesh = None
    used_boundary = None
    for boundary in ([-1.5, 1.5], [-2.0, 2.0]):
        with torch.no_grad():
            mesh = get_surface_trace(
                str(preview_dir),
                f'{tag}_norm',
                lambda p: model.implicit_network(p)[:, 0],
                resolution=mesh_res,
                grid_boundary=boundary,
                return_mesh=True,
            )
        if mesh is not None and len(mesh.vertices) > 0:
            used_boundary = boundary
            break

    norm_ply = preview_dir / f'surface_{tag}_norm.ply'
    world_ply = preview_dir / f'{tag}_surface.ply'
    mesh_info = {'extracted': False, 'grid_boundary': used_boundary}
    if mesh is not None and len(mesh.vertices) > 0:
        world_mesh = mesh.copy()
        world_mesh.apply_transform(scale_mat_0)
        world_mesh.export(world_ply)
        mesh_info = {
            'extracted': True,
            'grid_boundary': used_boundary,
            'vertices': int(len(mesh.vertices)),
            'faces': int(len(mesh.faces)),
            'norm_ply': str(norm_ply),
            'world_ply': str(world_ply),
        }

    del model
    torch.cuda.empty_cache()
    gc.collect()

    summary = {
        'scene': scene_name,
        'scan_id': scan_id,
        'epoch': ckpt_epoch,
        'mean_test_psnr_db': float(np.mean([m['psnr_db'] for m in view_metrics])),
        'mean_test_rgb_l1': float(np.mean([m['rgb_l1'] for m in view_metrics])),
        'mean_surface_hit_fraction': float(np.mean([m['surface_hit_fraction'] for m in view_metrics])),
        'test_views': view_metrics,
        'mesh': mesh_info,
        'test_views_image': str(preview_dir / f'{tag}_test_views.png'),
    }
    return summary, mesh


def main():
    args = parse_args()
    exp_root = args.experiment.resolve()
    preview_dir = exp_root / 'preview'
    preview_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(CODE_DIR))
    os.chdir(CODE_DIR)
    torch.set_num_threads(1)

    status = json.loads((exp_root / 'status.json').read_text(encoding='utf-8-sig'))
    summaries = []
    mesh_entries = []

    for scene_name in status['run_order']:
        info = status['scenes'][scene_name]
        scan_id = int(info['scan_id'])
        run_dir = Path(info['directory'])
        epochs_to_eval = [500]
        if scene_name == 'Church' and (run_dir / 'checkpoints' / 'ModelParameters' / '200.pth').is_file():
            epochs_to_eval = [500, 200]

        for ep in epochs_to_eval:
            print(f'Evaluating {scene_name} (scan{scan_id}) epoch {ep}...', flush=True)
            s, mesh = evaluate_checkpoint(
                scene_name, scan_id, run_dir, ep, preview_dir,
                args.num_views, args.mesh_resolution, args.chunk_size,
            )
            summaries.append(s)
            mesh_entries.append({'label': f'{scene_name} (ep {ep})', 'mesh': mesh})
            print(
                f'  -> mean test PSNR={s["mean_test_psnr_db"]:.2f} dB, '
                f'hit={s["mean_surface_hit_fraction"]:.1%}, mesh={s["mesh"].get("vertices", 0)} verts',
                flush=True,
            )

    plot_mesh_gallery(mesh_entries, preview_dir / 'meshes_3d_preview.png')
    out_json = {'experiment': str(exp_root), 'results': summaries, 'meshes_preview': str(preview_dir / 'meshes_3d_preview.png')}
    (preview_dir / 'eval_summary.json').write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Done. Outputs in:', preview_dir)


if __name__ == '__main__':
    main()
