"""Consolidate stage-0 evidence after phase0.py score. Does not select hyperparameters."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from phase0 import DEFAULT_ROOT, ROOT, JOBS, digest, load, require, save


def mesh_diagnostics(path, result):
    """Inspect the saved mesh without repairing, joining or filtering components."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    require(digest(path) == result['mesh_sha256'], f'Mesh changed: {path}')
    mesh = trimesh.load(path, process=False)
    require(len(mesh.faces) == result['faces'] and len(mesh.vertices) == result['vertices']
            and bool(mesh.is_watertight) == result['watertight'], 'Mismatch after PLY reload')
    n = len(mesh.vertices)
    a, b = mesh.edges_unique.T
    graph = coo_matrix((np.ones(len(a), dtype=np.uint8), (a, b)), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    edges = np.bincount(mesh.edges_unique_inverse.reshape(-1))
    return dict(boundary_edges=int((edges == 1).sum()), nonmanifold_edges=int((edges > 2).sum()),
                vertex_components=int(count), largest_component_vertex_fraction=float(np.bincount(labels).max() / n))


def curves(base, training):
    """Plot per-epoch means, using the same final-ten-epoch window as the lock."""
    font = next((n for n in ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei']
                 if n in {f.name for f in font_manager.fontManager.ttflist}), None)
    if font:
        plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False})
    tags = ['Statistics/surface_hit_fraction', 'Loss/normal_cos_loss',
            'Loss/reproj_loss', 'Statistics/psnr']
    cn = ['训练光线的表面命中率 (%)', '法线余弦损失', '重投影损失（对数刻度）', '训练视角 PSNR (dB)']
    en = ['Training ray hits (%)', 'Normal cosine loss', 'Reprojection loss (log scale)', 'Training PSNR (dB)']
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.35))
    fig.subplots_adjust(left=.075, right=.98, bottom=.095, top=.78, wspace=.2, hspace=.57)
    title = 'DTU scan24   /   两种几何初始化的训练表现' if font else 'DTU scan24   /   Initialization controls'
    fig.text(.075, .94, title, fontsize=17, color='#132d42', weight='bold')
    note = ('同一批 40 个视角，每轮 40 步。阴影标出用于选择初始化的最后 10 轮。' if font else
            'Same 40 views and 40 steps per epoch. Shading marks the final 10 epochs.')
    fig.text(.075, .88, note, fontsize=10, color='#455b6c')
    epochs = np.arange(1, 51)
    rows = []
    for job, color, label in [('d24_in', '#b75433', 'inside_outside = true, bias = 0.9'),
                              ('d24_out', '#006b79', 'inside_outside = false, bias = 0.5')]:
        run = ROOT / training['runs'][job]['run']
        ea = EventAccumulator(str(run / 'plots/logs'), size_guidance={'scalars': 0}).Reload()
        values = {tag: np.array([e.value for e in ea.Scalars(tag)]).reshape(50, 40).mean(1)
                  for tag in tags}
        for i in range(50):
            rows.append({'job': job, 'epoch': i + 1, **{k: x[i] for k, x in values.items()}})
        for idx, ax in enumerate(axes.flat):
            y = values[tags[idx]] * (100. if idx == 0 else 1.)
            ax.plot(epochs, y, color=color, lw=2, label=label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc='upper right',
               bbox_to_anchor=(.995, .935), frameon=False, fontsize=9)
    for idx, ax in enumerate(axes.flat):
        ax.axvspan(40.5, 50.5, color='#ecf2f7', zorder=0)
        ax.set_title((cn if font else en)[idx], loc='left', fontsize=11, color='#132d42')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#cad6df')
        ax.set_xlim(.5, 50.5)
        ax.set_xticks([1, 10, 20, 30, 40, 50])
        ax.tick_params(length=0, pad=5, labelsize=9, colors='#455b6c')
        ax.grid(axis='y', color='#d8e2ea', linewidth=.6)
        if idx == 0:
            ax.set_ylim(-3, 103)
        if idx == 2:
            ax.set_yscale('log')
            ax.minorticks_off()
            ticks = [1, 2, 5, 10, 20, 50, 100]
            ax.set_yticks(ticks, [str(t) for t in ticks])
        if idx >= 2:
            ax.set_xlabel('训练轮次' if font else 'Epoch', fontsize=10)
    fig.savefig(base / 'tables/initialization.png', dpi=160)
    plt.close(fig)
    with (base / 'tables/initialization.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summary(base, barn=None):
    training = load(base / 'tables/training.json')
    plan = load(base / 'protocol/selection.json')
    require(plan['protocol_sha256'] == training['protocol_sha256'] == digest(base / 'protocol/inputs.json'),
            'Training and selection refer to different protocols')
    require(plan['evaluation_sha256'] == digest(base / 'protocol/evaluation.json'),
            'Selection and scoring code refer to different protocols')
    score = load(base / 'metrics' / (plan['job'] + '_score') / 'geometry.json')
    require(score['status'] == 'ok' and score['mesh_sha256'] == plan['mesh_sha256'],
            'Geometry score does not match the chosen mesh')
    metrics = {}
    for job in JOBS:
        result = load(base / 'metrics' / job / 'geometry.json')
        require(training['runs'][job]['checkpoint_sha256'] == result['checkpoint_sha256'],
                f'Checkpoint mismatch for {job}')
        metrics[job] = result.get('metrics') or {
            k: result.get(k) for k in ('status', 'vertices', 'faces', 'watertight', 'no_mesh_count')}
        if result.get('status') == 'extracted':
            metrics[job].update(mesh_diagnostics(base / 'metrics' / job / 'surface_mm.ply', result))
    data = dict(training=training, selection=plan, geometry=metrics, dtu_score=score)
    repeat = base / 'checks/depth/repeat_g0/samples.npz'
    if repeat.exists():
        with np.load(base / 'metrics/s710_g0/samples.npz') as original, np.load(repeat) as replay:
            require(set(original.files) == set(replay.files), 'Repeated scan710 run is incomplete')
            for key in original.files:
                np.testing.assert_array_equal(original[key], replay[key])
            data['repeated_g0_identical_rays'] = len(original['hit_m'])
    if barn is not None:
        rgb = load(barn / 'summary.json')
        old = load(ROOT / 'exp/tnt_verified_500_s7/preview/eval_summary.json')
        ref = next(r for r in old['results'] if r['scene'] == 'Barn' and r['epoch'] == 500)
        require(rgb['complete'] and rgb['evaluated_views'] == len(ref['test_views']) == 4,
                'Expected the four previously previewed Barn frames')
        errors = []
        for view in ref['test_views']:
            record = load(barn / 'views' / ('%06d.json' % view['test_idx']))
            require(record['orig_name'] == view['orig_name']
                    and record['nearest_train_idx'] == view['nearest_train_idx'], 'View mismatch')
            errors.append(abs(record['psnr_db'] - view['psnr_db']))
        require(max(errors) < .001, 'PSNR regression on historical views')
        data['barn_replay'] = dict(max_psnr_change_db=max(errors), **rgb)
    save(base / 'tables/phase0.json', data)
    curves(base, training)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--barn', type=Path, help='Optional replay of the four historical Barn images')
    args = parser.parse_args()
    summary(args.root.resolve(), args.barn)
