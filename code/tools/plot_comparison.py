"""
毕业设计对比实验与消融实验可视化脚本

功能：
1. 读取各实验组 TensorBoard 日志目录（exp/<expname>/<timestamp>/plots/logs），
   绘制训练过程对比曲线（PSNR、RGB Loss、Tri Depth Loss、Reproj Loss、Mono Depth Loss、Beta 等）。
2. （可选）读取评测指标 CSV（如 Accuracy / Completion / Chamfer / Precision / Recall / F-score），
   绘制多组定量指标柱状对比图。

用法示例（在 code/ 目录下）：
    # 仅绘制训练曲线对比（支持任意多组 NAME=LOG_DIR）
    python tools/plot_comparison.py \
        --runs Baseline=../exp/scannet_mlp_710/<ts>/plots/logs \
               Mono_Soft=../exp/scannet_mono_710/<ts>/plots/logs \
        --out_dir ../exp/comparison_scan710

    # 同时绘制最终三维重建指标对比图
    python tools/plot_comparison.py \
        --runs Baseline=../exp/scannet_mlp_710/<ts>/plots/logs \
               Mono_Soft=../exp/scannet_mono_710/<ts>/plots/logs \
        --metrics_csv metrics.csv \
        --out_dir ../exp/comparison_scan710
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


# 中文字体回退设置（避免 Windows 下中文标签显示为方块）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


CURVE_SPECS = [
    ('Statistics/psnr', 'PSNR (dB) ↑', 'psnr'),
    ('Loss/color_loss', 'RGB Loss ↓', 'color_loss'),
    ('Loss/tri_depth_loss', 'Triangular Depth Loss ↓', 'tri_depth_loss'),
    ('Loss/reproj_loss', 'Reprojection Loss ↓', 'reproj_loss'),
    ('Loss/mono_depth_loss', 'Monocular Depth Loss ↓', 'mono_depth_loss'),
    ('Statistics/beta', 'SDF Density Beta ↓', 'beta'),
]


def ema_smooth(values, weight=0.9):
    """Exponential moving average for cleaner thesis curves."""
    if len(values) == 0 or weight <= 0.0:
        return values
    smoothed = np.empty_like(values, dtype=np.float64)
    last = float(values[0])
    for i, v in enumerate(values):
        last = weight * last + (1.0 - weight) * float(v)
        smoothed[i] = last
    return smoothed


def load_tb_scalars(log_dir, tags):
    """Load scalar series from a TensorBoard event directory."""
    ea = EventAccumulator(log_dir, size_guidance={'scalars': 0})
    ea.Reload()
    available = set(ea.Tags().get('scalars', []))
    result = {}
    for tag in tags:
        if tag in available:
            events = ea.Scalars(tag)
            steps = np.array([e.step for e in events], dtype=np.int64)
            vals = np.array([e.value for e in events], dtype=np.float64)
            result[tag] = (steps, vals)
    return result


def plot_training_curves(runs, out_dir, smooth_weight=0.9):
    """Plot multi-panel training curve comparison across runs."""
    tags = [t for t, _, _ in CURVE_SPECS]
    run_data = {}
    for name, log_dir in runs:
        if not os.path.exists(log_dir):
            raise FileNotFoundError(f'Log directory not found: {log_dir}')
        run_data[name] = load_tb_scalars(log_dir, tags)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=150)
    axes = axes.flatten()

    for ax, (tag, title, _) in zip(axes, CURVE_SPECS):
        has_any = False
        for name, _ in runs:
            series = run_data[name].get(tag)
            if series is None or len(series[0]) == 0:
                continue
            steps, vals = series
            has_any = True
            ax.plot(steps, vals, alpha=0.18, linewidth=0.8)
            ax.plot(steps, ema_smooth(vals, smooth_weight), linewidth=1.8, label=name)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.grid(True, linestyle='--', alpha=0.35)
        if has_any:
            ax.legend(fontsize=9, loc='best')

    fig.suptitle('Sparis 对比/消融实验训练过程曲线', fontsize=14, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(out_dir, 'comparison_curves.png')
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved training curves comparison to: {out_path}')


def plot_metrics_bars(metrics_csv, out_dir):
    """Plot grouped bar chart from a quantitative metrics CSV.

    Expected CSV columns: Method,Accuracy,Completion,Chamfer,Precision,Recall,F-score
    (any subset of numeric columns is supported).
    """
    df = pd.read_csv(metrics_csv)
    if 'Method' not in df.columns:
        raise ValueError("metrics_csv must contain a 'Method' column")

    metric_cols = [c for c in df.columns if c != 'Method']
    n_metrics = len(metric_cols)
    if n_metrics == 0:
        raise ValueError('No metric columns found in metrics_csv')

    fig, axes = plt.subplots(1, n_metrics, figsize=(3.4 * n_metrics, 4.2), dpi=150)
    if n_metrics == 1:
        axes = [axes]

    methods = df['Method'].astype(str).tolist()
    x = np.arange(len(methods))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(methods)))

    for ax, col in zip(axes, metric_cols):
        vals = df[col].astype(float).values
        bars = ax.bar(x, vals, color=colors, width=0.6)
        ax.set_title(col, fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=20, ha='right', fontsize=9)
        ax.grid(True, axis='y', linestyle='--', alpha=0.35)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=8)

    fig.suptitle('三维重建定量指标对比', fontsize=13, fontweight='bold', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(out_dir, 'comparison_metrics.png')
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved metrics bar chart to: {out_path}')


def parse_runs(run_args):
    runs = []
    for item in run_args:
        if '=' not in item:
            raise ValueError(f"Invalid --runs item '{item}', expected NAME=LOG_DIR")
        name, path = item.split('=', 1)
        runs.append((name.strip(), path.strip()))
    return runs


def main():
    parser = argparse.ArgumentParser(description='Plot thesis comparison charts for Sparis.')
    parser.add_argument('--runs', nargs='*', default=[],
                        help='List of NAME=TB_LOG_DIR pairs, e.g. Baseline=../exp/.../plots/logs')
    parser.add_argument('--metrics_csv', type=str, default='',
                        help='Optional CSV with Method and quantitative 3D metrics columns.')
    parser.add_argument('--smooth', type=float, default=0.9,
                        help='EMA smoothing factor in [0, 1). Default: 0.9')
    parser.add_argument('--out_dir', type=str, default='../exp/comparison',
                        help='Output directory for comparison figures.')
    args = parser.parse_args()

    if not args.runs and not args.metrics_csv:
        parser.error('Provide at least one of --runs or --metrics_csv')

    os.makedirs(args.out_dir, exist_ok=True)
    if args.runs:
        plot_training_curves(parse_runs(args.runs), args.out_dir, smooth_weight=args.smooth)
    if args.metrics_csv:
        plot_metrics_bars(args.metrics_csv, args.out_dir)


if __name__ == '__main__':
    main()
