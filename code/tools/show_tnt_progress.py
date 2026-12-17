"""Read-only live training progress table for outdoor Tanks & Temples queues."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / 'exp' / 'tnt_baseline_500_s7'
DEFAULT_STEPS_PER_EPOCH = 40
MILESTONES = (1, 10, 25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500)
TAGS = (
    'Statistics/psnr',
    'Loss/color_loss',
    'Loss/reproj_loss',
    'Loss/tri_depth_loss',
    'Loss/normal_cos_loss',
    'Statistics/beta',
    'Loss/loss',
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--root',
        type=Path,
        default=DEFAULT_ROOT,
        help='Experiment queue directory containing status.json.',
    )
    parser.add_argument(
        '--no-pause',
        action='store_true',
        help='Accepted for compatibility with run/show_tnt_progress.cmd.',
    )
    parser.add_argument(
        '--watch',
        type=int,
        default=0,
        help='Auto-refresh interval in seconds (0 runs once and exits).',
    )
    return parser.parse_args()


def find_run_dir(root, scene_info, mode):
    if scene_info.get('directory'):
        p = Path(scene_info['directory'])
        if p.is_dir():
            return p
    scan_id = scene_info.get('scan_id')
    exp_prefix = scene_info.get('exp_prefix')
    if exp_prefix and scan_id is not None:
        parent = root / f'{exp_prefix}_{mode}_{scan_id}'
        if parent.is_dir():
            runs = sorted((d for d in parent.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True)
            if runs:
                return runs[0]
    return None


def list_checkpoints(run_dir):
    ckpt_dir = run_dir / 'checkpoints' / 'ModelParameters'
    if not ckpt_dir.is_dir():
        return []
    items = []
    for p in ckpt_dir.glob('*.pth'):
        if p.stem.isdigit():
            items.append((int(p.stem), datetime.fromtimestamp(p.stat().st_mtime).strftime('%H:%M:%S')))
    return sorted(items, key=lambda x: x[0])


def format_duration(seconds):
    if seconds is None or seconds < 0:
        return '-'
    mins = int(round(seconds / 60.0))
    hrs, rem = divmod(mins, 60)
    if hrs > 0:
        return f'{hrs}h {rem:02d}m'
    return f'{rem}m'


def summarize_scene(name, info, root, mode, target_epochs):
    status = info.get('status', 'pending')
    scan_id = info.get('scan_id', '?')
    conf = info.get('conf', '-')
    print('-' * 78)
    print(f'[{name}] (scan{scan_id}) | status: {status} | conf: {conf}')
    if info.get('started_at'):
        print(f'  started : {info["started_at"]}')
    if info.get('completed_at'):
        print(f'  finished: {info["completed_at"]}')

    run_dir = find_run_dir(root, info, mode)
    if run_dir is None:
        print('  (waiting in queue, no run directory yet)')
        return False

    ckpts = list_checkpoints(run_dir)
    ckpt_str = ', '.join(f'{ep}.pth ({tm})' for ep, tm in ckpts) if ckpts else 'none'
    print(f'  run dir : {run_dir}')
    print(f'  ckpts   : {ckpt_str}')

    log_dir = run_dir / 'plots' / 'logs'
    if not log_dir.is_dir() or not list(log_dir.glob('events.out.tfevents.*')):
        print('  logs    : initializing...')
        return False

    ea = EventAccumulator(str(log_dir), size_guidance={'scalars': 0}).Reload()
    avail = set(ea.Tags().get('scalars', []))
    if 'Loss/loss' not in avail:
        print('  logs    : no scalar events yet')
        return False

    series = {t: ea.Scalars(t) for t in TAGS if t in avail}
    loss_events = series['Loss/loss']
    n_steps = len(loss_events)
    if n_steps == 0:
        print('  logs    : 0 steps recorded')
        return False

    steps_per_epoch = DEFAULT_STEPS_PER_EPOCH
    total_target_steps = target_epochs * steps_per_epoch
    start_step = max(0, loss_events[0].step - 1)
    cur_step = loss_events[-1].step
    start_epoch = start_step // steps_per_epoch
    cur_epoch = cur_step // steps_per_epoch
    pct = 100.0 * cur_step / max(total_target_steps, 1)

    first_bad = None
    for idx, ev in enumerate(loss_events):
        if not math.isfinite(ev.value):
            first_bad = (ev.step, ev.step // steps_per_epoch, ev.value)
            break

    elapsed_s = loss_events[-1].wall_time - loss_events[0].wall_time if n_steps > 1 else 0.0
    eta_s = None
    if status == 'running' and n_steps > 20 and elapsed_s > 0:
        sec_per_step = elapsed_s / (n_steps - 1)
        eta_s = max(0.0, (total_target_steps - cur_step) * sec_per_step)

    last_time = datetime.fromtimestamp(loss_events[-1].wall_time).strftime('%H:%M:%S')
    health = 'ALL FINITE (OK)' if first_bad is None else f'ERROR: non-finite at step {first_bad[0]} (ep {first_bad[1]})'
    print(
        f'  progress: {cur_step}/{total_target_steps} steps (epoch {cur_epoch}/{target_epochs}, {pct:.1f}%) '
        f'| last update: {last_time} | elapsed: {format_duration(elapsed_s)} | ETA: {format_duration(eta_s)}'
    )
    print(f'  health  : {health}')

    if cur_epoch > start_epoch:
        show_eps = sorted({ep for ep in MILESTONES if start_epoch < ep <= cur_epoch} | {cur_epoch})
        print('  Epoch |  PSNR(dB) | ColorL1 | ReprojErr | TriDepth | NormalCos |   Beta  | TotalLoss')
        for ep in show_eps:
            lo = max(0, (ep - 1) * steps_per_epoch - start_step)
            hi = max(0, ep * steps_per_epoch - start_step)

            def mean_tag(tag):
                vals = [e.value for e in series[tag][lo:hi]]
                if not vals:
                    return float('nan')
                return sum(vals) / len(vals)

            print(
                f'  {ep:5d} | {mean_tag("Statistics/psnr"):9.2f} | {mean_tag("Loss/color_loss"):7.4f} | '
                f'{mean_tag("Loss/reproj_loss"):9.2f} | {mean_tag("Loss/tri_depth_loss"):8.4f} | '
                f'{mean_tag("Loss/normal_cos_loss"):9.4f} | {mean_tag("Statistics/beta"):7.4f} | '
                f'{mean_tag("Loss/loss"):9.4f}'
            )
    return first_bad is not None


def render_once(root):
    status_path = root / 'status.json'
    if not status_path.is_file():
        raise FileNotFoundError(f'status.json not found under {root}')

    state = json.loads(status_path.read_text(encoding='utf-8-sig'))
    mode = state.get('mode', 'off')
    seed = state.get('seed', '?')
    target_epochs = int(state.get('epochs', 500))
    run_order = state.get('run_order', [])
    scenes = state.get('scenes', {})

    print('=' * 78)
    print(f'Outdoor Training Queue: {root} | Now: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'Mode: {mode} | Seed: {seed} | Target: {target_epochs} epochs/scene | Queue status: {state.get("status")}')
    any_bad = False
    for name in run_order:
        bad = summarize_scene(name, scenes.get(name, {}), root, mode, target_epochs)
        any_bad = any_bad or bad
    print('=' * 78)
    return 1 if any_bad else 0


def main():
    args = parse_args()
    root = args.root.resolve()
    if args.watch <= 0:
        return render_once(root)

    try:
        while True:
            os.system('cls')
            try:
                render_once(root)
            except Exception as exc:
                print(f'[WARN] Refresh failed ({exc}), retrying...')
            print(f'Auto-refresh every {args.watch}s (close window or press Ctrl+C to exit)')
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
