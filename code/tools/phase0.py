"""Reproducible stage-0 controls. Run via code/tools/phase0.cmd from the project root."""

import argparse
import csv
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
from pyhocon import ConfigFactory

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / 'code'
DATA = ROOT / 'data'
DEFAULT_ROOT = ROOT / 'exp/thesis_v1/paired'
JOBS = {
    # config, scene, monocular supervision, stop epoch, views
    's710_g0': ('scannet_mono_ablation', 710, 'off', 1, 18),
    's710_g4': ('scannet_mono_ablation', 710, 'verified', 1, 18),
    'd24_in': ('dtu_building_mono', 24, 'off', 50, 40),
    'd24_out': ('dtu_exterior', 24, 'off', 50, 40),
}
SEED = 7


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                    encoding='utf8')
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def training_sources():
    dirs = ['training', 'datasets', 'utils', 'hashencoder', 'model', 'confs']
    return {f.relative_to(ROOT).as_posix(): digest(f) for d in dirs
            for f in sorted((CODE / d).rglob('*'))
            if f.is_file() and f.suffix in {'.py', '.cpp', '.cu', '.h', '.conf', '.json'}}


def data_sources():
    """Enumerate only training inputs, evaluation masks, splits and references, not previews."""
    manifest = DATA / 'reconstruction_dataset.json'
    entries = load(manifest)
    files = [manifest]
    for row in entries['scenes']:
        d = ROOT / row['path']
        n = row['training_views']
        files.append(d / 'cameras.npz')
        for pattern in ('*_rgb.png', '*_depth.npy', '*_normal.npy', 'match_roma/match_dict_*.npz'):
            matches = sorted(d.glob(pattern))
            require(len(matches) == n, f'Unexpected file count: {d}/{pattern}')
            files.extend(matches)
        if row['dataset'] == 'ScanNet':
            files.extend(d / 'depth' / f'{idx:06d}.npy' for idx in range(n))
        if row.get('held_out_views'):
            files.extend([d / 'metadata.json', d / 'test/frames.json', d / 'test/cameras.npz'])
            frames = load(d / 'test/frames.json')
            train = [im['name'] for im in load(d / 'metadata.json')['images']]
            require(len(frames) == row['held_out_views'] and
                    set(frames) == {f.name for f in (d / 'test').glob('*_rgb.png')} and
                    len(set(train + list(frames.values()))) == n + len(frames),
                    f'Invalid split: {d}')
            files.extend(d / 'test' / f for f in sorted(frames))
    files.extend(sorted((DATA / 'DTU/evaluation').glob('ObsMask/*.mat')))
    files.extend(sorted((DATA / 'DTU/evaluation').glob('Points/stl/*.ply')))
    return {f.relative_to(ROOT).as_posix(): digest(f) for f in files}


def phase0_manifest(manifest):
    """Tanks and Temples laser references are not used by any stage-0 job."""
    result = load(manifest)
    result.get('sources', {}).pop('TanksAndTemples_geometry', None)
    for row in result['scenes']:
        if row['dataset'] == 'TanksAndTemples':
            for key in ('geometry_reference', 'geometry_reference_missing', 'geometry_reference_status'):
                row.pop(key, None)
    return result


def archive_protocol(protocol):
    """Keep the scoring code and the original file lists alongside the training snapshot."""
    paths = [CODE / 'tools' / name for name in (
        'phase0.py', 'phase0.cmd', 'eval_surface_depth.py', 'eval_dtu_geometry.py',
        'eval_heldout.py', 'eval_tnt_baseline.py')]
    manifest = DATA / 'reconstruction_dataset.json'
    paths.append(manifest)
    for row in load(manifest)['scenes']:
        if row.get('held_out_views'):
            scene = ROOT / row['path']
            paths.extend([scene / 'metadata.json', scene / 'test/frames.json'])
    files = {src.relative_to(ROOT).as_posix(): digest(src) for src in paths}
    path = protocol / 'evaluation.json'
    if path.exists():
        frozen = load(path)
        if files != frozen:
            # A separately recorded supplement pins both versions of the manifest and
            # driver. It cannot change evaluators, training data, splits or thresholds.
            require((protocol / 'manifest_revision.json').is_file(),
                    'Evaluation code or manifest changed since freeze. Use a new experiment root.')
            revision = load(protocol / 'manifest_revision.json')
            allowed = {'data/reconstruction_dataset.json', 'code/tools/phase0.py'}
            require(set(revision['before']) == set(revision['after']) == allowed
                    and all(frozen[k] == revision['before'][k] for k in allowed)
                    and {**frozen, **revision['after']} == files, 'Evaluation code or splits changed')
            require(phase0_manifest(protocol / 'snapshot/data/reconstruction_dataset.json')
                    == phase0_manifest(manifest), 'Stage-0 manifest fields changed')
            original = (protocol / 'snapshot/code/tools/phase0.py').read_text(encoding='utf8')
            current = Path(__file__).read_text(encoding='utf8')
            require(original.split('def archive_protocol(')[0] == current.split('def phase0_manifest(')[0]
                    and original.split('def config_for(')[-1] == current.split('def config_for(')[-1],
                    'Changes outside snapshot verification are forbidden')
        files = frozen
    else:
        for name in files:
            dst = protocol / 'snapshot' / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dst)
        save(path, files)
    for name, expected in files.items():
        require(digest(protocol / 'snapshot' / name) == expected, f'Corrupt snapshot: {name}')


def freeze(base):
    protocol = base / 'protocol'
    path = protocol / 'inputs.json'
    sources = training_sources()
    if path.exists():
        old = load(path)
        require(old['sources'] == sources, 'Training code/config changed. Use a new experiment root.')
        actual = data_sources()
        name = 'data/reconstruction_dataset.json'
        if old['data'][name] != actual[name]:
            # Both hashes are checked separately in archive_protocol below.
            require(old['data'][name] == load(protocol / 'evaluation.json')[name],
                    'Inconsistent original manifest hash')
            require(phase0_manifest(protocol / 'snapshot' / name) == phase0_manifest(ROOT / name),
                    'Stage-0 manifest fields changed')
            print('Tanks and Temples reference metadata changed. Checking the recorded revision.')
        require({**old['data'], name: actual[name]} == actual, 'Data changed since freeze')
        for name, expected in sources.items():
            require(digest(protocol / 'snapshot' / name) == expected, f'Corrupt snapshot: {name}')
        archive_protocol(protocol)
        print('Rechecked all training sources and data hashes.')
        return
    # The first local batch recorded a PowerShell snapshot immediately before launch.
    earlier = protocol / 'training_hashes.csv'
    if earlier.exists():
        with earlier.open(encoding='utf-8-sig') as f:
            before = {Path(r['Path']).relative_to(ROOT).as_posix(): r['Hash'].lower()
                      for r in csv.DictReader(f)}
        require(before == sources, 'Local launch snapshot differs from current training sources')
    for name in sources:
        dst = protocol / 'snapshot' / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dst)
    versions = {p: metadata.version(p) for p in (
        'torch', 'torchvision', 'numpy', 'scipy', 'trimesh', 'scikit-image', 'pyhocon', 'tensorboard')}
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                   '--format=csv,noheader'], text=True).strip()
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, capture_output=True)
    data = data_sources()
    save(path, dict(git=git.stdout.strip(), python=platform.python_version(), packages=versions,
                    gpu=gpu, sources=sources, data=data, jobs=JOBS, seed=SEED))
    archive_protocol(protocol)
    print(f'Frozen {len(sources)} code/config files and {len(data)} input files: {digest(path)}')


def config_for(job):
    return ConfigFactory.parse_file(str(CODE / 'confs' / (JOBS[job][0] + '.conf')))


def job_dir(base, job):
    name = config_for(job).get_string('train.expname')
    return base / 'runs' / f'{name}_{job}_s{SEED}_{JOBS[job][1]}'


def command(base, job):
    conf, scene, arm, epoch, _ = JOBS[job]
    return ['training/exp_runner.py', '--conf', f'confs/{conf}.conf', '--scan_id', str(scene),
            '--mono_mode', arm, '--seed', str(SEED), '--stop_after_epoch', str(epoch),
            '--cancel_vis', '--exps_folder', (base / 'runs').relative_to(ROOT).as_posix(),
            '--expname', f'_{job}_s{SEED}']


def train(base, jobs):
    freeze(base)
    (base / 'logs').mkdir(exist_ok=True)
    for job in jobs:
        log = base / 'logs' / f'{job}.log'
        require(not job_dir(base, job).exists(), f'{job} already exists. Use a new root.')
        print(' '.join(command(base, job)), flush=True)
        with log.open('xb') as f:
            subprocess.run([sys.executable, '-u', *command(base, job)], cwd=CODE,
                           stdout=f, stderr=subprocess.STDOUT, check=True)


def locate(base, job):
    runs = sorted(job_dir(base, job).glob('*/runconf.conf'))
    require(len(runs) == 1, f'{job}: expected one timestamp, got {len(runs)}')
    return runs[0].parent


def check_sampling(path, epoch, views):
    records = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    require(len(records) == epoch * views, f'{path}: missing sampling records')
    for i, sample in enumerate(records, start=1):
        require(sample['step'] == i and sample['pixels'] == 1024 and len(sample['images']) == 1
                and len(bytes.fromhex(sample['uv_sha256'])) == 32, f'{path}: invalid sample {i}')
    for start in range(0, len(records), views):
        ids = [r['images'][0] for r in records[start:start + views]]
        require(sorted(ids) == list(range(views)), f'{path}: missing or repeated view at step {start+1}')


def audit_job(base, job):
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    run = locate(base, job)
    _, scene, arm, epoch, views = JOBS[job]
    steps = epoch * views
    path = run / 'runconf.conf'
    cfg = ConfigFactory.parse_file(str(path))
    require(cfg['dataset.scan_id'] == scene and cfg['train.seed'] == SEED
            and cfg['train.num_pixels'] == 1024 and cfg['train.max_total_iters'] == 54000
            and cfg['dataset.data_dir'] == config_for(job)['dataset.data_dir']
            and cfg['dataset.use_mono_depth'] == (arm == 'verified')
            and cfg['dataset.mono_verify_views'] == (arm == 'verified')
            and cfg['loss.mono_depth_weight'] == (0.01 if arm == 'verified' else 0.0),
            f'{job} configuration does not match the protocol')
    files = run / 'checkpoints'
    model = files / 'ModelParameters' / f'{epoch}.pth'
    state = torch.load(model, map_location='cpu', weights_only=True)
    require(state['epoch'] == epoch and all(torch.isfinite(t).all().item()
            for t in state['model_state_dict'].values()), f'{job}: invalid checkpoint')
    lr_state = torch.load(files / 'SchedulerParameters' / f'{epoch}.pth',
                          map_location='cpu', weights_only=True)
    require(lr_state['scheduler_state_dict']['last_epoch'] == steps, f'{job}: wrong step count')
    initial = {k: digest(files / k / '0.pth') for k in
               ('ModelParameters', 'OptimizerParameters', 'SchedulerParameters')}
    check_sampling(run / 'sampling.jsonl', epoch, views)
    events = EventAccumulator(str(run / 'plots/logs'), size_guidance={'scalars': 0}).Reload()
    series = {}
    for tag in events.Tags()['scalars']:
        rows = events.Scalars(tag)
        values = np.array([r.value for r in rows])
        require([r.step for r in rows] == list(range(1, steps + 1))
                and np.isfinite(values).all(), f'{job}: missing/nonfinite {tag}')
        series[tag] = values
    require((series['Loss/mono_depth_weighted'] > 0).any() == (arm == 'verified'),
            f'{job}: wrong mono loss activation')
    lr = np.stack([series[f'Statistics/lr{i}'] for i in range(3)])
    schedule = cfg['train.learning_rate'] * 0.1 ** (np.arange(steps) / ((54000 // views) * views))
    factors = np.array([cfg['train.lr_factor_for_grid'], 1., 1.])
    np.testing.assert_allclose(lr, factors[:, None] * schedule, rtol=1e-6)
    window = min(epoch, 10)
    stats = {k: float(x[-views*window:].mean()) for k, x in series.items()}
    report = dict(job=job, run=run.relative_to(ROOT).as_posix(), epoch=epoch, steps=steps,
                  command=command(base, job), initial=initial, sample_sha256=digest(run / 'sampling.jsonl'),
                  runconf_sha256=digest(path), checkpoint_sha256=digest(model),
                  mean_last_epochs=window, mean=stats, lr_sha256=sha256(lr.tobytes()).hexdigest())
    return report, cfg.as_plain_ordered_dict()


def audit(base, jobs):
    protocol_path = base / 'protocol/inputs.json'
    frozen = load(protocol_path)
    require(frozen['sources'] == training_sources(), 'Training inputs differ from freeze')
    require(frozen['seed'] == SEED and frozen['jobs'] == {k: list(v) for k, v in JOBS.items()},
            'Protocol changed since freeze')
    report = dict(protocol_sha256=digest(protocol_path), runs={}, pairs={})
    configs = {}
    for job in jobs:
        row, cfg = audit_job(base, job)
        report['runs'][job], configs[job] = row, cfg
        print(job, row['steps'], {k: round(row['mean'][k], 6) for k in (
            'Statistics/surface_hit_fraction', 'Loss/reproj_loss', 'Loss/normal_cos_loss',
            'Statistics/psnr', 'Loss/mono_depth_weighted')})
    for name, a, b in [('scan710', 's710_g0', 's710_g4'), ('DTU24', 'd24_in', 'd24_out')]:
        if a not in jobs or b not in jobs:
            continue
        first, second = report['runs'][a], report['runs'][b]
        for k in ('sample_sha256', 'lr_sha256'):
            require(first[k] == second[k], f'{name}: {k} mismatch')
        for key in first['initial']:
            same = first['initial'][key] == second['initial'][key]
            require(same == (name == 'scan710' or key != 'ModelParameters'),
                    f'{name}: unexpected initial {key} comparison')
        for job in (a, b):
            cfg = configs[job]
            if name == 'scan710':
                cfg['loss'].pop('mono_depth_weight')
                for key in ['use_mono_depth', 'mono_verify_views', 'mono_verify_cert_thresh',
                            'mono_verify_rel_tol', 'mono_verify_min_parallax_deg', 'mono_verify_round_trip_px']:
                    cfg['dataset'].pop(key, None)
            else:
                net = cfg['model']['implicit_network']
                require((net.pop('inside_outside'), net.pop('bias')) ==
                        ((True, 0.9) if job == a else (False, 0.5)), 'Unexpected DTU initialization')
        require(configs[a] == configs[b], f'{name}: other configuration differences')
        report['pairs'][name] = dict(same_all_samples=True, checked_steps=first['steps'], same_lr=True,
                                      init_control='identical' if name == 'scan710' else 'SDF direction and bias')
    dest = base / 'tables'
    save(dest / ('training.json' if len(jobs) == len(JOBS) else 'training_partial.json'), report)
    if len(jobs) == len(JOBS):
        with (base / 'registry.csv').open('w', newline='', encoding='utf8') as stream:
            out = csv.writer(stream)
            out.writerow(['job', 'parent', 'run', 'seed', 'epoch', 'steps', 'checkpoint_sha256', 'command'])
            for job, row in report['runs'].items():
                out.writerow([job, 'from_scratch', row['run'], SEED, row['epoch'], row['steps'],
                              row['checkpoint_sha256'], 'python ' + ' '.join(row['command'])])
    return report


def evaluate(base, jobs):
    """Score ScanNet pairs and test DTU zero sets, with no DTU reference scoring yet."""
    audit(base, jobs)
    for job in jobs:
        out = base / 'metrics' / job
        dt = job.startswith('d24')
        tool = 'eval_dtu_geometry.py' if dt else 'eval_surface_depth.py'
        args = ['--run-dir', str(locate(base, job)), '--epoch', str(JOBS[job][3]),
                '--seed', str(SEED), '--output', str(out)]
        if dt:
            args.extend(['--resolution', '256', '--extract-only'])
        elif job == 's710_g4':
            args.extend(['--baseline', str(out.parent / 's710_g0')])
        result = subprocess.run([sys.executable, str(CODE / 'tools' / tool), *args], cwd=ROOT)
        if result.returncode:
            # Missing zero set is an experimental result. Never silence unrelated errors.
            report = out / 'geometry.json'
            if not (dt and report.exists() and load(report).get('no_mesh_count') == 1):
                result.check_returncode()


def select_init(report, meshes):
    """Compare training statistics only. A geometric failure takes priority over losses."""
    candidates = {}
    for job in ['d24_in', 'd24_out']:
        m = meshes[job]
        row = report['runs'][job]
        require(m['checkpoint_sha256'] == row['checkpoint_sha256'] and
                m['config_sha256'] == row['runconf_sha256'] and m['scan_id'] == 24
                and m['resolution'] == 256, f'{job}: wrong mesh provenance')
        if m['no_mesh_count']:
            continue
        require(m['status'] == 'extracted' and m['faces'] > 0, f'{job}: extraction failed')
        x = row['mean']
        hit = x['Statistics/surface_hit_fraction']
        if hit > 0:
            candidates[job] = [hit, -x['Loss/normal_cos_loss'], -x['Loss/reproj_loss']]
    require(candidates, 'Neither initialization produced a usable surface')
    if len(candidates) == 1:
        return next(iter(candidates)), 'only usable zero set'
    # Differences below one percentage point of hit rate are considered ties.
    a, b = candidates['d24_in'], candidates['d24_out']
    for i, label in enumerate(['hit rate', 'normal loss', 'reprojection loss']):
        tolerance = 0.01 if i == 0 else 0.05 * max(abs(a[i]), abs(b[i]))
        if abs(a[i] - b[i]) > tolerance:
            return ('d24_in' if a[i] > b[i] else 'd24_out'), label
    return 'd24_out', 'tie: inward-facing cameras'


def lock(base):
    freeze(base)
    report = audit(base, list(JOBS))
    metrics = {job: load(base / 'metrics' / job / 'geometry.json') for job in JOBS}
    for job in ('s710_g0', 's710_g4'):
        m = metrics[job]
        require(m['checkpoint_sha256'] == report['runs'][job]['checkpoint_sha256']
                and m['runconf_sha256'] == report['runs'][job]['runconf_sha256']
                and m['seed'] == SEED and m['epoch'] == JOBS[job][3]
                and m['protocol']['scan_id'] == 710 and m['protocol']['stride'] == 5
                and m['protocol']['max_depth_m'] == 10 and not m['protocol']['roi_only']
                and m['protocol']['views'] == list(range(18)), f'{job}: missing full depth check')
    require(metrics['s710_g0']['sample_sha256'] == metrics['s710_g4']['sample_sha256'],
            'ScanNet comparison has different denominators')
    winner, reason = select_init(report, metrics)
    selection = dict(job=winner, criterion=reason, protocol_sha256=report['protocol_sha256'],
                     evaluation_sha256=digest(base / 'protocol/evaluation.json'),
                     checkpoint_sha256=report['runs'][winner]['checkpoint_sha256'],
                     mesh_sha256=metrics[winner]['mesh_sha256'],
                     configs={'DTU/24': JOBS[winner][0], 'DTU/40': JOBS[winner][0],
                              'TanksAndTemples/1': 'church_mono', 'TanksAndTemples/2': 'outdoor_building_mono',
                              'TanksAndTemples/3': 'outdoor_building_mono', 'ScanNet': 'scannet_mono_ablation'})
    target = base / 'protocol/selection.json'
    require(not target.exists() or load(target) == selection, 'Existing initialization lock differs')
    save(target, selection)
    print('Locked:', selection)
    return selection


def score(base):
    selection = lock(base)
    job = selection['job']
    mesh = base / 'metrics' / job / 'surface_mm.ply'
    require(digest(mesh) == selection['mesh_sha256'], 'Mesh differs from selection')
    subprocess.run([sys.executable, str(CODE / 'tools/eval_dtu_geometry.py'),
                    '--mesh', str(mesh), '--mesh-space', 'mm', '--scan-id', '24',
                    '--seed', str(SEED), '--output', str(base / 'metrics' / (job + '_score'))],
                   cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['freeze', 'train', 'audit', 'evaluate', 'lock', 'score'])
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--jobs', nargs='+', choices=list(JOBS), default=list(JOBS))
    args = p.parse_args()
    base = args.root.resolve()
    require(base.is_relative_to(ROOT / 'exp') and base != ROOT / 'exp',
            'Use an experiment subdirectory of exp/')
    require(len(set(args.jobs)) == len(args.jobs), 'Duplicate job IDs')
    if args.action == 'freeze':
        freeze(base)
    elif args.action == 'train':
        train(base, args.jobs)
    else:
        import torch
        torch.set_num_threads(1)
        if args.action in ('audit', 'evaluate'):
            (audit if args.action == 'audit' else evaluate)(base, args.jobs)
        elif args.action == 'lock':
            lock(base)
        else:
            score(base)


if __name__ == '__main__':
    main()
