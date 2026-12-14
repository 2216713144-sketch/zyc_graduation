"""Verify the selected training scenes and record their frame counts and splits."""

import argparse
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from pyhocon import ConfigFactory
import torch


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from datasets.scene_dataset import SceneDatasetDN


def scenes(family):
    if family == 'TanksAndTemples':
        return [(1, 'Church'), (2, 'Barn'), (3, 'Courthouse')]
    if family == 'DTU':
        return [(24, 'scan24'), (40, 'scan40')]
    directories = (CODE.parent / 'data' / family).glob('scan*')
    return sorted((int(path.name[4:]), path.name) for path in directories if path.name[4:].isdigit())


CONFIGS = {
    'TanksAndTemples': 'church_mono.conf', 'ScanNet': 'scannet_mono.conf',
    'Replica': 'replica_mono.conf', 'DTU': 'dtu_building_mono.conf',
}


def inspect(family, scan_id, name):
    config = CONFIGS[family]
    settings = dict(ConfigFactory.parse_file(CODE / 'confs' / config)['dataset'])
    settings['scan_id'] = scan_id
    height, width = settings['img_res']
    root = CODE.parent / 'data' / family / f'scan{scan_id}'
    rgbs = sorted(root.glob('*_rgb.png'))
    expected = {p.name.removesuffix('_rgb.png') for p in rgbs}
    for suffix in ('_depth.npy', '_normal.npy'):
        actual = {p.name.removesuffix(suffix) for p in root.glob(f'*{suffix}')}
        if not expected or actual != expected:
            raise ValueError(f'Missing or excess image pairs for {suffix}')
    with contextlib.redirect_stdout(io.StringIO()):
        dataset = SceneDatasetDN(**settings)
    if len(dataset) < 2:
        raise ValueError('Expected at least two training views')
    dataset.change_sampling_idx(64)
    high_confidence = []
    for i in range(len(dataset)):
        with Image.open(rgbs[i]) as image:
            if image.size != (width, height):
                raise ValueError(f'Unexpected dimensions in {rgbs[i].name}')
        match = dataset.match_dicts[i]
        j = int(match['match_idx'])
        if not 0 <= j < len(dataset) or j == i:
            raise ValueError(f'Invalid match {i} -> {j}')
        pixels = match['kpts_B']
        if tuple(pixels.shape) != (height * width, 2):
            raise ValueError(f'Unexpected match shape for {i}')
        certainty = match['certainty'].reshape(-1)
        if certainty.numel() != height * width or not torch.isfinite(certainty).all():
            raise ValueError(f'Invalid certainty for {i}')
        confident = certainty > 0.5
        for dim, limit in enumerate((width, height)):
            if ((pixels[confident, dim] < 0) | (pixels[confident, dim] >= limit)).any():
                raise ValueError(f'Out-of-bounds high-confidence match for {i}')
        high_confidence.append(int(confident.sum()))
        _, sample, targets = dataset[i]
        if any(not torch.isfinite(t).all() for t in (*sample.values(), *targets.values())):
            raise ValueError(f'Non-finite training data for {i}')
    test_dir = root / 'test'
    test_count = None
    if test_dir.is_dir():
        metadata = json.loads((root / 'metadata.json').read_text(encoding='utf8'))
        frames = json.loads((test_dir / 'frames.json').read_text(encoding='utf8'))
        train = {item['name'] for item in metadata['images']}
        if train & set(frames.values()) or len(set(frames.values())) != len(frames):
            raise ValueError('Test split contains train views or duplicates')
        if set(frames) != {p.name for p in test_dir.glob('*_rgb.png')}:
            raise ValueError('Test split and RGB files disagree')
        with np.load(test_dir / 'cameras.npz') as cams:
            for i, filename in enumerate(sorted(frames)):
                with Image.open(test_dir / filename) as image:
                    if image.size != (width, height):
                        raise ValueError(f'Unexpected test dimensions in {filename}')
                if not np.isfinite(cams[f'world_mat_{i}']).all():
                    raise ValueError(f'Invalid test camera for {filename}')
                np.testing.assert_allclose(cams[f'scale_mat_{i}'], dataset.get_scale_mat())
        test_count = len(frames)
    mono_aligned = sum(bool(item['ok']) for item in dataset.mono_stats) if dataset.use_mono_depth else None
    return {
        'dataset': family, 'scene': name, 'scan_id': scan_id, 'config': f'code/confs/{config}',
        'path': f'data/{family}/scan{scan_id}', 'image_size_hw': [height, width],
        'training_views': len(dataset), 'held_out_views': test_count,
        'min_high_confidence_matches': min(high_confidence), 'mono_aligned_views': mono_aligned,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--families', nargs='+', choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve() if args.output else None
    os.chdir(CODE)
    torch.set_num_threads(1)
    records, failures = [], []
    for family in args.families:
        candidates = scenes(family)
        if not candidates:
            failures.append({'dataset': family, 'error': 'No scenes found'})
        for scan_id, name in candidates:
            try:
                record = inspect(family, scan_id, name)
                records.append(record)
                print('OK', record, flush=True)
            except (AssertionError, KeyError, RuntimeError, ValueError, OSError, IndexError) as error:
                failure = {'dataset': family, 'scene': name, 'scan_id': scan_id, 'error': str(error)}
                failures.append(failure)
                print('FAILED', failure, flush=True)
            gc.collect()
    if output:
        output.write_text(json.dumps({'scenes': records, 'failures': failures}, indent=2) + '\n', encoding='utf8')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
