"""Select building-model views from the MonoSDF DTU release, with held-out RGB and cameras."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def prepare(source, output):
    paths = sorted((source / 'image').glob('*.png'))
    if not paths:
        raise ValueError(f'No original PNG images in {source / "image"}')
    if (output / 'cameras.npz').exists():
        raise FileExistsError(output / 'cameras.npz')

    size = (384, 288)
    with Image.open(paths[0]) as image:
        width, height = image.size
    resize = np.diag([size[0] / width, size[1] / height, 1, 1])
    with np.load(source / 'cameras.npz') as source_cameras:
        world = [source_cameras[f'world_mat_{i}'].astype(np.float64) for i in range(len(paths))]
        scale = source_cameras['scale_mat_0'].astype(np.float64)
        for i in range(1, len(paths)):
            np.testing.assert_allclose(scale, source_cameras[f'scale_mat_{i}'])
    centers = []
    for matrix in world:
        K, _, center = cv2.decomposeProjectionMatrix((matrix @ scale)[:3])[:3]
        K = K / K[2, 2]
        if abs(K[0, 2] / width - 0.5) > 0.2 or abs(K[1, 2] / height - 0.5) > 0.2:
            raise ValueError('Original images and camera intrinsics disagree')
        centers.append((center[:3] / center[3]).ravel())
    multiplier = max(np.linalg.norm(centers, axis=1)) / 1.1
    scale = scale @ np.diag([multiplier, multiplier, multiplier, 1])
    test_indices = list(range(0, len(paths), 8))
    train_indices = [i for i in range(len(paths)) if i not in test_indices]
    if len(train_indices) > 40:
        train_indices = [train_indices[i] for i in np.linspace(0, len(train_indices) - 1, 40).round().astype(int)]

    def export(indices, directory):
        directory.mkdir(parents=True, exist_ok=True)
        matrices, names = {}, {}
        for i, original in enumerate(indices):
            filename = f'{i:06d}_rgb.png'
            with Image.open(paths[original]) as image:
                if image.size != (width, height):
                    raise ValueError(f'Unexpected source dimensions in {paths[original]}')
                image.convert('RGB').resize(size, Image.Resampling.LANCZOS).save(directory / filename)
            matrices[f'world_mat_{i}'] = (resize @ world[original]).astype(np.float32)
            matrices[f'scale_mat_{i}'] = scale.astype(np.float32)
            names[filename] = paths[original].name
        np.savez(directory / 'cameras.npz', **matrices)
        return names

    train = export(train_indices, output)
    test = export(test_indices, output / 'test')
    (output / 'metadata.json').write_text(json.dumps({
        'size': list(reversed(size)), 'source': str(source),
        'images': [{'name': name} for name in train.values()],
    }, indent=2), encoding='utf8')
    (output / 'test/frames.json').write_text(json.dumps(test, indent=2), encoding='utf8')
    print(f'{output}: {len(train)} training and {len(test)} held-out views')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output.resolve())
