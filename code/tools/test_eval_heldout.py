"""CPU regression checks for eval_heldout.py. No model training or downloads."""

import argparse
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import eval_heldout as ev


class HeldOutTests(unittest.TestCase):
    def test_local_splits(self):
        entries = json.loads((ev.ROOT / 'data/reconstruction_dataset.json').read_text('utf8'))
        selected = [x for x in entries['scenes'] if x['held_out_views']]
        if any(not (ev.ROOT / x['path'] / 'test').exists() for x in selected):
            self.skipTest('Requires the five local evaluation scenes')
        count, unpreviewed = 0, 0
        for x in selected:
            split, intr, poses = ev.read_split(ev.ROOT / x['path'], tuple(x['image_size_hw']), x)
            n = x['held_out_views']
            self.assertEqual(len(intr), n)
            self.assertEqual(len(poses), n)
            self.assertEqual(len(split['nearest_train_idx']), n)
            self.assertTrue(all(0 <= idx < x['training_views'] for idx in split['nearest_train_idx']))
            count += n
            if x['dataset'] == 'TanksAndTemples':
                self.assertEqual(ev.select_views(n, 4), list(ev.PREVIEWS[x['scan_id']]))
                unpreviewed += n - 4
        self.assertEqual((count, unpreviewed), (269, 243))

    def test_selection(self):
        self.assertEqual(ev.select_views(7), list(range(7)))
        self.assertEqual(ev.select_views(52, 4), [0, 17, 34, 51])
        self.assertEqual(ev.select_views(7, view_ids=[4, 0]), [0, 4])
        for n in (0, 8):
            with self.assertRaises(ValueError):
                ev.select_views(7, n)
        for ids in ([], [2, 2], [-1], [7]):
            with self.assertRaises(ValueError):
                ev.select_views(7, view_ids=ids)

    def test_first_hits(self):
        z = torch.arange(4, dtype=torch.float32).repeat(5, 1)
        sdf = torch.tensor([[1, -1, 1, 1], [-1, -1, -1, -1], [0, 1, 2, -2],
                            [-1, 0, 1, 0], [1, 1, 1, 0]], dtype=torch.float32)
        expected = torch.tensor([0.5, torch.inf, 2.5, 1., 3.])
        torch.testing.assert_close(ev.first_hits(z, sdf), expected)

    def test_full_frame_metrics(self):
        rgb = np.zeros((23, 27, 3), np.float32)
        equal = ev.image_scores(rgb, rgb)
        self.assertEqual((equal['ssim'], equal['rgb_l1'], equal['lpips']), (1., 0., None))
        self.assertAlmostEqual(ev.image_scores(rgb, rgb + 0.1)['psnr_db'], 20., places=5)
        with self.assertRaises(ValueError):
            ev.image_scores(rgb, rgb + np.nan)

        def check_inputs(pred, gt):
            self.assertEqual(tuple(gt.shape), (1, 3, 23, 27))
            self.assertTrue((pred == -1).all() and (gt == 1).all())
            return torch.tensor([0.25])

        self.assertAlmostEqual(ev.image_scores(rgb, rgb + 1, check_inputs)['lpips'], 0.25)

    def test_cached_lpips(self):
        # Use the real network when available. Missing weights are not a pass.
        weights = Path(torch.hub.get_dir()) / 'checkpoints/alexnet-owt-7be5be79.pth'
        if not weights.exists():
            self.skipTest('LPIPS check needs cached AlexNet weights')
        metric, _ = ev.make_lpips('cpu')
        rgb = np.random.default_rng(42).random((64, 64, 3), dtype=np.float32)
        self.assertAlmostEqual(ev.image_scores(rgb, rgb, metric)['lpips'], 0., places=6)
        self.assertGreater(ev.image_scores(rgb, 1 - rgb, metric)['lpips'], 0.)


class SplitTests(unittest.TestCase):
    def setUp(self):
        scratch = ev.ROOT / 'exp/thesis_v1/checks/rgb'
        scratch.mkdir(exist_ok=True, parents=True)
        work = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.scene = self.root / 'scene'
        self.test = self.scene / 'test'
        self.test.mkdir(parents=True)
        for folder, offset in ((self.scene, 0), (self.test, 3)):
            camera = {}
            for i in range(2):
                Image.new('RGB', (32, 16), (i + offset, 65, 120)).save(folder / f'{i:06d}_rgb.png')
                world = np.eye(4)
                world[0, 3] = -float(offset + i)
                camera[f'world_mat_{i}'] = world
                camera[f'scale_mat_{i}'] = np.eye(4)
            np.savez(folder / 'cameras.npz', **camera)
        ev.save_json(self.scene / 'metadata.json', {'images': [{'name': 'a'}, {'name': 'b'}]})
        ev.save_json(self.test / 'frames.json', {'000000_rgb.png': 'c', '000001_rgb.png': 'd'})
        self.entry = dict(dataset='DTU', scan_id=24, path=str(self.scene), image_size_hw=[16, 32],
                          training_views=2, held_out_views=2)

    def test_duplicate_names(self):
        ev.save_json(self.test / 'frames.json', {'000000_rgb.png': 'c', '000001_rgb.png': 'a'})
        with self.assertRaisesRegex(ValueError, 'Duplicate original RGB'):
            ev.read_split(self.scene, (16, 32), self.entry)

    def test_duplicate_pixels(self):
        with Image.open(self.scene / '000001_rgb.png') as copy:
            copy.save(self.test / '000000_rgb.png', compress_level=0)
        with self.assertRaisesRegex(ValueError, 'Duplicate decoded RGB'):
            ev.read_split(self.scene, (16, 32), self.entry)

    def test_duplicate_cameras(self):
        previous = self.scene / 'cameras.npz'
        (self.test / 'cameras.npz').write_bytes(previous.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Duplicate projection'):
            ev.read_split(self.scene, (16, 32), self.entry)

    def test_resume(self):
        run = self.root / 'run'
        checkpoints = run / 'checkpoints/ModelParameters'
        checkpoints.mkdir(parents=True)
        checkpoint = checkpoints / '7.pth'
        checkpoint.write_bytes(b'checkpoint')
        (run / 'runconf.conf').write_text(
            'dataset { data_dir = "DTU", scan_id = 24, img_res = [16, 32] }', encoding='utf-8')
        output = self.root / 'out'
        args = argparse.Namespace(run_dir=run, output=output, manifest=self.root / 'dataset.json',
                                  epoch=7, seed=7, skip_lpips=True, lpips_device='cpu',
                                  chunk_size=8, num_views=None, view_ids=None)
        ev.save_json(args.manifest, {'scenes': [self.entry]})
        rendered = (np.zeros((16, 32, 3), np.float32),
                    dict(surface_hit_fraction=0.8, no_hit_fraction=0.2, texture_fallback_fraction=None))
        with patch.object(ev, 'load_model'), patch.object(ev.os, 'chdir'), \
                patch.object(ev, 'render', side_effect=[rendered, RuntimeError('interrupted'), rendered]) as mock, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                ev.evaluate(args)
            self.assertFalse(json.loads((output / 'summary.json').read_text())['complete'])
            ev.evaluate(args)
            summary = json.loads((output / 'summary.json').read_text())
            self.assertTrue(summary['full_split'])
            self.assertIsNone(summary['mean']['lpips'])
            with (output / 'per_view.csv').open(encoding='utf-8', newline='') as table:
                self.assertEqual([r['nearest_train_idx'] for r in csv.DictReader(table)], ['1', '1'])
            ev.evaluate(args)
            self.assertEqual(mock.call_count, 3)
            checkpoint.write_bytes(b'new model')
            with self.assertRaisesRegex(ValueError, 'inputs changed'):
                ev.evaluate(args)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
