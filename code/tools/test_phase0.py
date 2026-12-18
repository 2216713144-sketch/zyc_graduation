"""Regression tests for selecting the DTU initialization without reference scores."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import phase0


class Controls(unittest.TestCase):
    def setUp(self):
        self.report = {'runs': {}}
        self.meshes = {}
        for key in ('d24_in', 'd24_out'):
            provenance = dict(checkpoint_sha256=key, runconf_sha256=key)
            mean = {'Statistics/surface_hit_fraction': 0.99,
                    'Loss/normal_cos_loss': 0.15, 'Loss/reproj_loss': 8.}
            self.report['runs'][key] = dict(mean=mean, **provenance)
            self.meshes[key] = dict(checkpoint_sha256=key, config_sha256=key, scan_id=24,
                                    resolution=256, no_mesh_count=0, status='extracted', faces=50)

    def pick(self):
        return phase0.select_init(self.report, self.meshes)[0]

    def test_priority(self):
        self.assertEqual(self.pick(), 'd24_out')
        m = self.report['runs']['d24_in']['mean']
        m['Loss/reproj_loss'] = 3
        self.assertEqual(self.pick(), 'd24_in')
        m['Loss/normal_cos_loss'] = 0.4
        self.assertEqual(self.pick(), 'd24_out')
        self.report['runs']['d24_out']['mean']['Statistics/surface_hit_fraction'] = 0.6
        self.assertEqual(self.pick(), 'd24_in')
        self.meshes['d24_in']['no_mesh_count'] = 1
        self.assertEqual(self.pick(), 'd24_out')
        self.meshes['d24_out']['no_mesh_count'] = 1
        with self.assertRaisesRegex(ValueError, 'Neither'):
            self.pick()

    def test_mismatch(self):
        self.meshes['d24_out']['checkpoint_sha256'] = 'stale'
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.pick()

    def test_manifest_preserves_splits_and_dtu_references(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'
            barn = dict(dataset='TanksAndTemples', held_out_views=52, geometry_reference=None)
            dtu = dict(dataset='DTU', held_out_views=7, geometry_reference=['scan24.ply'])

            def fields():
                phase0.save(path, dict(scenes=[barn, dtu]))
                return phase0.phase0_manifest(path)

            original = fields()
            barn['geometry_reference'] = ['Barn.ply']
            self.assertEqual(original, fields())
            barn['held_out_views'] -= 1
            self.assertNotEqual(original, fields())
            barn['held_out_views'] += 1
            dtu['geometry_reference'] = ['scan40.ply']
            self.assertNotEqual(original, fields())

    def test_same_dtu_settings_except_initialization(self):
        def controls(job):
            conf = phase0.config_for(job).as_plain_ordered_dict()
            net = conf['model']['implicit_network']
            init = net.pop('inside_outside'), net.pop('bias')
            return conf, init
        base, a = controls('d24_in')
        exterior, b = controls('d24_out')
        self.assertEqual((a, b), ((True, 0.9), (False, 0.5)))
        self.assertEqual(base, exterior)


class Sampling(unittest.TestCase):
    def test_reject_repeated_view_and_truncated_log(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sampling.jsonl'
            rows = [dict(images=[idx], step=i, pixels=1024, uv_sha256='ab' * 32)
                    for i, idx in enumerate([0, 1, 1, 0], start=1)]

            def check():
                path.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf8')
                phase0.check_sampling(path, epoch=2, views=2)

            check()
            rows[-1]['images'] = [1]
            with self.assertRaisesRegex(ValueError, 'repeated view'):
                check()
            rows.pop()
            with self.assertRaisesRegex(ValueError, 'missing sampling'):
                check()

    def test_random_draws_do_not_change_pixels(self):
        import torch
        sys.path.insert(0, str(phase0.CODE))
        from datasets.scene_dataset import SceneDataset, SceneDatasetDN
        for cls in (SceneDataset, SceneDatasetDN):
            dataset = cls.__new__(cls)
            dataset.total_pixels = 100

            def sample(extra_draws):
                rng = torch.Generator().manual_seed(8)
                result = []
                for i in range(4):
                    torch.rand(extra_draws * i)
                    dataset.change_sampling_idx(16, generator=rng)
                    result.append(dataset.sampling_idx.tolist())
                return result

            self.assertEqual(sample(0), sample(57))


if __name__ == '__main__':
    unittest.main(verbosity=2)
