"""CPU regressions for the ScanNet first-surface evaluation.

Run from the repository root using python code/tools/test_eval_surface_depth.py.
The optional scan710 fixture uses paired depth and camera data, not a GPU.
"""
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import eval_surface_depth as depth


class FirstHitTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rays = np.array([[0., 0., 1.], [0.8, -0.5, 1.], [-0.3, 0., 1.]])

    def trace(self, sdf, **kwargs):
        return depth.first_hits(sdf, self.rays, np.zeros(3), 1., device='cpu', **kwargs)

    def test_camera_z_and_scene_scale(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        pose[:3, 3] = [0.2, -0.3, 0.1]
        scale = depth.uniform_scale(np.diag([2.5, 2.5, 2.5, 1.]))
        rays = depth.camera_z_rays(np.array([0, 4, 8]), 3, np.eye(3), pose)
        # A plane 0.407 scene units along camera z, irrespective of ray length.
        def plane(x):
            return x[:, 0:1] - 0.607
        hits = depth.first_hits(plane, rays, pose[:3, 3], scale, device='cpu')
        np.testing.assert_allclose(hits, 1.0175, atol=1e-6)
        with self.assertRaises(ValueError):
            depth.uniform_scale(np.diag([1., 2., 1., 1.]))

    def test_hidden_surface_does_not_count(self):
        def layers(x):
            z = x[:, 2:3]
            return (z - 0.735) * (z - 2.02)
        hits = self.trace(layers, slab=7, ray_batch=2)
        np.testing.assert_allclose(hits, 0.735, atol=0.0001)
        stats = depth.summarize(np.full(3, 2.02), hits)
        self.assertEqual(stats['within_5cm'], 0)
        self.assertEqual(stats['misplaced'], 3)

    def test_slabs_first_last_and_no_hit(self):
        for position in (0.05, 0.69, 0.693, 1.33, 10.0):
            found = self.trace(lambda x: position - x[:, 2:3], slab=64)
            np.testing.assert_allclose(found, position, atol=1e-6)
        none = self.trace(lambda x: x[:, 2:3] - 10.1)
        self.assertTrue(np.isnan(none).all())
        stats = depth.summarize(np.ones(3), none)
        self.assertEqual(stats['no_hit_fraction'], 1)
        self.assertIsNone(stats['median_absolute_cm'])
        self.assertIsNone(depth.summarize(none[:0], none[:0])['within_5cm_fraction'])

    def test_retiring_rays_preserves_row_ids(self):
        # Plane z + 2x = 1.2, three distinct depths, some in later slabs.
        hits = self.trace(lambda x: (x[:, 2] + 2 * x[:, 0] - 1.2)[:, None], slab=20)
        np.testing.assert_allclose(hits, [1.2, 1.2/2.6, 3.0], atol=1e-6)
        with self.assertRaises(ValueError):
            self.trace(lambda x: x[:, 2:3] * float('nan'), max_cm=20)

    def test_paired_metrics_and_mask_guards(self):
        ref = np.ones(4)
        old = np.array([np.nan, 1.2, 1., 1.])
        hits = np.array([1.02, 0.99, np.nan, 1.1])
        stats = depth.summarize(ref, hits, old)
        self.assertEqual(stats['count'], 4)
        self.assertEqual(stats['within_5cm_fraction'], 0.5)
        self.assertEqual(stats['misplaced_fraction'], 0.25)
        self.assertEqual(stats['no_hit_fraction'], 0.25)
        self.assertEqual(stats['recovered_vs_baseline'], 2)
        self.assertEqual(stats['recovered_no_hit'], 1)
        self.assertEqual(stats['lost_vs_baseline'], 2)
        self.assertAlmostEqual(stats['median_absolute_cm'], 2.)
        self.assertAlmostEqual(stats['median_signed_cm'], 2.)
        with patch.object(np, 'load', return_value=MagicMock()) as read:
            read.return_value.__enter__.return_value = dict(hit_m=hits, sample_sha256=np.array('same'))
            self.assertIs(depth.paired_baseline(depth.ROOT, 'same', 4), hits)
            with self.assertRaises(ValueError):
                depth.paired_baseline(depth.ROOT, 'different', 4)


class Scan710Regression(unittest.TestCase):
    def test_sample_ids_against_existing_experiment(self):
        scene = depth.ROOT / 'data' / 'ScanNet' / 'scan710'
        if not (scene / 'depth').is_dir():
            self.skipTest('scan710 paired depth is unavailable')
        shape = (468, 624)
        polygons = depth.load_regions(depth.CODE / 'confs' / 'scan710_plane_regions.json', 710, shape, 18)
        samples, _, scale = depth.collect_samples(scene, 710, shape, 18, range(18), 5, 1000, polygons, False)
        self.assertAlmostEqual(scale, 2.506025, places=5)
        self.assertEqual(samples['roi/wall_left_of_curtain'].sum(), 5896)
        self.assertEqual(samples['roi/exposed_floor'].sum(), 3644)
        self.assertEqual(samples['roi_inside'].sum(), 9540)
        self.assertEqual(len(samples['pixel_id']), 193897)
        self.assertEqual(samples['weak'].sum(), 149212)
        inside, _, _ = depth.collect_samples(scene, 710, shape, 18, range(18), 5, 318, polygons, True)
        for key in inside:
            np.testing.assert_array_equal(inside[key], samples[key][samples['roi_inside']])


if __name__ == '__main__':
    unittest.main(verbosity=2)
