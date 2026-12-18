"""CPU checks. Run with --real to validate the local scan24/40 reference packages."""

import argparse
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.io import loadmat
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_dtu_geometry as dtu


class TestDTU(unittest.TestCase):
    def test_identical_and_translated(self):
        # Separate the points by more than twice the largest shift so a
        # translated point's nearest neighbour remains the original point.
        pts = np.array([[0., 0, 0], [60, 20, 10], [110, -2, 0]])
        for offset in (0.0, 1.5, 20.0):
            pair = pts + [offset, 0, 0]
            m = dtu.summarize(dtu.distances(pts, pair, 1), dtu.distances(pair, pts, 1))
            self.assertEqual(m['cd_mm'], offset if offset < 20 else None)
            self.assertEqual(m['fscore_1mm'], float(offset <= 1))
            self.assertEqual(m['fscore_2mm'], float(offset <= 2))

    def test_nearest_neighbour_can_change(self):
        pts = np.array([[0., 0, 0], [10, -2, 0]])
        dist = dtu.distances(pts, pts + [20, 0, 0], 1)
        np.testing.assert_allclose(dist, [np.inf, np.sqrt(104)])

    def test_untruncated_fscore(self):
        m = dtu.summarize(np.array([0., 20., np.inf]), np.array([1., 3.]))
        self.assertEqual(m['accuracy_mm'], 0.)
        self.assertEqual(m['completeness_mm'], 2.)
        self.assertEqual(m['cd_mm'], 1.)
        self.assertAlmostEqual(m['accuracy_rejected_fraction'], 2/3)
        self.assertAlmostEqual(m['fscore_1mm'], 0.4)
        with self.assertRaises(ValueError):
            dtu.summarize(np.array([]), np.array([2.]))

    def test_sdf_grid_axis_order(self):
        box = np.array([[-1., -2, -3], [1, 2, 3]])
        m = dtu.extract_mesh(lambda xyz: xyz[:, 1] - 0.15, box, 17, 73)
        np.testing.assert_allclose(m.bounds, [[-1, .15, -3], [1, .15, 3]], atol=1e-6)
        self.assertIsNone(dtu.extract_mesh(lambda xyz: np.ones(len(xyz)), box, 13, 91))
        with self.assertRaises(ValueError):
            dtu.extract_mesh(lambda xyz: np.full(len(xyz), np.nan), box, 13, 91)

    def test_observation_mask_and_bounds(self):
        bb = np.array([[10., 20, 30], [12, 23, 34]])
        mask = np.zeros((3, 4, 5), bool)
        mask[1, 2, 3] = True
        a = np.array([[11.3, 22., 33.], [11., 21., 32.], [20., 20., 30.], [-51., 20., 30.]])
        cropped, observed = dtu.prediction_subsets(a, bb, 1., mask)
        np.testing.assert_equal(cropped, a[:3])
        np.testing.assert_equal(observed, a[:1])

    def test_triangle_sampling(self):
        mesh = trimesh.Trimesh(vertices=[[0., 0, 0], [2., 0, 0], [0., 2., 0]],
                               faces=[[0, 1, 2]], process=False)
        np.testing.assert_allclose(dtu.surface_samples(mesh, 1.),
                                   [[0, 0, 0], [2, 0, 0], [0, 2, 0], [.5, .5, 0]])

    def test_radius_matches_serial_greedy(self):
        rng = np.random.default_rng(123)
        pts = np.vstack([rng.random((400, 3)), np.zeros((3, 3))])
        for seed in (1, 7, 17):
            kept = []
            for i in np.random.default_rng(seed).permutation(len(pts)):
                if not kept or np.linalg.norm(pts[kept] - pts[i], axis=1).min() > 0.2:
                    kept.append(i)
            np.testing.assert_array_equal(dtu.thin(pts, seed), pts[sorted(kept)])


def verify_reference(scan):
    """Validate real crop and coordinate conversions without fitting a reconstruction."""
    scale, bb, res, mask = dtu.load_geometry(dtu.DATA, scan)
    root = dtu.DATA / 'evaluation'
    ref = np.asarray(trimesh.load(root / 'Points' / 'stl' / f'stl{scan:03}_total.ply',
                                  process=False).vertices)
    plane = loadmat(root / 'ObsMask' / f'Plane{scan}.mat')['P'].ravel()
    take = ref[np.random.default_rng(7).choice(len(ref), size=8192, replace=False)]
    cropped, seen = dtu.prediction_subsets(take, bb, res, mask)
    normalized = trimesh.transform_points(seen, np.linalg.inv(scale))
    restored = trimesh.transform_points(normalized, scale)
    np.testing.assert_allclose(restored, seen, rtol=0, atol=1e-9)
    bounds = dtu.extraction_bounds(bb, scale)
    assert len(seen) > 0 and np.all((normalized >= bounds[0]) & (normalized <= bounds[1]))
    above = int((ref @ plane[:3] + plane[3] > 0).sum())
    assert 0 < above < len(ref)
    # Compare fixed subsets with brute force, including cutoff misses.
    query = seen[:64] + [.5, 1.5, 0.]
    target = seen[:32].tolist() + cropped[256:1280].tolist()
    direct = np.linalg.norm(query[:, None] - np.asarray(target)[None], axis=-1).min(axis=1)
    expected = np.where(direct < 20, direct, np.inf)
    actual = dtu.distances(query, target, 1)
    np.testing.assert_allclose(actual, expected)
    return dict(scan=scan, reference_points=len(ref), above_plane=above,
                sample_count=len(take), observed_samples=len(seen), mm_per_unit=scale[0, 0],
                max_roundtrip_error_mm=np.abs(restored - seen).max(),
                brute_force_queries=len(actual), matches_brute_force=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDTU)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    checks = dict(synthetic_checks=result.testsRun, status='ok')
    if args.real:
        checks['references'] = [verify_reference(i) for i in (24, 40)]
    serialized = json.dumps(checks, allow_nan=False, indent=2)
    print(serialized)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'self_test.json').write_text(serialized + '\n', encoding='utf-8')
