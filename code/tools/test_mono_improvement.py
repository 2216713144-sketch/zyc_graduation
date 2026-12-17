"""
改进一 · 单元测试（合成数据，无需数据集/GPU）
    cd code && python tools/test_mono_improvement.py
需要 numpy；若安装了 torch 还会测试 loss.py 中的单目深度损失（CPU）。
"""
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from datasets import mono_align as ma  # noqa: E402

H, W = 120, 160
rng = np.random.RandomState(0)


def synth_scene():
    yy, xx = np.mgrid[0:H, 0:W]
    z = 1.0 + 2.0 * (xx / W) + 0.5 * np.sin(yy / 15.0)            # 真实 z 深度 1~3.5
    z = z.reshape(-1).astype(np.float32)
    cert = rng.uniform(0, 1, z.size).astype(np.float32)
    z_tri = z.copy()
    low = cert < 0.5                                              # 低置信度：三角深度是垃圾
    z_tri[low] = rng.uniform(0.1, 10, low.sum())
    hi_out = (cert > 0.8) & (rng.uniform(0, 1, z.size) < 0.05)    # 5% 高置信度离群点
    z_tri[hi_out] *= rng.uniform(1.5, 3.0, hi_out.sum())
    return z, z_tri, cert


def check(name, cond):
    print('[{}] {}'.format('PASS' if cond else 'FAIL', name))
    if not cond:
        check.failed = True


check.failed = False


def test_alignment():
    z, z_tri, cert = synth_scene()
    noise = rng.normal(0, 0.005, z.size)
    mono_depth = (z - 0.3) / 2.0 + noise                          # 仿射深度
    mono_disp = 2.5 / z + 0.1 + noise * 0.2                       # 仿射逆深度（Depth Anything 风格）

    t, cd, cp = ma.detect_mono_type(mono_depth, z_tri, cert)
    check('detect depth (corr_d={:.3f}, corr_disp={:.3f})'.format(cd, cp), t == 'depth')
    t, cd, cp = ma.detect_mono_type(mono_disp, z_tri, cert)
    check('detect disparity (corr_d={:.3f}, corr_disp={:.3f})'.format(cd, cp), t == 'disparity')

    for name, mono, mt in [('depth', mono_depth, 'depth'), ('disparity', mono_disp, 'disparity')]:
        r = ma.align_mono_depth(mono, z_tri, cert, mt, holdout=0.2)
        gt_err = ma.abs_rel(r['depth'][r['valid']], z[r['valid']])
        check('{}: align ok, s>0'.format(name), r['ok'] and r['s'] > 0)
        check('{}: AbsRel vs true depth {:.4f} < 0.02'.format(name, gt_err), gt_err < 0.02)
        check('{}: valid ratio {:.1%} > 95%'.format(name, r['valid'].mean()), r['valid'].mean() > 0.95)
        check('{}: holdout AbsRel {:.4f} <= median-scale baseline {:.4f}'.format(
            name, r['absrel_holdout'], r['absrel_holdout_median_scale']),
            r['absrel_holdout'] <= r['absrel_holdout_median_scale'])

    # 表示用错（把逆深度当深度）时应明显变差 —— 说明统一表示是必要的
    wrong = ma.align_mono_depth(mono_disp, z_tri, cert, 'depth')
    right = ma.align_mono_depth(mono_disp, z_tri, cert, 'disparity')
    wrong_err = ma.abs_rel(wrong['depth'][wrong['valid']], z[wrong['valid']]) if wrong['ok'] else np.inf
    right_err = ma.abs_rel(right['depth'][right['valid']], z[right['valid']])
    check('wrong representation is worse ({:.4f} vs {:.4f})'.format(wrong_err, right_err), wrong_err > 3 * right_err)

    # 点数不足 -> 失败；fallback 生效
    few = np.where(rng.uniform(0, 1, z.size) < 0.001, 0.9, 0.6).astype(np.float32)
    r = ma.align_mono_depth(mono_depth, z, few, 'depth', cert_thresh=0.8, min_points=500)
    check('too few points -> not ok', not r['ok'])
    r = ma.align_with_fallback(mono_depth, z, few, 'depth', cert_thresh=0.8, min_points=500, fallback_thresh=0.5)
    check('fallback threshold -> ok', r['ok'])


def test_weights():
    c = np.array([0.0, 0.3, 0.5, 0.9, 1.0])
    ws = ma.complementary_weight(c, 'soft', 0.1)
    check('soft weight monotonic decreasing in certainty', np.all(np.diff(ws) < 0))
    check('soft weight range [0.1, 1]', np.isclose(ws[0], 1.0) and np.isclose(ws[-1], 0.1))
    wh = ma.complementary_weight(c, 'hard', 0.1, 0.5)
    check('hard weight complementary to tri cert_mask', np.allclose(wh, [1, 1, 0.1, 0.1, 0.1]))
    check('gated weights reach zero at the triangulation threshold',
          np.allclose(ma.complementary_weight(c, 'gated', cert_thresh=0.5), [1., 0.4, 0., 0., 0.]))


def test_cross_view_verification():
    h, w = 24, 32
    depths = np.full((2, h, w), 2., dtype=np.float32)
    valid = np.ones_like(depths, dtype=bool)
    candidates = valid.copy()
    k = np.repeat(np.array([[[40., 0., 16.], [0., 40., 12.], [0., 0., 1.]]]), 2, axis=0)
    pose = np.repeat(np.eye(4)[None], 2, axis=0)
    pose[1, 0, 3] = 0.3
    args = (valid, candidates, k, pose, (h, w))
    original = ma.verify_in_other_views(depths, *args)[0].reshape(h, w)
    check('same plane is verified in the overlapping image area', original[12, 16])
    check('a point outside the second image is not verified', not original[12, 1])
    depths[1, 8:16, 6:14] = 1.5
    occluded = ma.verify_in_other_views(depths, *args)[0].reshape(h, w)
    check('a nearer surface in the second view blocks verification', not occluded[12, 16])
    check('the agreeing area is still verified', occluded[5, 16])
    pose[1] = pose[0]
    check('a duplicate camera gives no independent parallax', not ma.verify_in_other_views(depths, *args)[0].any())

    certainty = [np.linspace(0, 0.49, h * w)]
    pool = [candidates[0].ravel()]
    control = ma.sample_matched_coverage(pool, [original.ravel()], certainty, 0.5)[0]
    strata = (certainty[0] / 0.5 * 20).astype(int)
    count = lambda mask: np.bincount(strata[mask], minlength=20)
    check('random control matches the count in each confidence bin',
          np.array_equal(count(control), count(original.ravel())) and not np.array_equal(control, original.ravel()))


def test_loss_torch():
    try:
        import torch
    except ModuleNotFoundError as e:
        print('[SKIP] torch loss test ({})'.format(e))
        return
    from model.loss import MonoSDFLoss
    L = MonoSDFLoss('torch.nn.L1Loss', 0.1, mono_depth_weight=0.05, mono_weight_mode='soft', mono_min_weight=0.1)
    N = 1024
    mono = torch.rand(1, N, 1) * 2 + 1
    valid = torch.ones(1, N, 1)
    cert = torch.rand(1, N, 1)
    loss0, _ = L.get_mono_depth_loss(mono.reshape(-1, 1), mono, valid, cert)
    check('mono loss == 0 when render == mono ({:.2e})'.format(loss0.item()), loss0.item() < 1e-6)
    pred = (mono.reshape(-1, 1) * 1.1).requires_grad_(True)
    loss1, w = L.get_mono_depth_loss(pred, mono, valid, cert)
    check('mono loss == 0.1 for 10% scale error ({:.4f})'.format(loss1.item()), abs(loss1.item() - 0.1) < 1e-4)
    loss1.backward()
    check('gradient flows to rendered depth', pred.grad is not None and pred.grad.abs().sum() > 0)
    g = pred.grad.reshape(-1)
    c = cert.reshape(-1)
    check('low-certainty pixels receive larger gradient',
          g[c < 0.2].abs().mean() > 3 * g[c > 0.8].abs().mean())
    loss2, w2 = L.get_mono_depth_loss(pred.detach(), mono, torch.zeros_like(valid), cert)
    check('invalid mono -> zero loss, no NaN', loss2.item() == 0 and not torch.isnan(loss2))

    gated = MonoSDFLoss('torch.nn.L1Loss', 0.1, mono_weight_mode='gated', mono_min_support=0.25)
    pred = torch.tensor([2., 2., 2., float('nan')], requires_grad=True)
    target = torch.tensor([1., 1., float('inf'), 1.])
    confidence = torch.tensor([0.45, 0.9, 0.0, float('nan')])
    loss, weights = gated.get_mono_depth_loss(pred, target, torch.ones_like(target), confidence)
    loss.backward()
    check('gated loss ignores reliable matches and nonfinite values, including their gradients',
          torch.allclose(weights, torch.tensor([0.1, 0., 0., 0.])) and torch.equal(pred.grad[1:], torch.zeros(3)))
    check('small weight sum is not amplified back into full supervision',
          abs(loss.item() - 0.1) < 1e-6 and abs(pred.grad[0].item() - 0.1) < 1e-6)


def test_plane_fill():
    from datasets import mono_plane

    h = w = 64
    k = np.repeat(np.array([[[50., 0., 32.], [0., 50., 32.], [0., 0., 1.]]]), 2, axis=0)
    pose = np.repeat(np.eye(4)[None], 2, axis=0)
    pose[1, 0, 3] = 0.2
    y, x = np.mgrid[:h, :w]
    roi = ((x >= 5) & (x < 59) & (y >= 5) & (y < 59)).ravel()
    anchors = [((x < 26) | (x >= 39)).ravel() & roi for _ in range(2)]
    depth = [np.full(h * w, 2.0) for _ in range(2)]
    depth[0][32 * w + 32] = 1.0  # nearer foreground object
    valid = [np.ones(h * w, dtype=bool) for _ in range(2)]
    conf = [np.zeros(h * w) for _ in range(2)]
    regions = {'plane': {0: roi, 1: roi}}
    args = (conf, k, pose, (h, w), regions)
    result, stats = mono_plane.fill_planes(depth, valid, anchors, *args)
    check('plane fills the interior gap', np.isclose(result[0][30 * w + 32], 2.0))
    check('plane preserves confirmed points and skips an occluder',
          not result[0][anchors[0]].any() and result[0][32 * w + 32] == 0)
    check('plane fill is restricted to the annotated region', not result[0][~roi].any())
    anchors[1].fill(False)
    result, _ = mono_plane.fill_planes(depth, valid, anchors, *args)
    check('plane is skipped without support in two views', not any(x.any() for x in result))


def test_behind_camera_reproj_guard():
    try:
        import torch
    except ImportError:
        print('[SKIP] torch not installed; skipping behind-camera reproj guard test')
        return
    from utils import rend_util

    pose = torch.eye(4).unsqueeze(0)
    intrinsics = torch.tensor([[[100., 0., 50., 0.],
                                [0., 100., 50., 0.],
                                [0., 0., 1., 0.],
                                [0., 0., 0., 1.]]])
    world_coords = torch.tensor([[[0.1, -0.2, 2.0],
                                  [0.5, 0.5, -0.5],
                                  [0.5, -0.5, 1e-6],
                                  [0.3, 0.4, 0.0]]], requires_grad=True)
    target_uv = torch.tensor([[[50., 50.],
                               [50., 50.],
                               [50., 50.],
                               [50., 50.]]])

    proj_uv, proj_z = rend_util.world_to_cam(
        world_coords, pose, intrinsics, return_depth=True, min_z=0.05
    )
    valid_reproj = (proj_z > 0.05).detach()
    uv_diff = torch.norm(proj_uv - target_uv, dim=-1)
    masked_loss = torch.where(valid_reproj, uv_diff, torch.zeros_like(uv_diff)).sum() / valid_reproj.float().sum()
    masked_loss.backward()

    expected_uv0 = torch.tensor([100. * (0.1 / 2.0) + 50., 100. * (-0.2 / 2.0) + 50.])
    expected_err0 = torch.norm(expected_uv0 - target_uv[0, 0]).item()

    check('world_to_cam returns exact depths and mask for mixed points',
          torch.allclose(proj_z, torch.tensor([[2.0, -0.5, 1e-6, 0.0]]))
          and torch.equal(valid_reproj, torch.tensor([[True, False, False, False]])))
    check('masked loss keeps only valid front point error',
          torch.isfinite(masked_loss) and abs(masked_loss.item() - expected_err0) < 1e-4)
    check('gradients are finite and zero for behind-camera / zero-z points',
          torch.isfinite(world_coords.grad).all()
          and world_coords.grad[0, 0].abs().sum().item() > 0
          and torch.equal(world_coords.grad[0, 1:], torch.zeros(3, 3)))

    if torch.cuda.is_available():
        from model.loss import MonoSDFLoss
        L = MonoSDFLoss('torch.nn.L1Loss', 0.1, reproj_weight=0.01, tri_depth_weight=0.01, cert_thresh=0.5)
        rgb_vals = torch.full((4, 3), 0.5, device='cuda', requires_grad=True)
        grad_theta = torch.ones((4, 3), device='cuda', requires_grad=True)
        grad_theta_nei = torch.ones((4, 3), device='cuda', requires_grad=True)
        normal_map = torch.tensor([[0., 0., 1.]] * 4, device='cuda', requires_grad=True)
        sdf = torch.cat([torch.ones((4, 1), device='cuda'), -torch.ones((4, 1), device='cuda')], dim=-1)
        uv_diff_norm = torch.full((1, 4), 9000.0, device='cuda', requires_grad=True)
        tri_depth_values = torch.full((1, 4), 0.2, device='cuda', requires_grad=True)
        model_outputs = {
            'rgb_values': rgb_vals,
            'grad_theta': grad_theta,
            'grad_theta_nei': grad_theta_nei,
            'normal_map': normal_map,
            'depth_values': torch.ones((4, 1), device='cuda'),
            'sdf': sdf,
            'uv_diff_norm': uv_diff_norm,
            'tri_depth_values': tri_depth_values,
            'certainty': torch.full((1, 4, 1), 0.9, device='cuda'),
            'sampson_weight': torch.ones((1, 4), device='cuda'),
            'reproj_valid': torch.zeros((1, 4), dtype=torch.bool, device='cuda'),
        }
        ground_truth = {
            'rgb': torch.zeros((1, 4, 3), device='cuda'),
            'normal': torch.tensor([[[0., 0., 1.]] * 4], device='cuda'),
            'depth': torch.ones((1, 4, 1), device='cuda'),
            'mask': torch.ones((1, 4, 1), device='cuda'),
        }
        out = L(model_outputs, ground_truth, epoch=1)
        out['loss'].backward()
        check('MonoSDFLoss handles all-invalid reproj_valid without shape error',
              out['loss'].ndim == 0 and torch.isfinite(out['loss'])
              and out['reproj_loss'].ndim == 0 and out['reproj_loss'].item() == 0.0
              and out['tri_depth_loss'].ndim == 0
              and (uv_diff_norm.grad is None or torch.equal(uv_diff_norm.grad, torch.zeros_like(uv_diff_norm))))
    else:
        print('[SKIP] CUDA not available; skipping MonoSDFLoss zero-valid reproj check')


if __name__ == '__main__':
    test_alignment()
    test_weights()
    test_cross_view_verification()
    test_loss_torch()
    test_plane_fill()
    test_behind_camera_reproj_guard()
    print('\nALL PASSED' if not check.failed else '\nSOME TESTS FAILED')
    sys.exit(1 if check.failed else 0)
