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


def test_loss_torch():
    try:
        import torch
        from model.loss import MonoSDFLoss
    except Exception as e:  # noqa
        print('[SKIP] torch loss test ({})'.format(e))
        return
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


if __name__ == '__main__':
    test_alignment()
    test_weights()
    test_loss_torch()
    print('\nALL PASSED' if not check.failed else '\nSOME TESTS FAILED')
    sys.exit(1 if check.failed else 0)
