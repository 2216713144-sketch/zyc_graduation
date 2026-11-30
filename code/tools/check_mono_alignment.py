"""
改进一 · 离线验收工具：检查单目深度表示、尺度/偏移对齐精度与监督覆盖率（只需 numpy/cv2，Mac 可运行）

用法（在 code/ 目录下）:
    python tools/check_mono_alignment.py --scan_dir ../data/ScanNet/scan710 --img_res 468 624
    python tools/check_mono_alignment.py --scan_dir ../data/Replica/scan1 --img_res 340 600 --pattern "*_da.npy" --vis

输出：每张图的对齐统计 + 场景汇总，写入 <scan_dir>/mono_align_report_<pattern>.json；--vis 时保存可视化 PNG。
"""
import argparse
import json
import os
import sys
from glob import glob

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from datasets import mono_align  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scan_dir', required=True)
    ap.add_argument('--img_res', type=int, nargs=2, required=True, help='H W')
    ap.add_argument('--pattern', default='*_depth.npy')
    ap.add_argument('--mono_type', default='auto', choices=['auto', 'depth', 'disparity'])
    ap.add_argument('--align_cert_thresh', type=float, default=0.8)
    ap.add_argument('--tri_cert_thresh', type=float, default=0.5, help='loss.cert_thresh：三角深度损失使用的阈值')
    ap.add_argument('--min_points', type=int, default=500)
    ap.add_argument('--holdout', type=float, default=0.2)
    ap.add_argument('--vis', action='store_true')
    args = ap.parse_args()
    H, W = args.img_res

    rgb_paths = sorted(glob(os.path.join(args.scan_dir, '*_rgb.png')))
    mono_paths = sorted(glob(os.path.join(args.scan_dir, args.pattern)))
    n = len(rgb_paths)
    assert n > 0 and len(mono_paths) == n, 'rgb={} mono={}'.format(n, len(mono_paths))
    poses = mono_align.load_poses(os.path.join(args.scan_dir, 'cameras.npz'), n)

    monos, z_tris, certs = [], [], []
    for i in range(n):
        md = np.load(os.path.join(args.scan_dir, 'match_roma', 'match_dict_{}.npz'.format(i)), allow_pickle=True)
        monos.append(mono_align.load_mono(mono_paths[i], H, W))
        z_tris.append(mono_align.tri_points_to_cam_z(np.squeeze(md['points_A'], 0) if md['points_A'].ndim == 3
                                                     else md['points_A'], poses[i]))
        certs.append(md['certainty'].reshape(-1).astype(np.float32))

    t_det, c_depth, c_disp = mono_align.detect_mono_type(monos, z_tris, certs, args.align_cert_thresh)
    mono_type = t_det if args.mono_type == 'auto' else args.mono_type
    print('representation: detected={} corr(m,z)={:.3f} corr(m,1/z)={:.3f} -> using {}'.format(
        t_det, c_depth, c_disp, mono_type))

    report = {'pattern': args.pattern, 'detected_type': t_det, 'corr_depth': c_depth, 'corr_disp': c_disp,
              'used_type': mono_type, 'images': []}
    for i in range(n):
        res = mono_align.align_with_fallback(monos[i], z_tris[i], certs[i], mono_type,
                                             cert_thresh=args.align_cert_thresh, min_points=args.min_points,
                                             holdout=args.holdout)
        # 监督覆盖率：只有三角深度(高置信度) vs 加入单目后
        tri_cov = float(mono_align.valid_tri_mask(z_tris[i], monos[i], certs[i], args.tri_cert_thresh).mean())
        tot_cov = float((res['valid'] | mono_align.valid_tri_mask(z_tris[i], monos[i], certs[i],
                                                                  args.tri_cert_thresh)).mean())
        # 低置信度(弱纹理)区域：单目对齐深度与三角深度的偏差(只在三角深度存在且>0处,仅供参考)
        low = (certs[i] < args.tri_cert_thresh) & res['valid'] & np.isfinite(z_tris[i]) & (z_tris[i] > 1e-6)
        item = {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                for k, v in res.items() if k not in ('depth', 'valid')}
        item.update(image=i, tri_coverage=tri_cov, total_coverage=tot_cov,
                    low_cert_ratio=float((certs[i] < args.tri_cert_thresh).mean()),
                    low_cert_pixels_with_mono=int(low.sum()))
        report['images'].append(item)
        print('img {:2d}: ok={} s={:.4f} t={:.4f} n_fit={} inlier={:.1%} AbsRel fit={:.4f} holdout={:.4f} '
              '(median-scale baseline {:.4f}) | coverage tri={:.1%} -> tri+mono={:.1%}'.format(
                  i, res['ok'], res['s'], res['t'], res['n_fit'], res['n_inlier'] / max(res['n_fit'], 1),
                  res['absrel_fit'], res['absrel_holdout'], res['absrel_holdout_median_scale'], tri_cov, tot_cov))

        if args.vis and res['ok']:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            v_tri = mono_align.valid_tri_mask(z_tris[i], monos[i], certs[i], args.tri_cert_thresh)
            z_show = np.where(v_tri, z_tris[i], np.nan).reshape(H, W)
            err = np.where(v_tri & res['valid'], np.abs(res['depth'] - z_tris[i]) / np.maximum(z_tris[i], 1e-6),
                           np.nan).reshape(H, W)
            vmin, vmax = np.nanpercentile(z_show, 2), np.nanpercentile(z_show, 98)
            fig, ax = plt.subplots(1, 5, figsize=(25, 4))
            for a, im, title, kw in [
                (ax[0], monos[i].reshape(H, W), 'raw mono ({})'.format(mono_type), {}),
                (ax[1], np.where(res['valid'], res['depth'], np.nan).reshape(H, W), 'aligned mono depth',
                 dict(vmin=vmin, vmax=vmax)),
                (ax[2], z_show, 'triangulated depth (c>{})'.format(args.tri_cert_thresh), dict(vmin=vmin, vmax=vmax)),
                (ax[3], certs[i].reshape(H, W), 'RoMa certainty', dict(vmin=0, vmax=1)),
                (ax[4], err, 'AbsRel(aligned mono, tri)', dict(vmin=0, vmax=0.2))]:
                h = a.imshow(im, cmap='turbo', **kw)
                a.set_title(title)
                a.axis('off')
                fig.colorbar(h, ax=a, fraction=0.046)
            out = os.path.join(args.scan_dir, 'mono_align_vis_{:02d}.png'.format(i))
            fig.savefig(out, bbox_inches='tight', dpi=80)
            plt.close(fig)

    ok = [it for it in report['images'] if it['ok']]
    report['summary'] = {
        'n_images': n, 'n_aligned': len(ok),
        'mean_absrel_holdout': float(np.mean([it['absrel_holdout'] for it in ok])) if ok else None,
        'mean_absrel_holdout_median_scale': float(np.mean([it['absrel_holdout_median_scale'] for it in ok])) if ok else None,
        'mean_tri_coverage': float(np.mean([it['tri_coverage'] for it in report['images']])),
        'mean_total_coverage': float(np.mean([it['total_coverage'] for it in report['images']])),
    }
    print('SUMMARY:', json.dumps(report['summary'], indent=2))
    out = os.path.join(args.scan_dir, 'mono_align_report_{}.json'.format(args.pattern.replace('*', '').replace('.npy', '')))
    with open(out, 'w') as f:
        json.dump(report, f, indent=2)
    print('report saved to', out)


if __name__ == '__main__':
    main()
