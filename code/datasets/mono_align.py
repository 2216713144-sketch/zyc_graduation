"""
改进一：单目深度与多视角(三角测量)深度互补监督 —— 对齐工具（纯 numpy，无 CUDA 依赖）

约定：
- 所有"深度"均指相机坐标系下的 z 深度（与 network.py 中 depth_values = depth_scale * 射线距离 一致），
  处于 cameras.npz 中 scale_mat 归一化后的世界坐标系下。
- 单目先验可能是：
    'depth'     : 仿射不变深度   z ≈ s * m + t        （如 Omnidata / Depth Anything metric 模型）
    'disparity' : 仿射不变逆深度 1/z ≈ s * m + t      （如 Depth Anything V1/V2 相对深度模型、MiDaS）
  必须先统一表示再做尺度/偏移对齐：disparity 在逆深度空间拟合，再取倒数转回深度。
"""
import numpy as np

EPS = 1e-6


# ----------------------------------------------------------------------------- IO / 几何
def load_mono(path, H, W):
    """读取单目深度 .npy，返回长度 H*W 的一维 float32 数组（行优先，与 uv 网格一致）。"""
    mono = np.load(path).astype(np.float32)
    mono = np.squeeze(mono)
    if mono.size == H * W:
        return mono.reshape(-1)
    if mono.ndim == 2:
        import cv2
        mono = cv2.resize(mono, (W, H), interpolation=cv2.INTER_LINEAR)
        return mono.reshape(-1)
    raise ValueError('mono depth {} has shape {}, cannot match img_res {}'.format(path, mono.shape, (H, W)))


def load_poses(cam_file, n_images):
    """不依赖 torch 的位姿读取（与 rend_util.load_K_Rt_from_P 等价），返回 c2w 位姿列表。"""
    import cv2
    cam = np.load(cam_file)
    poses = []
    for idx in range(n_images):
        P = (cam['world_mat_%d' % idx] @ cam['scale_mat_%d' % idx])[:3, :4].astype(np.float32)
        K, R, t = cv2.decomposeProjectionMatrix(P)[:3]
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = R.transpose()
        pose[:3, 3] = (t[:3] / t[3])[:, 0]
        poses.append(pose)
    return poses


def tri_points_to_cam_z(points_world, pose_c2w):
    """三角测量得到的世界坐标点 (N,3) -> 主视角相机坐标系下 z 深度 (N,)。"""
    points_world = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    w2c = np.linalg.inv(np.asarray(pose_c2w, dtype=np.float64))
    p_cam = points_world @ w2c[:3, :3].T + w2c[:3, 3]
    return p_cam[:, 2].astype(np.float32)


def verify_in_other_views(depths, valid_masks, candidates, intrinsics, poses, img_res,
                          rel_tol=0.05, min_parallax_deg=2.0, round_trip_px=2.0):
    """只保留能被另一已对齐视角印证的候选像素。深度均为相机 z。"""
    if not 0 < rel_tol < 1 or not 0 < min_parallax_deg < 90 or round_trip_px <= 0:
        raise ValueError('Invalid cross-view depth verification thresholds')

    h, w = img_res
    depths = [np.asarray(d, dtype=np.float32).reshape(h, w) for d in depths]
    valid = [np.asarray(v, dtype=bool).reshape(h, w) & np.isfinite(d) & (d > EPS)
             for d, v in zip(depths, valid_masks)]
    intrinsics = np.asarray(intrinsics, dtype=np.float32)[:, :3, :3]
    inv_intrinsics = np.linalg.inv(intrinsics)
    poses = np.asarray(poses, dtype=np.float32)
    rotation, center = poses[:, :3, :3], poses[:, :3, 3]
    cos_limit = np.cos(np.deg2rad(min_parallax_deg))
    verified = []

    for i, candidate in enumerate(candidates):
        mask = np.zeros(h * w, dtype=bool)
        ids = np.flatnonzero(valid[i].reshape(-1) & np.asarray(candidate, dtype=bool).reshape(-1))
        y, x = np.divmod(ids, w)
        uv = np.column_stack((x, y, np.ones_like(x))).astype(np.float32)
        local_points = (uv @ inv_intrinsics[i].T) * depths[i].reshape(-1)[ids, None]
        from_source = local_points @ rotation[i].T
        world_points = from_source + center[i]
        neighbors = np.argsort(np.linalg.norm(center - center[i], axis=1))

        for j in neighbors:
            if j == i or not valid[j].any():
                continue
            remaining = np.flatnonzero(~mask[ids])
            if remaining.size == 0:
                break
            from_target = world_points[remaining] - center[j]
            in_target = from_target @ rotation[j]
            a = from_source[remaining]
            cos_angle = (a * from_target).sum(axis=1) / np.maximum(
                np.linalg.norm(a, axis=1) * np.linalg.norm(from_target, axis=1), EPS)
            keep = (in_target[:, 2] > EPS) & (cos_angle >= 0) & (cos_angle <= cos_limit)
            remaining, in_target = remaining[keep], in_target[keep]
            if not remaining.size:
                continue

            projected = in_target @ intrinsics[j].T
            px, py = (projected[:, :2] / projected[:, 2:3]).T
            inside = (px >= 0) & (py >= 0) & (px < w - 1) & (py < h - 1)
            remaining, in_target = remaining[inside], in_target[inside]
            px, py = px[inside], py[inside]
            x0, y0 = px.astype(np.intp), py.astype(np.intp)
            xs, ys = (x0, x0 + 1, x0, x0 + 1), (y0, y0, y0 + 1, y0 + 1)
            patch = np.stack([depths[j][yi, xi] for xi, yi in zip(xs, ys)])
            all_valid = np.logical_and.reduce([valid[j][yi, xi] for xi, yi in zip(xs, ys)])
            # 深度突变处不插值，避免把前景和背景平均成不存在的表面。
            z_proj = in_target[:, 2]
            neighbors_agree = np.ptp(patch, axis=0) <= rel_tol * z_proj
            dx, dy = px - x0, py - y0
            z_other = (patch[0] * (1 - dx) * (1 - dy) + patch[1] * dx * (1 - dy)
                       + patch[2] * (1 - dx) * dy + patch[3] * dx * dy)
            close = all_valid & neighbors_agree & (np.abs(z_other - z_proj) <= rel_tol * z_proj)
            if not close.any():
                continue

            # 从另一张图的深度回投，检查它是否落回原来的像素附近。
            other_uv = np.column_stack((px[close], py[close], np.ones(close.sum(), np.float32)))
            other_point = (other_uv @ inv_intrinsics[j].T) * z_other[close, None]
            back = (other_point @ rotation[j].T + center[j] - center[i]) @ rotation[i]
            back_projected = back @ intrinsics[i].T
            back_uv = back_projected[:, :2] / np.maximum(back_projected[:, 2:3], EPS)
            matched = remaining[close]
            consistent = (back[:, 2] > EPS) & (np.linalg.norm(back_uv - uv[matched, :2], axis=1) <= round_trip_px)
            mask[ids[matched[consistent]]] = True
        verified.append(mask)
    return verified


def sample_matched_coverage(candidates, verified, certainty, cert_thresh, seed=0, bins=20):
    """随机对照：在每张图、每个置信度区间内保留与验证组同样数量的点。"""
    rng = np.random.default_rng(seed)
    samples = []
    for candidate, reference, c in zip(candidates, verified, certainty):
        ids = np.flatnonzero(candidate)
        c = np.asarray(c).reshape(-1)
        groups = np.clip((c[ids] / cert_thresh * bins).astype(np.intp), 0, bins - 1)
        mask = np.zeros(reference.size, dtype=bool)
        for group in range(bins):
            pool = ids[groups == group]
            keep = int(reference[pool].sum())
            if keep:
                mask[rng.choice(pool, keep, replace=False)] = True
        samples.append(mask)
    return samples


# ----------------------------------------------------------------------------- 统计工具
def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum()) + EPS
    return float((a * b).sum() / den)


def valid_tri_mask(z_tri, mono, cert, cert_thresh):
    return np.isfinite(z_tri) & (z_tri > EPS) & np.isfinite(mono) & np.isfinite(cert) & (cert > cert_thresh)


def detect_mono_type(monos, z_tris, certs, cert_thresh=0.8, max_samples=200000, seed=0):
    """
    自动判断单目先验是深度还是逆深度：比较 corr(m, z) 与 corr(m, 1/z)（高置信度像素）。
    支持传入单张或多张图像（list），多张时汇总后统一判断，保证同一场景表示一致。
    返回 (type, corr_depth, corr_disp)
    """
    if not isinstance(monos, (list, tuple)):
        monos, z_tris, certs = [monos], [z_tris], [certs]
    ms, zs = [], []
    for m, z, c in zip(monos, z_tris, certs):
        v = valid_tri_mask(z, m, c, cert_thresh)
        ms.append(m[v])
        zs.append(z[v])
    m = np.concatenate(ms).astype(np.float64)
    z = np.concatenate(zs).astype(np.float64)
    if m.size < 10:
        raise RuntimeError('too few high-certainty triangulated points to detect mono depth type')
    if m.size > max_samples:
        sel = np.random.RandomState(seed).choice(m.size, max_samples, replace=False)
        m, z = m[sel], z[sel]
    c_depth = _pearson(m, z)
    c_disp = _pearson(m, 1.0 / z)
    return ('depth' if c_depth >= c_disp else 'disparity'), c_depth, c_disp


def fit_scale_shift(x, y, w=None):
    """加权最小二乘：min_{s,t} sum w (s*x + t - y)^2。"""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    w = np.ones_like(x) if w is None else w.astype(np.float64)
    a00 = (w * x * x).sum(); a01 = (w * x).sum(); a11 = w.sum()
    b0 = (w * x * y).sum(); b1 = (w * y).sum()
    det = a00 * a11 - a01 * a01
    if abs(det) < 1e-12:
        return None, None
    s = (a11 * b0 - a01 * b1) / det
    t = (-a01 * b0 + a00 * b1) / det
    return float(s), float(t)


def to_depth(pred, mono_type):
    """把对齐后的预测(深度或逆深度空间)转为深度，返回 (depth, valid)。"""
    if mono_type == 'depth':
        depth = pred
        valid = depth > EPS
    elif mono_type == 'disparity':
        valid = pred > EPS
        depth = np.where(valid, 1.0 / np.maximum(pred, EPS), 0.0)
    else:
        raise ValueError(mono_type)
    return depth.astype(np.float32), valid


def abs_rel(depth, gt):
    return float(np.mean(np.abs(depth - gt) / gt)) if gt.size > 0 else float('nan')


# ----------------------------------------------------------------------------- 核心：对齐
def align_mono_depth(mono, z_tri, cert, mono_type, cert_thresh=0.8, min_points=500,
                     n_iters=3, trim=2.5, holdout=0.0, seed=0, max_depth_factor=3.0,
                     min_depth_factor=0.0):
    """
    用高置信度三角测量深度对单目深度做尺度+偏移对齐（鲁棒迭代剔除离群点）。

    mono:  (N,) 单目先验（深度或逆深度）
    z_tri: (N,) 三角测量 z 深度
    cert:  (N,) RoMa 匹配置信度
    holdout: 留出比例（仅用于评估对齐精度，训练时设 0）

    返回 dict:
      ok, depth(N,), valid(N,), s, t, n_fit, n_inlier, absrel_fit, absrel_holdout,
      absrel_holdout_median_scale(仅尺度的中值缩放基线，用于对比)
    """
    N = mono.shape[0]
    out = dict(ok=False, depth=np.zeros(N, np.float32), valid=np.zeros(N, bool), s=np.nan, t=np.nan,
               n_fit=0, n_inlier=0, absrel_fit=np.nan, absrel_holdout=np.nan,
               absrel_holdout_median_scale=np.nan, holdout_valid_fraction=np.nan,
               mono_type=mono_type, cert_thresh=cert_thresh)

    v = valid_tri_mask(z_tri, mono, cert, cert_thresh)
    idx = np.nonzero(v)[0]
    hold_idx = np.array([], dtype=np.int64)
    if holdout > 0 and idx.size > 0:
        perm = np.random.RandomState(seed).permutation(idx)
        n_hold = int(round(idx.size * holdout))
        hold_idx, idx = perm[:n_hold], perm[n_hold:]
    out['n_fit'] = int(idx.size)
    if idx.size < min_points:
        return out

    x = mono[idx]
    z = z_tri[idx]
    y = z if mono_type == 'depth' else 1.0 / z
    w = cert[idx]
    inl = np.ones(idx.size, bool)
    s = t = None
    for _ in range(max(1, n_iters)):
        s, t = fit_scale_shift(x[inl], y[inl], w[inl])
        if s is None:
            return out
        d, dv = to_depth(s * x + t, mono_type)
        r = np.where(dv, np.abs(d - z) / z, np.inf)
        med = np.median(r[inl])
        new_inl = r <= max(trim * med, 0.01)
        if new_inl.sum() < min_points:
            break
        inl = new_inl
    # 用最终保留的点重拟合，使返回参数和内点统计使用同一组点。
    s, t = fit_scale_shift(x[inl], y[inl], w[inl])
    if s is None or not np.isfinite(s) or not np.isfinite(t) or s <= 0:
        return out

    depth, dvalid = to_depth(s * mono + t, mono_type)
    z_max = np.percentile(z[inl], 99) * max_depth_factor
    z_min = np.median(z[inl]) * min_depth_factor
    dvalid &= np.isfinite(depth) & (depth >= z_min) & (depth < z_max)
    depth = np.where(dvalid, depth, 0.0).astype(np.float32)

    out.update(ok=True, depth=depth, valid=dvalid, s=s, t=t, n_inlier=int(inl.sum()),
               absrel_fit=abs_rel(depth[idx][inl], z[inl]))

    if hold_idx.size > 0:
        hz = z_tri[hold_idx]
        hd = depth[hold_idx]
        hv = dvalid[hold_idx]
        out['holdout_valid_fraction'] = float(hv.mean())
        out['absrel_holdout'] = abs_rel(hd[hv], hz[hv])
        # 基线：只做中值尺度缩放（在深度空间，不处理逆深度/偏移），用来说明“统一表示+仿射对齐”的必要性
        m_fit = mono[idx]
        scale = np.median(z) / max(np.median(m_fit), EPS)
        out['absrel_holdout_median_scale'] = abs_rel(mono[hold_idx] * scale, hz)
    return out


def align_with_fallback(mono, z_tri, cert, mono_type, cert_thresh=0.8, min_points=500,
                        fallback_thresh=0.5, **kw):
    """先用高置信度阈值对齐，点数不足时降到 fallback_thresh 重试。"""
    res = align_mono_depth(mono, z_tri, cert, mono_type, cert_thresh, min_points, **kw)
    if not res['ok'] and fallback_thresh is not None and fallback_thresh < cert_thresh:
        res = align_mono_depth(mono, z_tri, cert, mono_type, fallback_thresh, min_points, **kw)
    return res


def complementary_weight(cert, mode='soft', min_weight=0.1, cert_thresh=0.5):
    """
    单目深度损失的逐像素权重（numpy 版，与 loss.py 中 torch 实现保持一致，用于分析/测试）。
      soft: w = min_w + (1 - min_w) * (1 - c)      置信度越低越依赖单目
      hard: w = 1 (c < thr) ; min_w (c >= thr)     与三角深度损失的 cert_mask 严格互补
      none: w = 1                                  朴素叠加（消融对照）
    """
    c = np.clip(cert, 0.0, 1.0)
    if mode == 'soft':
        return min_weight + (1.0 - min_weight) * (1.0 - c)
    if mode == 'hard':
        return np.where(c < cert_thresh, 1.0, min_weight)
    if mode == 'gated':
        return np.maximum(0.0, 1.0 - c / cert_thresh)
    if mode == 'none':
        return np.ones_like(c)
    raise ValueError(mode)
