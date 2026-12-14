"""Prepare a sparse Tanks and Temples scene for SceneDatasetDN."""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/TanksAndTemples/Church'
OUTPUT = ROOT / 'data/TanksAndTemples/scan1'
WEIGHTS = ROOT / '.tmp/model_weights'
H, W = 216, 384


def read_exact(f, fmt):
    return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))


def read_scene():
    with (SOURCE / 'sparse/cameras.bin').open('rb') as f:
        if read_exact(f, 'Q')[0] != 1:
            raise ValueError('Expected one camera')
        _, model, width, height = read_exact(f, 'iiQQ')
        if model != 1:
            raise ValueError('Expected COLMAP PINHOLE')
        fx, fy, cx, cy = read_exact(f, 'dddd')
        K = np.array([[fx * W / width, 0, cx * W / width],
                      [0, fy * H / height, cy * H / height], [0, 0, 1]], dtype=np.float64)
    images = []
    with (SOURCE / 'sparse/images.bin').open('rb') as f:
        count = read_exact(f, 'Q')[0]
        for _ in range(count):
            image_id = read_exact(f, 'i')[0]
            q = read_exact(f, 'dddd')
            t = np.array(read_exact(f, 'ddd'))
            camera_id = read_exact(f, 'i')[0]
            name = bytearray()
            while (c := f.read(1)) != b'\0':
                if not c: raise EOFError('incomplete COLMAP name')
                name.extend(c)
            n = read_exact(f, 'Q')[0]
            f.seek(24 * n, 1)
            w, x, y, z = q
            R = np.array([[1-2*y*y-2*z*z, 2*x*y-2*z*w, 2*x*z+2*y*w],
                          [2*x*y+2*z*w, 1-2*x*x-2*z*z, 2*y*z-2*x*w],
                          [2*x*z-2*y*w, 2*y*z+2*x*w, 1-2*x*x-2*y*y]])
            images.append(dict(name=name.decode('utf8'), image_id=image_id,
                               camera_id=camera_id, R=R, center=-R.T @ t))
    return K, sorted(images, key=lambda x: x['name'])


def view_lists(images):
    registered = [im['name'] for im in images if (SOURCE / 'images_2' / im['name']).is_file()]
    train_path, test_path = SOURCE / 'train_list.txt', SOURCE / 'test_list.txt'
    if train_path.is_file() and test_path.is_file():
        train = set(train_path.read_text().splitlines())
        test = set(test_path.read_text().splitlines())
        if train & test or not (train | test) <= set(registered):
            raise ValueError('Invalid training/test split or unregistered images')
    else:
        test = set(registered[::8])
        train = set(registered) - test
    return train, test


def projection(K, item):
    world = np.eye(4)
    R = item['R']
    world[:3, :3] = K @ R
    world[:3, 3] = -K @ R @ item['center']
    return world.astype(np.float32)


def prepare(n_views):
    if (OUTPUT / 'cameras.npz').exists():
        raise FileExistsError('Output scene already exists; use a separate output directory before regenerating')
    K, images = read_scene()
    train, _ = view_lists(images)
    if n_views < 2:
        raise ValueError('At least two training views are required')
    images = [im for im in images if im['name'] in train and (SOURCE / 'images_2' / im['name']).exists()]
    if len(images) < n_views: raise ValueError('Not enough registered training images')
    indices = np.linspace(0, len(images)-1, n_views).round().astype(int)
    images = [images[i] for i in indices]
    centers = np.stack([x['center'] for x in images])
    center = (centers.min(0) + centers.max(0)) / 2
    radius = np.max(np.linalg.norm(centers-center, axis=1)) / 1.1
    if radius <= 0: raise ValueError('Degenerate camera trajectory')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    camera = {}
    scale = np.eye(4, dtype=np.float32)
    scale[:3, :3] *= radius
    scale[:3, 3] = center
    for i, item in enumerate(images):
        im = Image.open(SOURCE / 'images_2' / item['name']).convert('RGB').resize((W,H), Image.Resampling.LANCZOS)
        im.save(OUTPUT / f'{i:06d}_rgb.png')
        # world_mat maps original COLMAP world to pixels; scale_mat maps normalized world to COLMAP world.
        camera[f'world_mat_{i}'] = projection(K, item)
        camera[f'scale_mat_{i}'] = scale
        item['R'] = item['R'].tolist(); item['center'] = item['center'].tolist()
    np.savez(OUTPUT / 'cameras.npz', **camera)
    (OUTPUT / 'metadata.json').write_text(json.dumps(dict(source=str(SOURCE), images=images, K=K.tolist(), center=center.tolist(), scale=radius, size=[H,W]), indent=2), encoding='utf8')
    print('Prepared', len(images), 'views, camera scale', radius, flush=True)


def export_test():
    K, registered = read_scene()
    _, test = view_lists(registered)
    test_images = [item for item in registered if item['name'] in test]
    metadata = json.loads((OUTPUT / 'metadata.json').read_text(encoding='utf8'))
    train = {item['name'] for item in metadata['images']}
    if not test_images or train & test:
        raise ValueError('Expected held-out test views disjoint from training')
    with np.load(OUTPUT / 'cameras.npz') as cams:
        scale = cams['scale_mat_0']
    test_dir = OUTPUT / 'test'
    test_dir.mkdir(parents=True, exist_ok=True)
    camera = {}
    names = {}
    for i, item in enumerate(test_images):
        name = f'{i:06d}_rgb.png'
        with Image.open(SOURCE / 'images_2' / item['name']) as image:
            image.convert('RGB').resize((W, H), Image.Resampling.LANCZOS).save(test_dir / name)
        camera[f'world_mat_{i}'] = projection(K, item)
        camera[f'scale_mat_{i}'] = scale
        names[name] = item['name']
    np.savez(test_dir / 'cameras.npz', **camera)
    (test_dir / 'frames.json').write_text(json.dumps(names, indent=2), encoding='utf8')
    print('Exported', len(names), 'held-out test views', flush=True)


def depth():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    model_id = 'depth-anything/Depth-Anything-V2-Small-hf'
    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=True).eval().cuda()
    for p in sorted(OUTPUT.glob('*_rgb.png')):
        dest = p.with_name(p.name.replace('_rgb.png', '_depth.npy'))
        if dest.exists(): continue
        inputs = processor(images=Image.open(p).convert('RGB'), return_tensors='pt').to('cuda')
        with torch.no_grad():
            d = model(**inputs).predicted_depth
            d = F.interpolate(d[:,None], (H,W), mode='bicubic', align_corners=False)[0,0].cpu().numpy()
        np.save(dest, d.astype(np.float32)); print('depth', p.name, flush=True)


def normals():
    sys.path.insert(0, str(ROOT / '.tmp/omnidata/omnidata_tools/torch'))
    from modules.midas.dpt_depth import DPTDepthModel
    # Prevent timm from fetching unrelated ImageNet weights; the full checkpoint is loaded below.
    import timm
    original = timm.create_model
    def local_model(*args, **kwargs):
        kwargs['pretrained'] = False
        return original(*args, **kwargs)
    timm.create_model = local_model
    model = DPTDepthModel(backbone='vitb_rn50_384', num_channels=3)
    checkpoint = torch.load(WEIGHTS / 'normal_hf.ckpt', map_location='cpu', weights_only=False)
    state = checkpoint.get('state_dict', checkpoint)
    model.load_state_dict({k.removeprefix('model.'): v for k,v in state.items()})
    model.eval().cuda()
    for p in sorted(OUTPUT.glob('*_rgb.png')):
        dest = p.with_name(p.name.replace('_rgb.png', '_normal.npy'))
        if dest.exists(): continue
        img = Image.open(p).convert('RGB').resize((384,384), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2,0,1).float()[None].cuda() / 255
        with torch.no_grad():
            n = model(x).clamp(0,1)
            n = F.interpolate(n, (H,W), mode='bilinear', align_corners=False)[0].cpu().numpy()
        np.save(dest, n.astype(np.float32)); print('normal', p.name, flush=True)


def matching(passes=1):
    sys.path.insert(0, str(ROOT / '.tmp/RoMa'))
    from romatch import roma_outdoor
    sys.path.insert(0, str(ROOT / 'code'))
    from utils import rend_util
    torch.set_float32_matmul_precision('highest')
    model = roma_outdoor(device='cuda', weights=torch.load(WEIGHTS/'roma_outdoor.pth', map_location='cpu', weights_only=True),
                         dinov2_weights=torch.load(WEIGHTS/'dinov2_vitl14_pretrain.pth', map_location='cpu', weights_only=True),
                         coarse_res=448, upsample_res=560, symmetric=False, use_custom_corr=False).eval()
    paths = sorted(OUTPUT.glob('*_rgb.png'))
    cams = np.load(OUTPUT/'cameras.npz')
    K, poses = [], []
    for i in range(len(paths)):
        k, p = rend_util.load_K_Rt_from_P(None, (cams[f'world_mat_{i}'] @ cams[f'scale_mat_{i}'])[:3,:4])
        K.append(k[:3,:3].astype(np.float64)); poses.append(p.astype(np.float64))
    for _ in range(passes):
        if match_pass(model, paths, K, poses) == 0:
            break


def match_pass(model, paths, K, poses):
    (OUTPUT/'match_roma').mkdir(exist_ok=True)
    yy, xx = np.mgrid[:H,:W]; uv = np.stack([xx, yy], -1).reshape(-1,2)
    processed = 0
    for i,p in enumerate(paths):
        out = OUTPUT/'match_roma'/f'match_dict_{i}.npz'
        previous = None
        if out.exists():
            with np.load(out) as old:
                previous = {k: old[k].copy() for k in old.files}
            if int((previous['certainty'] > .5).sum()) >= 1000:
                continue
        if previous is not None:
            attempted = set(previous.get('attempted_idxs', np.array([previous['match_idx']])).reshape(-1).tolist())
            attempted.add(int(previous['match_idx']))
            candidates = sorted((j for j in range(len(paths)) if j != i and j not in attempted),
                                key=lambda j: np.linalg.norm(poses[i][:3,3]-poses[j][:3,3]) +
                                0.5 * (1 - np.dot(poses[i][:3,2], poses[j][:3,2])))
            if not candidates:
                print('match', i, 'no untried candidates', flush=True)
                continue
            j = candidates[0]
            attempted.add(j)
        else:
            j = i+1 if i+1 < len(paths) else i-1
            attempted = {j}
        processed += 1
        with torch.no_grad(): warp, certainty = model.match(str(p),str(paths[j]),device='cuda')
        flow = F.interpolate(warp[0,:,:,2:].permute(2,0,1)[None], size=(H,W), mode='bilinear', align_corners=False)[0].permute(1,2,0).cpu().numpy().reshape(-1,2)
        cert = F.interpolate(certainty[:,None], size=(H,W), mode='bilinear', align_corners=False)[0,0].cpu().numpy().reshape(-1)
        uv_b = np.stack([(flow[:,0]+1)*W/2-0.5, (flow[:,1]+1)*H/2-0.5], -1)
        # The training loader uses integer pixel locations, so triangulate those same locations.
        inside = (uv_b[:,0]>=0)&(uv_b[:,0]<W-1)&(uv_b[:,1]>=0)&(uv_b[:,1]<H-1)
        uv_b = np.rint(uv_b).astype(np.int64); uv_b[:,0]=uv_b[:,0].clip(0,W-1); uv_b[:,1]=uv_b[:,1].clip(0,H-1)
        def rays(k,pose,coords):
            v = np.column_stack([coords, np.ones(len(coords))]) @ np.linalg.inv(k).T @ pose[:3,:3].T
            return v / np.maximum(np.linalg.norm(v,axis=1,keepdims=True), 1e-12)
        a,b = rays(K[i],poses[i],uv),rays(K[j],poses[j],uv_b)
        ca,cb = poses[i][:3,3],poses[j][:3,3]
        dot = (a*b).sum(1); d = ca-cb; ad = a@d; bd = b@d
        den = 1-dot*dot
        ta = (dot*bd-ad)/np.maximum(den,1e-10); tb = (bd-dot*ad)/np.maximum(den,1e-10)
        pa = ca+a*ta[:,None]; pb = cb+b*tb[:,None]
        gap = np.linalg.norm(pa-pb,axis=1)
        valid = inside & (den > math.sin(math.radians(1))**2) & (ta>0) & (tb>0) & (gap < 0.02*np.maximum(ta,tb)) & np.isfinite(ta) & (ta<10) & (tb<10)
        cert = np.where(valid, cert, 0).astype(np.float32)
        # Invalid points stay finite and nonzero to avoid NaN in masked training losses.
        pa[~valid] = ca + a[~valid]; pb[~valid] = cb + b[~valid]
        if previous is not None and (previous['certainty'] > .5).sum() >= (cert > .5).sum():
            previous['attempted_idxs'] = np.array(sorted(attempted), dtype=np.int64)
            np.savez_compressed(out, **previous)
            print('match', i, 'keeping previous pair', flush=True)
            continue
        np.savez_compressed(out, match_idx=np.int64(j), kpts_B=uv_b[None], certainty=cert,
                            points_A=pa.astype(np.float32)[None], points_B=pb.astype(np.float32)[None],
                            attempted_idxs=np.array(sorted(attempted), dtype=np.int64))
        print('match', i, '->', j, 'valid=', int(valid.sum()), 'high=', int((cert>.5).sum()), flush=True)
    return processed


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare','depth','normal','match','test'])
    p.add_argument('--views', type=int, default=40)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--match-passes', type=int, default=1)
    args = p.parse_args()
    SOURCE, OUTPUT = args.source.resolve(), args.output.resolve()
    if args.stage != 'prepare':
        H, W = json.loads((OUTPUT / 'metadata.json').read_text(encoding='utf8'))['size']
    {'prepare': lambda: prepare(args.views), 'depth': depth, 'normal': normals, 'test': export_test,
     'match': lambda: matching(args.match_passes)}[args.stage]()
