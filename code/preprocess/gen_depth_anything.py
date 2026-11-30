"""
改进一 · 步骤 1：用 Depth Anything 生成单目深度先验

用法（在 code/ 目录下；Mac 可用 --device mps 或 cpu）:
    pip install transformers pillow
    python preprocess/gen_depth_anything.py --scan_dir ../data/ScanNet/scan710
    python preprocess/gen_depth_anything.py --scan_dir ../data/Replica/scan1

输出：与 *_rgb.png 同名的 *_da.npy（分辨率与 RGB 一致，float32），以及 mono_meta_da.json。

!!! 关于输出表示（务必注意）!!!
- Depth Anything V1/V2 的相对深度模型（默认 Depth-Anything-V2-Small-hf）输出的是
  仿射不变的 **逆深度 (disparity)**：数值越大越近。
- Depth Anything V2 Metric 模型（*-Metric-Indoor-*-hf）输出的是 **米制深度**。
训练时 conf 中 mono_depth_type 可设为 auto，数据集会用三角测量深度自动判断并打印 corr(m,z) / corr(m,1/z)。
"""
import argparse
import json
import os
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan_dir', required=True)
    parser.add_argument('--model', default='depth-anything/Depth-Anything-V2-Small-hf')
    parser.add_argument('--suffix', default='da')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else
                        ('mps' if torch.backends.mps.is_available() else 'cpu'))
    args = parser.parse_args()

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForDepthEstimation.from_pretrained(args.model).to(args.device).eval()

    paths = sorted(glob(os.path.join(args.scan_dir, '*_rgb.png')))
    assert len(paths) > 0, 'no *_rgb.png in ' + args.scan_dir
    for path in paths:
        img = Image.open(path).convert('RGB')
        W, H = img.size
        inputs = processor(images=img, return_tensors='pt').to(args.device)
        with torch.no_grad():
            pred = model(**inputs).predicted_depth          # (1, h, w)
        pred = F.interpolate(pred[:, None].float(), size=(H, W), mode='bicubic', align_corners=False)[0, 0]
        pred = pred.cpu().numpy().astype(np.float32)
        out = path.replace('_rgb.png', '_{}.npy'.format(args.suffix))
        np.save(out, pred)
        print('{} -> {}  shape={} range=[{:.3f}, {:.3f}]'.format(os.path.basename(path), os.path.basename(out),
                                                              pred.shape, pred.min(), pred.max()))

    rep = 'depth' if 'metric' in args.model.lower() else 'disparity'
    meta = {'model': args.model, 'representation': rep, 'suffix': args.suffix}
    with open(os.path.join(args.scan_dir, 'mono_meta_{}.json'.format(args.suffix)), 'w') as f:
        json.dump(meta, f, indent=2)
    print('done. representation =', rep, '-> set mono_depth_pattern = "*_{}.npy", mono_depth_type = {} (or auto)'
          .format(args.suffix, rep))


if __name__ == '__main__':
    main()
