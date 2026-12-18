import os
import torch
import torch.nn.functional as F
import numpy as np

import utils.general as utils
from utils import rend_util
from glob import glob
import cv2
import random
from datasets import mono_align

class SceneDataset(torch.utils.data.Dataset):

    def __init__(self,
                 data_dir,
                 img_res,
                 scan_id=0,
                 num_views=-1,
                 ):

        self.instance_dir = os.path.join('../data', data_dir, 'scan{0}'.format(scan_id))

        self.total_pixels = img_res[0] * img_res[1]
        self.img_res = img_res

        assert os.path.exists(self.instance_dir), "Data directory is empty"

        self.num_views = num_views
        assert num_views in [-1, 3, 6, 9]

        self.sampling_idx = None

        image_dir = '{0}/image'.format(self.instance_dir)
        image_paths = sorted(utils.glob_imgs(image_dir))
        self.n_images = len(image_paths)

        self.cam_file = '{0}/cameras.npz'.format(self.instance_dir)
        camera_dict = np.load(self.cam_file)
        scale_mats = [camera_dict['scale_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]
        world_mats = [camera_dict['world_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]

        self.intrinsics_all = []
        self.pose_all = []
        for scale_mat, world_mat in zip(scale_mats, world_mats):
            P = world_mat @ scale_mat
            P = P[:3, :4]
            intrinsics, pose = rend_util.load_K_Rt_from_P(None, P)
            self.intrinsics_all.append(torch.from_numpy(intrinsics).float())
            self.pose_all.append(torch.from_numpy(pose).float())

        self.rgb_images = []
        for path in image_paths:
            rgb = rend_util.load_rgb(path)
            rgb = rgb.reshape(3, -1).transpose(1, 0)
            self.rgb_images.append(torch.from_numpy(rgb).float())

        # used a fake depth image and normal image
        self.depth_images = []
        self.normal_images = []

        for path in image_paths:
            depth = np.ones_like(rgb[:, :1])
            self.depth_images.append(torch.from_numpy(depth).float())
            normal = np.ones_like(rgb)
            self.normal_images.append(torch.from_numpy(normal).float())

    def __len__(self):
        return self.n_images

    def __getitem__(self, idx):
        if self.num_views >= 0:
            image_ids = [25, 22, 28, 40, 44, 48, 0, 8, 13][:self.num_views]
            idx = image_ids[random.randint(0, self.num_views - 1)]

        uv = np.mgrid[0:self.img_res[0], 0:self.img_res[1]].astype(np.int32)
        uv = torch.from_numpy(np.flip(uv, axis=0).copy()).float()
        uv = uv.reshape(2, -1).transpose(1, 0)

        sample = {
            "uv": uv,
            "intrinsics": self.intrinsics_all[idx],
            "pose": self.pose_all[idx]
        }

        ground_truth = {
            "rgb": self.rgb_images[idx],
            "depth": self.depth_images[idx],
            "normal": self.normal_images[idx],
        }

        if self.sampling_idx is not None:
            ground_truth["rgb"] = self.rgb_images[idx][self.sampling_idx, :]
            ground_truth["depth"] = self.depth_images[idx][self.sampling_idx, :]
            ground_truth["mask"] = torch.ones_like(self.depth_images[idx][self.sampling_idx, :])
            ground_truth["normal"] = self.normal_images[idx][self.sampling_idx, :]

            sample["uv"] = uv[self.sampling_idx, :]

        return idx, sample, ground_truth

    def collate_fn(self, batch_list):
        # get list of dictionaries and returns input, ground_true as dictionary for all batch instances
        batch_list = zip(*batch_list)

        all_parsed = []
        for entry in batch_list:
            if type(entry[0]) is dict:
                # make them all into a new dict
                ret = {}
                for k in entry[0].keys():
                    ret[k] = torch.stack([obj[k] for obj in entry])
                all_parsed.append(ret)
            else:
                all_parsed.append(torch.LongTensor(entry))

        return tuple(all_parsed)

    def change_sampling_idx(self, sampling_size, generator=None):
        if sampling_size == -1:
            self.sampling_idx = None
        else:
            self.sampling_idx = torch.randperm(self.total_pixels, generator=generator)[:sampling_size]

    def get_scale_mat(self):
        return np.load(self.cam_file)['scale_mat_0']


# Dataset with monocular depth and normal
class SceneDatasetDN(torch.utils.data.Dataset):

    def __init__(self,
                 data_dir,
                 img_res,
                 scan_id=0,
                 center_crop_type='xxxx',
                 use_mask=False,
                 num_views=-1,

                 use_matching=False,

                 # 改进一：单目深度与多视角深度互补监督
                 use_mono_depth=False,
                 mono_depth_pattern='*_depth.npy',   # 默认复用数据集自带单目深度；Depth Anything 输出可设为 '*_da.npy'
                 mono_depth_type='auto',             # 'depth' | 'disparity' | 'auto'
                 align_cert_thresh=0.8,              # 用于尺度/偏移对齐的高置信度阈值
                 align_min_points=500,
                 align_max_holdout_error=None,
                 align_min_depth_factor=0.0,
                 mono_verify_views=False,
                 mono_verify_rel_tol=0.05,
                 mono_verify_min_parallax_deg=2.0,
                 mono_verify_round_trip_px=2.0,
                 mono_verify_cert_thresh=0.5,
                 mono_verify_random_control=False,
                 mono_plane_regions=None,
                 ):

        self.instance_dir = os.path.join('../data', data_dir, 'scan{0}'.format(scan_id))

        self.total_pixels = img_res[0] * img_res[1]
        self.img_res = img_res
        self.num_views = num_views
        assert num_views in [-1, 3, 6, 9]

        assert os.path.exists(self.instance_dir), "Data directory is empty"

        self.sampling_idx = None

        def glob_data(data_dir):
            data_paths = []
            data_paths.extend(glob(data_dir))
            data_paths = sorted(data_paths)
            return data_paths

        image_paths = glob_data(os.path.join('{0}'.format(self.instance_dir), "*_rgb.png"))
        depth_paths = glob_data(os.path.join('{0}'.format(self.instance_dir), "*_depth.npy"))
        normal_paths = glob_data(os.path.join('{0}'.format(self.instance_dir), "*_normal.npy"))

        # mask is only used in the replica dataset as some monocular depth predictions have very large error and we ignore it
        if use_mask:
            mask_paths = glob_data(os.path.join('{0}'.format(self.instance_dir), "*_mask.npy"))
        else:
            mask_paths = None

        self.n_images = len(image_paths)

        self.cam_file = '{0}/cameras.npz'.format(self.instance_dir)
        camera_dict = np.load(self.cam_file)
        scale_mats = [camera_dict['scale_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]
        world_mats = [camera_dict['world_mat_%d' % idx].astype(np.float32) for idx in range(self.n_images)]

        self.intrinsics_all = []
        self.pose_all = []
        for scale_mat, world_mat in zip(scale_mats, world_mats):
            P = world_mat @ scale_mat
            P = P[:3, :4]
            intrinsics, pose = rend_util.load_K_Rt_from_P(None, P)

            # because we do resize and center crop 384x384 when using omnidata model, we need to adjust the camera intrinsic accordingly
            if center_crop_type == 'center_crop_for_replica':
                scale = 384 / 680
                offset = (1200 - 680 ) * 0.5
                intrinsics[0, 2] -= offset
                intrinsics[:2, :] *= scale
            elif center_crop_type == 'center_crop_for_tnt':
                scale = 384 / 540
                offset = (960 - 540) * 0.5
                intrinsics[0, 2] -= offset
                intrinsics[:2, :] *= scale
            elif center_crop_type == 'center_crop_for_dtu':
                scale = 384 / 1200
                offset = (1600 - 1200) * 0.5
                intrinsics[0, 2] -= offset
                intrinsics[:2, :] *= scale
            elif center_crop_type == 'padded_for_dtu':
                scale = 384 / 1200
                offset = 0
                intrinsics[0, 2] -= offset
                intrinsics[:2, :] *= scale
            elif center_crop_type == 'no_crop':  # for scannet dataset, we already adjust the camera intrinsic duing preprocessing so nothing to be done here
                pass
            else:
                raise NotImplementedError

            self.intrinsics_all.append(torch.from_numpy(intrinsics).float())
            self.pose_all.append(torch.from_numpy(pose).float())

        self.rgb_images = []
        for path in image_paths:
            rgb = rend_util.load_rgb(path)
            rgb = rgb.reshape(3, -1).transpose(1, 0)
            self.rgb_images.append(torch.from_numpy(rgb).float())

        self.depth_images = []
        self.normal_images = []

        for dpath, npath in zip(depth_paths, normal_paths):
            depth = np.load(dpath)
            self.depth_images.append(torch.from_numpy(depth.reshape(-1, 1)).float())

            normal = np.load(npath)
            normal = normal.reshape(3, -1).transpose(1, 0)
            # important as the output of omnidata is normalized
            normal = normal * 2. - 1.
            self.normal_images.append(torch.from_numpy(normal).float())

        # load mask
        self.mask_images = []
        # if mask_paths is None:
        for depth in self.depth_images:
            mask = torch.ones_like(depth)
            self.mask_images.append(mask)
        # else:
        #     for path in mask_paths:
        #         mask = np.load(path)
        #         self.mask_images.append(torch.from_numpy(mask.reshape(-1, 1)).float())

        self.use_matching = use_matching

        ''' load matches '''
        self.match_dicts = []
        for idx in range(self.n_images):
            match_dict = np.load(os.path.join(self.instance_dir, 'match_roma', 'match_dict_{}.npz'.format(idx)))
            new_match_dict = {}
            new_match_dict['match_idx'] = match_dict['match_idx'].item()
            new_match_dict['kpts_B'] = torch.from_numpy(match_dict['kpts_B']).long().squeeze(0) # H*W, 2
            new_match_dict['certainty'] = torch.from_numpy(match_dict['certainty']).float().reshape(-1, 1) # H*W, 1

            new_match_dict['points_A'] = torch.from_numpy(match_dict['points_A']).float().squeeze(0) # H*W, 3
            new_match_dict['points_B'] = torch.from_numpy(match_dict['points_B']).float().squeeze(0) # H*W, 3

            self.match_dicts.append(new_match_dict)

        ''' 改进一：对齐单目深度 '''
        self.use_mono_depth = use_mono_depth
        self.mono_depth_images = []
        self.mono_valid_images = []
        self.mono_stats = []
        if use_mono_depth:
            self._prepare_mono_depth(mono_depth_pattern, mono_depth_type, align_cert_thresh, align_min_points,
                                     align_max_holdout_error, align_min_depth_factor)
            if mono_verify_views:
                self._verify_mono_depth(mono_verify_cert_thresh, mono_verify_rel_tol,
                                        mono_verify_min_parallax_deg, mono_verify_round_trip_px,
                                        mono_verify_random_control, mono_plane_regions, scan_id)

    def _verify_mono_depth(self, cert_thresh, rel_tol, min_parallax_deg, round_trip_px, random_control,
                           plane_regions, scan_id):
        valid = [v.numpy().reshape(-1) > 0.5 for v in self.mono_valid_images]
        certainty = [m['certainty'].numpy().reshape(-1) for m in self.match_dicts]
        candidates = [v & (c < cert_thresh) for v, c in zip(valid, certainty)]
        verified = mono_align.verify_in_other_views(
            [d.numpy() for d in self.mono_depth_images], valid, candidates,
            torch.stack(self.intrinsics_all).numpy(), torch.stack(self.pose_all).numpy(),
            self.img_res, rel_tol, min_parallax_deg, round_trip_px)
        selected = verified
        if random_control:
            selected = mono_align.sample_matched_coverage(candidates, verified, certainty, cert_thresh)
        label = 'matched random' if random_control else 'verified'
        for i, mask in enumerate(selected):
            old_count = int(candidates[i].sum())
            kept = int(mask.sum())
            self.mono_valid_images[i] = torch.from_numpy(mask.astype(np.float32)).reshape(-1, 1)
            self.mono_stats[i].update(verify_candidates=old_count, verify_kept=kept)
            print(f'[mono][cross-view] image {i}: {kept}/{old_count} candidates {label} '
                  f'({kept / max(old_count, 1):.1%})')
        kept = sum(int(mask.sum()) for mask in selected)
        n_candidates = sum(int(mask.sum()) for mask in candidates)
        print(f'[mono][cross-view] scan total: {kept}/{n_candidates} candidates {label} '
              f'({kept / max(n_candidates, 1):.1%})')
        if plane_regions:
            from datasets import mono_plane
            regions = mono_plane.load_regions(plane_regions, scan_id, self.img_res, self.n_images)
            targets, self.mono_plane_stats = mono_plane.fill_planes(
                [d.numpy().reshape(-1) for d in self.mono_depth_images], valid, verified, certainty,
                torch.stack(self.intrinsics_all).numpy(), torch.stack(self.pose_all).numpy(),
                self.img_res, regions, cert_thresh)
            for name, result in self.mono_plane_stats.items():
                print(f'[mono][plane] {name}: {result}')
            for i, target in enumerate(targets):
                target = torch.from_numpy(target).reshape(-1, 1)
                add = target > 0
                self.mono_depth_images[i] = torch.where(add, target, self.mono_depth_images[i])
                self.mono_valid_images[i][add] = 1

    def _prepare_mono_depth(self, pattern, mono_type, cert_thresh, min_points,
                            max_holdout_error, min_depth_factor):
        mono_paths = sorted(glob(os.path.join(self.instance_dir, pattern)))
        assert len(mono_paths) == self.n_images, \
            'found {} mono depth files with pattern {} but {} images'.format(len(mono_paths), pattern, self.n_images)
        H, W = self.img_res

        monos, z_tris, certs = [], [], []
        for idx, path in enumerate(mono_paths):
            md = self.match_dicts[idx]
            monos.append(mono_align.load_mono(path, H, W))
            z_tris.append(mono_align.tri_points_to_cam_z(md['points_A'].numpy(), self.pose_all[idx].numpy()))
            certs.append(md['certainty'].numpy().reshape(-1))

        if mono_type == 'auto':
            mono_type, c_depth, c_disp = mono_align.detect_mono_type(monos, z_tris, certs, cert_thresh)
            print('[mono] auto-detected mono prior type = {} (corr(m,z)={:.3f}, corr(m,1/z)={:.3f})'.format(
                mono_type, c_depth, c_disp))
        self.mono_type = mono_type

        for idx in range(self.n_images):
            fit_args = (monos[idx], z_tris[idx], certs[idx], mono_type)
            fit_options = dict(cert_thresh=cert_thresh, min_points=min_points,
                               min_depth_factor=min_depth_factor)
            res = mono_align.align_with_fallback(*fit_args, **fit_options)
            if not res['ok']:
                print('[mono][WARN] image {}: alignment failed (n_fit={}), mono depth disabled for it'.format(
                    idx, res['n_fit']))
            else:
                if max_holdout_error is not None:
                    holdout = mono_align.align_mono_depth(
                        *fit_args, **{**fit_options, 'cert_thresh': res['cert_thresh']}, holdout=0.2)
                    error = holdout['absrel_holdout']
                    coverage = holdout['holdout_valid_fraction']
                    res['absrel_holdout'] = error
                    res['holdout_valid_fraction'] = coverage
                    if not (holdout['ok'] and error <= max_holdout_error and coverage >= 0.9):
                        res['ok'] = False
                        res['valid'].fill(False)
                        print(f'[mono][WARN] image {idx}: holdout error={error:.4f}, '
                              f'coverage={coverage:.1%}, mono depth disabled for it')
                    else:
                        print(f'[mono] image {idx}: holdout error={error:.4f}, coverage={coverage:.1%}')
                print('[mono] image {}: s={:.4f} t={:.4f} n_fit={} n_inlier={} AbsRel_fit={:.4f} valid={:.1%} '
                      'cert_thresh={}'.format(idx, res['s'], res['t'], res['n_fit'], res['n_inlier'],
                                              res['absrel_fit'], res['valid'].mean(), res['cert_thresh']))
            self.mono_depth_images.append(torch.from_numpy(res['depth']).float().reshape(-1, 1))
            self.mono_valid_images.append(torch.from_numpy(res['valid'].astype(np.float32)).reshape(-1, 1))
            self.mono_stats.append({k: v for k, v in res.items() if k not in ('depth', 'valid')})

    def __len__(self):
        return self.n_images

    def __getitem__(self, idx):
        if self.num_views >= 0:
            image_ids = [25, 22, 28, 40, 44, 48, 0, 8, 13][:self.num_views]
            idx = image_ids[random.randint(0, self.num_views - 1)]

        uv = np.mgrid[0:self.img_res[0], 0:self.img_res[1]].astype(np.int32)
        uv = torch.from_numpy(np.flip(uv, axis=0).copy()).float()
        uv = uv.reshape(2, -1).transpose(1, 0)

        sample = {
            "uv": uv,
            "intrinsics": self.intrinsics_all[idx],
            "pose": self.pose_all[idx],
        }

        ground_truth = {
            "rgb": self.rgb_images[idx],
            "depth": self.depth_images[idx],
            "mask": self.mask_images[idx],
            "normal": self.normal_images[idx]
        }

        if self.sampling_idx is not None:
            ground_truth["rgb"] = self.rgb_images[idx][self.sampling_idx, :]
            ground_truth["full_rgb"] = self.rgb_images[idx]
            ground_truth["normal"] = self.normal_images[idx][self.sampling_idx, :]
            ground_truth["depth"] = self.depth_images[idx][self.sampling_idx, :]
            ground_truth["full_depth"] = self.depth_images[idx]
            ground_truth["mask"] = self.mask_images[idx][self.sampling_idx, :]
            ground_truth["full_mask"] = self.mask_images[idx]

            sample["uv"] = uv[self.sampling_idx, :]

            if self.use_mono_depth:
                ground_truth["mono_depth"] = self.mono_depth_images[idx][self.sampling_idx, :]
                ground_truth["mono_valid"] = self.mono_valid_images[idx][self.sampling_idx, :]
                ground_truth["mono_certainty"] = self.match_dicts[idx]['certainty'][self.sampling_idx, :]

            if self.use_matching:
                sample["match_uv"] = self.match_dicts[idx]['kpts_B'][self.sampling_idx, :]
                sample["match_intrinsics"] = self.intrinsics_all[self.match_dicts[idx]['match_idx']]
                sample["match_pose"] = self.pose_all[self.match_dicts[idx]['match_idx']]
                sample["certainty"] = self.match_dicts[idx]['certainty'][self.sampling_idx, :]

                sample['points_main'] = self.match_dicts[idx]['points_A'][self.sampling_idx, :]
                sample['points_match'] = self.match_dicts[idx]['points_B'][self.sampling_idx, :]

        return idx, sample, ground_truth

    def collate_fn(self, batch_list):
        # get list of dictionaries and returns input, ground_true as dictionary for all batch instances
        batch_list = zip(*batch_list)

        all_parsed = []
        for entry in batch_list:
            if type(entry[0]) is dict:
                # make them all into a new dict
                ret = {}
                for k in entry[0].keys():
                    ret[k] = torch.stack([obj[k] for obj in entry])
                all_parsed.append(ret)
            else:
                all_parsed.append(torch.LongTensor(entry))

        return tuple(all_parsed)

    def change_sampling_idx(self, sampling_size, generator=None):
        if sampling_size == -1:
            self.sampling_idx = None
        else:
            self.sampling_idx = torch.randperm(self.total_pixels, generator=generator)[:sampling_size]

    def get_scale_mat(self):
        return np.load(self.cam_file)['scale_mat_0']
