import os
import hashlib
import json
from datetime import datetime
import math
from pathlib import Path
import random
from pyhocon import ConfigFactory, HOCONConverter
import sys
import numpy as np
import torch
from tqdm import tqdm

import utils.general as utils
import utils.plots as plt
from utils import rend_util
from torch.utils.tensorboard import SummaryWriter
from model.loss import MonoSDFLoss, compute_scale_and_shift
from utils.general import BackprojectDepth


class MonoSDFTrainRunner():
    def __init__(self,**kwargs):
        torch.set_default_dtype(torch.float32)
        torch.set_num_threads(1)

        self.conf = ConfigFactory.parse_file(kwargs['conf'])
        seed = kwargs.get('seed')
        if seed is not None:
            self.conf.put('train.seed', seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        mono_mode = kwargs.get('mono_mode')
        if mono_mode is not None:
            self.conf.put('dataset.use_mono_depth', mono_mode != 'off')
            if mono_mode == 'off':
                self.conf.put('loss.mono_depth_weight', 0.0)
            else:
                if self.conf.get_float('loss.mono_depth_weight', default=0.0) <= 0:
                    raise ValueError('uniform/gated ablation requires a positive mono_depth_weight')
                self.conf.put('loss.mono_weight_mode', 'none' if mono_mode == 'uniform' else 'gated')
            if mono_mode in ('verified', 'verified_random', 'verified_plane'):
                self.conf.put('dataset.mono_verify_views', True)
                self.conf.put('dataset.mono_verify_random_control', mono_mode == 'verified_random')
                self.conf.put('dataset.mono_verify_cert_thresh', self.conf.get_float('loss.cert_thresh', default=0.5))
                for setting, default in (('rel_tol', 0.05), ('min_parallax_deg', 2.0), ('round_trip_px', 2.0)):
                    key = f'dataset.mono_verify_{setting}'
                    self.conf.put(key, self.conf.get_float(key, default=default))
            else:
                self.conf.put('dataset.mono_verify_views', False)
                self.conf.put('dataset.mono_verify_random_control', False)
            if mono_mode == 'verified_plane':
                regions = kwargs.get('mono_plane_regions') or 'confs/scan710_plane_regions.json'
                self.conf.put('dataset.mono_plane_regions', regions)
        self.stop_after_epoch = kwargs.get('stop_after_epoch')
        self.batch_size = kwargs['batch_size']
        self.nepochs = kwargs['nepochs']
        self.exps_folder_name = kwargs['exps_folder_name']

        self.expname = self.conf.get_string('train.expname') + kwargs['expname']
        scan_id = kwargs['scan_id'] if kwargs['scan_id'] != -1 else self.conf.get_int('dataset.scan_id', default=-1)
        if scan_id != -1:
            self.expname = self.expname + '_{0}'.format(scan_id)

        if kwargs['is_continue'] and kwargs['timestamp'] == 'latest':
            if os.path.exists(os.path.join('../',kwargs['exps_folder_name'],self.expname)):
                timestamps = os.listdir(os.path.join('../',kwargs['exps_folder_name'],self.expname))
                if (len(timestamps)) == 0:
                    is_continue = False
                    timestamp = None
                else:
                    timestamp = sorted(timestamps)[-1]
                    is_continue = True
            else:
                is_continue = False
                timestamp = None
        else:
            timestamp = kwargs['timestamp']
            is_continue = kwargs['is_continue']

        utils.mkdir_ifnotexists(os.path.join('../',self.exps_folder_name))
        self.expdir = os.path.join('../', self.exps_folder_name, self.expname)
        utils.mkdir_ifnotexists(self.expdir)
        self.timestamp = '{:%Y_%m_%d_%H_%M_%S}'.format(datetime.now())
        utils.mkdir_ifnotexists(os.path.join(self.expdir, self.timestamp))

        self.plots_dir = os.path.join(self.expdir, self.timestamp, 'plots')
        utils.mkdir_ifnotexists(self.plots_dir)

        # create checkpoints dirs
        self.checkpoints_path = os.path.join(self.expdir, self.timestamp, 'checkpoints')
        utils.mkdir_ifnotexists(self.checkpoints_path)
        self.model_params_subdir = "ModelParameters"
        self.optimizer_params_subdir = "OptimizerParameters"
        self.scheduler_params_subdir = "SchedulerParameters"

        utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.model_params_subdir))
        utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.optimizer_params_subdir))
        utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.scheduler_params_subdir))

        print('shell command : {0}'.format(' '.join(sys.argv)))

        print('Loading data ...')

        dataset_conf = self.conf.get_config('dataset')
        if kwargs['scan_id'] != -1:
            dataset_conf['scan_id'] = kwargs['scan_id']
        runconf = Path(self.expdir, self.timestamp, 'runconf.conf')
        runconf.write_text(HOCONConverter.to_hocon(self.conf) + '\n', encoding='utf-8')

        self.train_dataset = utils.get_class(self.conf.get_string('train.dataset_class'))(**dataset_conf)

        self.max_total_iters = self.conf.get_int('train.max_total_iters', default=200000)
        self.ds_len = len(self.train_dataset)
        print('Finish loading data. Data-set size: {0}'.format(self.ds_len))
        # if scan_id < 24 and scan_id > 0: # BlendedMVS, running for 200k iterations
        self.nepochs = int(self.max_total_iters / self.ds_len)
        print('RUNNING FOR {0}'.format(self.nepochs))
        if self.stop_after_epoch is not None and not 0 < self.stop_after_epoch <= self.nepochs:
            raise ValueError('--stop_after_epoch must be within the configured training duration')

        # Adaptive ray sampling draws a variable number of random values.
        # Keep image permutations and pixel indices independent of those draws.
        self.seed = seed
        self.image_rng = torch.Generator() if seed is not None else None
        self.pixel_rng = torch.Generator() if seed is not None else None
        self.train_dataloader = torch.utils.data.DataLoader(self.train_dataset,
                                                            generator=self.image_rng,
                                                            batch_size=self.batch_size,
                                                            shuffle=True,
                                                            collate_fn=self.train_dataset.collate_fn,
                                                            num_workers=self.conf.get_int('train.num_workers', default=8))
        self.plot_dataloader = torch.utils.data.DataLoader(self.train_dataset,
                                                           batch_size=self.conf.get_int('plot.plot_nimgs'),
                                                           shuffle=True,
                                                           collate_fn=self.train_dataset.collate_fn
                                                           )

        conf_model = self.conf.get_config('model')
        self.model = utils.get_class(self.conf.get_string('train.model_class'))(conf=conf_model)

        self.Grid_MLP = self.model.Grid_MLP
        if torch.cuda.is_available():
            self.model.cuda()

        self.loss = utils.get_class(self.conf.get_string('train.loss_class'))(**self.conf.get_config('loss'))

        self.lr = self.conf.get_float('train.learning_rate')
        self.lr_factor_for_grid = self.conf.get_float('train.lr_factor_for_grid', default=1.0)

        if self.Grid_MLP:
            self.optimizer = torch.optim.Adam([
                {'name': 'encoding', 'params': list(self.model.implicit_network.grid_parameters()),
                    'lr': self.lr * self.lr_factor_for_grid},
                {'name': 'net', 'params': list(self.model.implicit_network.mlp_parameters()) +\
                    list(self.model.rendering_network.parameters()),
                    'lr': self.lr},
                {'name': 'density', 'params': list(self.model.density.parameters()),
                    'lr': self.lr},
            ], betas=(0.9, 0.99), eps=1e-15)
        else:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # Exponential learning rate scheduler
        decay_rate = self.conf.get_float('train.sched_decay_rate', default=0.1)
        decay_steps = self.nepochs * len(self.train_dataset)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, decay_rate ** (1./decay_steps))

        self.do_vis = kwargs['do_vis']

        self.start_epoch = 0
        if is_continue:
            old_checkpnts_dir = os.path.join(self.expdir, timestamp, 'checkpoints')

            saved_model_state = torch.load(
                os.path.join(old_checkpnts_dir, 'ModelParameters', str(kwargs['checkpoint']) + ".pth"))
            self.model.load_state_dict(saved_model_state["model_state_dict"])
            self.start_epoch = saved_model_state['epoch']

            data = torch.load(
                os.path.join(old_checkpnts_dir, 'OptimizerParameters', str(kwargs['checkpoint']) + ".pth"))
            self.optimizer.load_state_dict(data["optimizer_state_dict"])

            data = torch.load(
                os.path.join(old_checkpnts_dir, self.scheduler_params_subdir, str(kwargs['checkpoint']) + ".pth"))
            scheduler_state = data['scheduler_state_dict']
            if not math.isclose(self.scheduler.gamma, scheduler_state['gamma'], rel_tol=0.0, abs_tol=1e-12):
                message = (f'Checkpoint LR decay {scheduler_state["gamma"]:.12g} differs from '
                           f'configured decay {self.scheduler.gamma:.12g}')
                if self.conf.get_bool('train.strict_resume_schedule', default=False):
                    raise ValueError(message + '; use a checkpoint with the same schedule for this ablation')
                print('[WARN] ' + message + '; retaining checkpoint schedule')
            self.scheduler.load_state_dict(scheduler_state)
        if self.stop_after_epoch is not None and self.start_epoch >= self.stop_after_epoch:
            raise ValueError('--stop_after_epoch must be after the checkpoint epoch')
        print(f'LR decay per step: {self.scheduler.gamma:.12g}; starting epoch: {self.start_epoch}; '
              f'initial LR: {self.scheduler.get_last_lr()}; seed: {seed}')
        if isinstance(self.loss, MonoSDFLoss):
            self.loss.step = self.scheduler.last_epoch

        self.num_pixels = self.conf.get_int('train.num_pixels')
        self.total_pixels = self.train_dataset.total_pixels
        self.img_res = self.train_dataset.img_res
        self.n_batches = len(self.train_dataloader)
        self.plot_freq = self.conf.get_int('train.plot_freq')
        self.checkpoint_freq = self.conf.get_int('train.checkpoint_freq', default=100)
        self.split_n_pixels = self.conf.get_int('train.split_n_pixels', default=10000)
        self.plot_conf = self.conf.get_config('plot')
        self.backproject = BackprojectDepth(1, self.img_res[0], self.img_res[1]).cuda()

    def save_checkpoints(self, epoch):
        torch.save(
            {"epoch": epoch, "model_state_dict": self.model.state_dict()},
            os.path.join(self.checkpoints_path, self.model_params_subdir, str(epoch) + ".pth"))
        torch.save(
            {"epoch": epoch, "model_state_dict": self.model.state_dict()},
            os.path.join(self.checkpoints_path, self.model_params_subdir, "latest.pth"))

        torch.save(
            {"epoch": epoch, "optimizer_state_dict": self.optimizer.state_dict()},
            os.path.join(self.checkpoints_path, self.optimizer_params_subdir, str(epoch) + ".pth"))
        torch.save(
            {"epoch": epoch, "optimizer_state_dict": self.optimizer.state_dict()},
            os.path.join(self.checkpoints_path, self.optimizer_params_subdir, "latest.pth"))

        torch.save(
            {"epoch": epoch, "scheduler_state_dict": self.scheduler.state_dict()},
            os.path.join(self.checkpoints_path, self.scheduler_params_subdir, str(epoch) + ".pth"))
        torch.save(
            {"epoch": epoch, "scheduler_state_dict": self.scheduler.state_dict()},
            os.path.join(self.checkpoints_path, self.scheduler_params_subdir, "latest.pth"))

    def run(self):
        print("training...")
        self.writer = SummaryWriter(log_dir=os.path.join(self.plots_dir, 'logs'))

        self.iter_step = self.scheduler.last_epoch
        for epoch in range(self.start_epoch, self.nepochs + 1):

            if epoch == self.stop_after_epoch:
                break
            if epoch % self.checkpoint_freq == 0:
                self.save_checkpoints(epoch)

            if self.do_vis and epoch % self.plot_freq == 0 and epoch > 0:
                self.model.eval()

                self.train_dataset.change_sampling_idx(-1)

                indices, model_input, ground_truth = next(iter(self.plot_dataloader))
                model_input["intrinsics"] = model_input["intrinsics"].cuda()
                model_input["uv"] = model_input["uv"].cuda()
                model_input['pose'] = model_input['pose'].cuda()

                split = utils.split_input(model_input, self.total_pixels, n_pixels=self.split_n_pixels)
                res = []
                for s in tqdm(split):
                    out = self.model(s, indices)
                    d = {'rgb_values': out['rgb_values'].detach(),
                         'normal_map': out['normal_map'].detach(),
                         'depth_values': out['depth_values'].detach()}
                    if 'rgb_un_values' in out:
                        d['rgb_un_values'] = out['rgb_un_values'].detach()
                    res.append(d)

                batch_size = ground_truth['rgb'].shape[0]
                model_outputs = utils.merge_output(res, self.total_pixels, batch_size)
                plot_data = self.get_plot_data(model_input, model_outputs, model_input['pose'], ground_truth['rgb'], ground_truth['normal'], ground_truth['depth'])

                plt.plot(self.model.implicit_network,
                        indices,
                        plot_data,
                        self.plots_dir,
                        epoch,
                        self.img_res,
                        **self.plot_conf
                        )

                self.model.train()
            if self.seed is not None:
                self.image_rng.manual_seed(self.seed + 2 * epoch)
                self.pixel_rng.manual_seed(self.seed + 2 * epoch + 1)
            self.train_dataset.change_sampling_idx(self.num_pixels, generator=self.pixel_rng)

            for data_index, (indices, model_input, ground_truth) in enumerate(self.train_dataloader):
                if self.seed is not None:
                    # Audit the actual pixel order without consuming any random numbers.
                    uv = model_input['uv'].contiguous().numpy()
                    sample = dict(step=self.iter_step + 1, images=indices.tolist(),
                                  pixels=int(uv.shape[1]), uv_sha256=hashlib.sha256(uv.tobytes()).hexdigest())
                    with Path(self.expdir, self.timestamp, 'sampling.jsonl').open('a', encoding='utf8') as f:
                        f.write(json.dumps(sample) + '\n')
                model_input["intrinsics"] = model_input["intrinsics"].cuda()
                model_input["uv"] = model_input["uv"].cuda()
                model_input['pose'] = model_input['pose'].cuda()

                self.optimizer.zero_grad()

                model_outputs = self.model(model_input, indices)

                loss_output = self.loss(model_outputs, ground_truth, epoch)
                loss = loss_output['loss']
                loss.backward()
                self.optimizer.step()

                psnr = rend_util.get_psnr(model_outputs['rgb_values'],
                                          ground_truth['rgb'].cuda().reshape(-1,3))

                self.iter_step += 1

                print(
                    '{0}_{1} [{2}] ({3}/{4}): loss = {5}, rgb_loss = {6}, eikonal_loss = {7}, psnr = {8}, bete={9}, alpha={10}, reproj_loss={11}, depth_loss={12}, mono_depth_loss={13}'
                        .format(self.expname, self.timestamp, epoch, data_index, self.n_batches, loss.item(),
                                loss_output['rgb_loss'].item(),
                                loss_output['eikonal_loss'].item(),
                                psnr.item(),
                                self.model.density.get_beta().item(), #module.
                                1. / self.model.density.get_beta().item(),
                                loss_output['reproj_loss'].item(),
                                loss_output['tri_depth_loss'].item(),
                                loss_output['mono_depth_loss'].item(),
                                )) #module.

                self.writer.add_scalar('Loss/loss', loss.item(), self.iter_step)
                self.writer.add_scalar('Loss/color_loss', loss_output['rgb_loss'].item(), self.iter_step)
                self.writer.add_scalar('Loss/eikonal_loss', loss_output['eikonal_loss'].item(), self.iter_step)
                self.writer.add_scalar('Loss/smooth_loss', loss_output['smooth_loss'].item(), self.iter_step)
                self.writer.add_scalar('Loss/normal_l1_loss', loss_output['normal_l1'].item(), self.iter_step)
                self.writer.add_scalar('Loss/normal_cos_loss', loss_output['normal_cos'].item(), self.iter_step)
                self.writer.add_scalar('Loss/reproj_loss', loss_output['reproj_loss'].item(), self.iter_step)
                self.writer.add_scalar('Loss/tri_depth_loss', loss_output['tri_depth_loss'].item(), self.iter_step)
                self.writer.add_scalar('Loss/mono_depth_loss', loss_output['mono_depth_loss'].item(), self.iter_step)
                self.writer.add_scalar('Statistics/mono_weight_mean', loss_output['mono_weight_mean'].item(), self.iter_step)
                self.writer.add_scalar('Statistics/mono_active_fraction', loss_output['mono_active_fraction'].item(), self.iter_step)
                self.writer.add_scalar('Loss/mono_depth_weighted', loss_output['mono_depth_weighted'].item(), self.iter_step)

                self.writer.add_scalar('Statistics/beta', self.model.density.get_beta().item(), self.iter_step) # module.
                self.writer.add_scalar('Statistics/alpha', 1. / self.model.density.get_beta().item(), self.iter_step) # module.
                self.writer.add_scalar('Statistics/psnr', psnr.item(), self.iter_step)
                with torch.no_grad():
                    sdf = model_outputs['sdf']
                    hits = ((sdf[:, :-1] < 0) != (sdf[:, 1:] < 0)).any(dim=1)
                    self.writer.add_scalar('Statistics/surface_hit_fraction', hits.float().mean().item(), self.iter_step)

                if self.Grid_MLP:
                    self.writer.add_scalar('Statistics/lr0', self.optimizer.param_groups[0]['lr'], self.iter_step)
                    self.writer.add_scalar('Statistics/lr1', self.optimizer.param_groups[1]['lr'], self.iter_step)
                    self.writer.add_scalar('Statistics/lr2', self.optimizer.param_groups[2]['lr'], self.iter_step)

                self.train_dataset.change_sampling_idx(self.num_pixels, generator=self.pixel_rng)
                self.scheduler.step()

        self.save_checkpoints(epoch)
        self.writer.close()


    def get_plot_data(self, model_input, model_outputs, pose, rgb_gt, normal_gt, depth_gt):
        batch_size, num_samples, _ = rgb_gt.shape

        rgb_eval = model_outputs['rgb_values'].reshape(batch_size, num_samples, 3)
        normal_map = model_outputs['normal_map'].reshape(batch_size, num_samples, 3)
        normal_map = (normal_map + 1.) / 2.

        depth_map = model_outputs['depth_values'].reshape(batch_size, num_samples)
        depth_gt = depth_gt.to(depth_map.device)
        scale, shift = compute_scale_and_shift(depth_map[..., None], depth_gt, depth_gt > 0.)
        depth_map = depth_map * scale + shift

        # save point cloud
        depth = depth_map.reshape(1, 1, self.img_res[0], self.img_res[1])
        pred_points = self.get_point_cloud(depth, model_input, model_outputs)

        gt_depth = depth_gt.reshape(1, 1, self.img_res[0], self.img_res[1])
        gt_points = self.get_point_cloud(gt_depth, model_input, model_outputs)

        plot_data = {
            'rgb_gt': rgb_gt,
            'normal_gt': (normal_gt + 1.)/ 2.,
            'depth_gt': depth_gt,
            'pose': pose,
            'rgb_eval': rgb_eval,
            'normal_map': normal_map,
            'depth_map': depth_map,
            "pred_points": pred_points,
            "gt_points": gt_points,
        }

        return plot_data

    def get_point_cloud(self, depth, model_input, model_outputs):
        color = model_outputs["rgb_values"].reshape(-1, 3)

        K_inv = torch.inverse(model_input["intrinsics"][0])[None]
        points = self.backproject(depth, K_inv)[0, :3, :].permute(1, 0)
        points = torch.cat([points, color], dim=-1)
        return points.detach().cpu().numpy()
