import sys

sys.path.append('../code')
import argparse
import torch
from training.monosdf_train import MonoSDFTrainRunner

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=1, help='input batch size')
    parser.add_argument('--nepoch', type=int, default=2000, help='number of epochs to train for')
    parser.add_argument('--conf', type=str, default='./confs/scannet_mlp.conf')
    parser.add_argument('--expname', type=str, default='')
    parser.add_argument('--exps_folder', type=str, default='exp')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--is_continue', default=False, action="store_true",
                        help='If set, indicates continuing from a previous run.')
    parser.add_argument('--timestamp', default='latest', type=str,
                        help='The timestamp of the run to be used in case of continuing from a previous run.')
    parser.add_argument('--checkpoint', default='latest', type=str,
                        help='The checkpoint epoch of the run to be used in case of continuing from a previous run.')
    parser.add_argument('--scan_id', type=int, default=-1, help='If set, taken to be the scan id.')
    parser.add_argument('--cancel_vis', default=False, action="store_true",
                        help='If set, cancel visualization in intermediate epochs.')

    parser.add_argument('--seed', type=int, help='Seed model initialization and sampling.')
    parser.add_argument('--mono_mode', choices=('off', 'uniform', 'gated', 'verified', 'verified_random', 'verified_plane'),
                        help='Select the monocular depth ablation arm.')
    parser.add_argument('--mono_plane_regions', help='RGB region annotations for verified_plane.')
    parser.add_argument('--stop_after_epoch', type=int,
                        help='Save after this many completed epochs without changing the LR schedule.')

    opt = parser.parse_args()

    torch.cuda.set_device(opt.gpu)

    trainrunner = MonoSDFTrainRunner(conf=opt.conf,
                                    batch_size=opt.batch_size,
                                    nepochs=opt.nepoch,
                                    expname=opt.expname,
                                    exps_folder_name=opt.exps_folder,
                                    is_continue=opt.is_continue,
                                    timestamp=opt.timestamp,
                                    checkpoint=opt.checkpoint,
                                    scan_id=opt.scan_id,
                                    seed=opt.seed,
                                    mono_mode=opt.mono_mode,
                                    mono_plane_regions=opt.mono_plane_regions,
                                    stop_after_epoch=opt.stop_after_epoch,
                                    do_vis=not opt.cancel_vis
                                    )

    trainrunner.run()
