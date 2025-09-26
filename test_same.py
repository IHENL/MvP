# Copyright (c) 2018-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import numpy as np
import random

from common.arguments import parse_args
import torch

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
import sys
import errno
import math

from einops import rearrange, repeat
from copy import deepcopy

from common.camera import *
import collections

from common.diffusionpose_displacement import *
from common.diffusionpose_keyframe import *

from common.loss import *
from common.generators import ChunkedGenerator_Seq, UnchunkedGenerator_Seq
from time import time
from common.utils import *
from common.logging import Logger
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

#cudnn.benchmark = True       
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

args = parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu


if args.evaluate != '':
    description = "Evaluate!"
elif args.evaluate == '':
    
    description = "Train!"

# initial setting
TIMESTAMP = "{0:%Y%m%dT%H-%M-%S/}".format(datetime.now())
# tensorboard
if not args.nolog:
    writer = SummaryWriter(args.log+'_'+TIMESTAMP)
    writer.add_text('description', description)
    writer.add_text('command', 'python ' + ' '.join(sys.argv))
    # logging setting
    logfile = os.path.join(args.log+'_'+TIMESTAMP, 'logging.log')
    sys.stdout = Logger(logfile)
print(description)
print('python ' + ' '.join(sys.argv))
print("CUDA Device Count: ", torch.cuda.device_count())
print(args)

manualSeed = 1
random.seed(manualSeed)
torch.manual_seed(manualSeed)
np.random.seed(manualSeed)
torch.cuda.manual_seed_all(manualSeed)

if args.checkpoint_first == '':
    args.checkpoint_first = args.log + '_first' + TIMESTAMP 

if args.checkpoint_dis == '':
    args.checkpoint_dis = args.log + '_dis' + TIMESTAMP 


def create_directory_if_not_exists(dir_path):
    try:
        os.makedirs(dir_path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise RuntimeError('Unable to create checkpoint directory:', dir_path)

create_directory_if_not_exists(args.checkpoint_first)
create_directory_if_not_exists(args.checkpoint_dis)

# dataset loading
print('Loading dataset...')
dataset_path = 'data/data_3d_' + args.dataset + '.npz' # Uranus
if args.dataset == 'h36m':
    from common.h36m_dataset import Human36mDataset
    dataset = Human36mDataset(dataset_path)
elif args.dataset.startswith('humaneva'):
    from common.humaneva_dataset import HumanEvaDataset
    dataset = HumanEvaDataset(dataset_path)
elif args.dataset.startswith('custom'):
    from common.custom_dataset import CustomDataset
    dataset = CustomDataset('data/data_2d_' + args.dataset + '_' + args.keypoints + '.npz')
else:
    raise KeyError('Invalid dataset')

print('Preparing data...')
for subject in dataset.subjects():
    for action in dataset[subject].keys():
        anim = dataset[subject][action]

        if 'positions' in anim:
            positions_3d = []
            for cam in anim['cameras']:
                pos_3d = world_to_camera(anim['positions'], R=cam['orientation'], t=cam['translation'])
                pos_3d[:, 1:] -= pos_3d[:, :1] # Remove global offset, but keep trajectory in first position
                positions_3d.append(pos_3d)
            anim['positions_3d'] = positions_3d

print('Loading 2D detections...')
keypoints = np.load('data/data_2d_' + args.dataset + '_' + args.keypoints + '.npz', allow_pickle=True)
keypoints_metadata = keypoints['metadata'].item()
keypoints_symmetry = keypoints_metadata['keypoints_symmetry']
kps_left, kps_right = list(keypoints_symmetry[0]), list(keypoints_symmetry[1])
joints_left, joints_right = list(dataset.skeleton().joints_left()), list(dataset.skeleton().joints_right())
keypoints = keypoints['positions_2d'].item()

###################
for subject in dataset.subjects():
    assert subject in keypoints, 'Subject {} is missing from the 2D detections dataset'.format(subject)
    for action in dataset[subject].keys():
        assert action in keypoints[subject], 'Action {} of subject {} is missing from the 2D detections dataset'.format(action, subject)
        if 'positions_3d' not in dataset[subject][action]:
            continue

        for cam_idx in range(len(keypoints[subject][action])):

            # We check for >= instead of == because some videos in H3.6M contain extra frames
            mocap_length = dataset[subject][action]['positions_3d'][cam_idx].shape[0]
            assert keypoints[subject][action][cam_idx].shape[0] >= mocap_length

            if keypoints[subject][action][cam_idx].shape[0] > mocap_length:
                # Shorten sequence
                keypoints[subject][action][cam_idx] = keypoints[subject][action][cam_idx][:mocap_length]

        assert len(keypoints[subject][action]) == len(dataset[subject][action]['positions_3d'])

for subject in keypoints.keys():
    for action in keypoints[subject]:
        for cam_idx, kps in enumerate(keypoints[subject][action]):
            # Normalize camera frame
            cam = dataset.cameras()[subject][cam_idx]
            kps[..., :2] = normalize_screen_coordinates(kps[..., :2], w=cam['res_w'], h=cam['res_h'])
            keypoints[subject][action][cam_idx] = kps

subjects_train = args.subjects_train.split(',')
subjects_semi = [] if not args.subjects_unlabeled else args.subjects_unlabeled.split(',')
if not args.render:
    subjects_test = args.subjects_test.split(',')
else:
    subjects_test = [args.viz_subject]

def fetch(subjects, action_filter=None, subset=1, parse_3d_poses=True):
    out_poses_3d = []
    out_poses_2d = []
    out_camera_params = []
    for subject in subjects:
        for action in keypoints[subject].keys():
            if action_filter is not None:
                found = False
                for a in action_filter:
                    if action.startswith(a):
                        found = True
                        break
                if not found:
                    continue

            poses_2d = keypoints[subject][action]
            for i in range(len(poses_2d)): # Iterate across cameras
                out_poses_2d.append(poses_2d[i])

            if subject in dataset.cameras():
                cams = dataset.cameras()[subject]
                assert len(cams) == len(poses_2d), 'Camera count mismatch'
                for cam in cams:
                    if 'intrinsic' in cam:
                        out_camera_params.append(cam['intrinsic'])

            if parse_3d_poses and 'positions_3d' in dataset[subject][action]:
                poses_3d = dataset[subject][action]['positions_3d']
                assert len(poses_3d) == len(poses_2d), 'Camera count mismatch'
                for i in range(len(poses_3d)): # Iterate across cameras
                    out_poses_3d.append(poses_3d[i])

    if len(out_camera_params) == 0:
        out_camera_params = None
    if len(out_poses_3d) == 0:
        out_poses_3d = None

    stride = args.downsample
    if subset < 1:
        for i in range(len(out_poses_2d)):
            n_frames = int(round(len(out_poses_2d[i])//stride * subset)*stride)
            start = deterministic_random(0, len(out_poses_2d[i]) - n_frames + 1, str(len(out_poses_2d[i])))
            out_poses_2d[i] = out_poses_2d[i][start:start+n_frames:stride]
            if out_poses_3d is not None:
                out_poses_3d[i] = out_poses_3d[i][start:start+n_frames:stride]
    elif stride > 1:
        # Downsample as requested
        for i in range(len(out_poses_2d)):
            out_poses_2d[i] = out_poses_2d[i][::stride]
            if out_poses_3d is not None:
                out_poses_3d[i] = out_poses_3d[i][::stride]


    return out_camera_params, out_poses_3d, out_poses_2d

action_filter = None if args.actions == '*' else args.actions.split(',')
if action_filter is not None:
    print('Selected actions:', action_filter)

cameras_valid, poses_valid, poses_valid_2d = fetch(subjects_test, action_filter)

# set receptive_field as number assigned
receptive_field = args.number_of_frames
interval_keyframe = args.interval_keyframe
interval_displacement = args.interval_displacement
print('INFO: Receptive field: {} frames'.format(receptive_field))
if not args.nolog:
    writer.add_text(args.log+'_'+TIMESTAMP + '/Receptive field', str(receptive_field))
pad = (receptive_field -1) // 2 # Padding on each side
min_loss_first = args.min_loss_first
min_loss_dis = args.min_loss_dis
width = cam['res_w']
height = cam['res_h']
num_joints = keypoints_metadata['num_joints']

model_first = FIRST(args, joints_left, joints_right,  is_train=False, num_proposals=args.num_proposals_first, sampling_timesteps=args.sampling_timesteps_first)
model_dis = OURS_displacement(args, joints_left, joints_right,  is_train=False, num_proposals=args.num_proposals_dis, sampling_timesteps=args.sampling_timesteps_dis)

causal_shift = 0
model_params_first = 0
model_params_dis = 0

for parameter in model_first.parameters():
    model_params_first += parameter.numel()
for parameter in model_dis.parameters():
    model_params_dis += parameter.numel()

print('INFO: Trainable parameter count for FIRST module:', model_params_first/1000000, 'Million')
print('INFO: Trainable parameter count for DIS module:', model_params_dis/1000000, 'Million')
print('INFO: Trainable parameter count for ALL module:', (model_params_dis+model_params_first)/1000000, 'Million')
if not args.nolog:
  
    writer.add_text(args.log+'_'+TIMESTAMP + '/Trainable parameter count FIRST', str(model_params_first/1000000) + ' Million')
    writer.add_text(args.log+'_'+TIMESTAMP + '/Trainable parameter count DIS', str(model_params_dis/1000000) + ' Million')

# make model parallel
if torch.cuda.is_available():
    model_first = nn.DataParallel(model_first)
    model_first = model_first.cuda()
    model_dis = nn.DataParallel(model_dis)
    model_dis = model_dis.cuda()

if args.resume or args.evaluate:
    chk_filename_pos = os.path.join(args.checkpoint_first, args.resume if args.resume else args.evaluate)
    print('Loading checkpoint(pos)', chk_filename_pos)
    checkpoint_pos = torch.load(chk_filename_pos, map_location=lambda storage, loc: storage)
    print('This model was trained for {} epochs'.format(checkpoint_pos['epoch']))
    model_first.load_state_dict(checkpoint_pos['model_first'], strict=False)
    chk_filename_dis = os.path.join(args.checkpoint_dis, args.resume if args.resume else args.evaluate)
    print('Loading checkpoint', chk_filename_dis)
    checkpoint_dis = torch.load(chk_filename_dis, map_location=lambda storage, loc: storage)
    print('This model was trained for {} epochs'.format(checkpoint_dis['epoch']))    
    model_dis.load_state_dict(checkpoint_dis['model_dis'], strict=False)

test_generator = UnchunkedGenerator_Seq(cameras_valid, poses_valid, poses_valid_2d,
                                    pad=pad, causal_shift=causal_shift, augment=False,
                                    kps_left=kps_left, kps_right=kps_right, joints_left=joints_left, joints_right=joints_right)
print('INFO: Testing on {} frames'.format(test_generator.num_frames()))
if not args.nolog:
    writer.add_text(args.log+'_'+TIMESTAMP + '/Testing Frames', str(test_generator.num_frames()))

def eval_data_prepare(receptive_field, inputs_2d, inputs_3d):

    assert inputs_2d.shape[:-1] == inputs_3d.shape[:-1], "2d and 3d inputs shape must be same! "+str(inputs_2d.shape)+str(inputs_3d.shape)
    inputs_2d_p = torch.squeeze(inputs_2d)
    inputs_3d_p = torch.squeeze(inputs_3d)

    if inputs_2d_p.shape[0] / receptive_field > inputs_2d_p.shape[0] // receptive_field: 
        out_num = inputs_2d_p.shape[0] // receptive_field+1
    elif inputs_2d_p.shape[0] / receptive_field == inputs_2d_p.shape[0] // receptive_field:
        out_num = inputs_2d_p.shape[0] // receptive_field

    eval_input_2d = torch.empty(out_num, receptive_field, inputs_2d_p.shape[1], inputs_2d_p.shape[2])
    eval_input_3d = torch.empty(out_num, receptive_field, inputs_3d_p.shape[1], inputs_3d_p.shape[2])

    for i in range(out_num-1):
        eval_input_2d[i,:,:,:] = inputs_2d_p[i*receptive_field:i*receptive_field+receptive_field,:,:]
        eval_input_3d[i,:,:,:] = inputs_3d_p[i*receptive_field:i*receptive_field+receptive_field,:,:]
    if inputs_2d_p.shape[0] < receptive_field:
        from torch.nn import functional as F
        pad_right = receptive_field-inputs_2d_p.shape[0]
        inputs_2d_p = rearrange(inputs_2d_p, 'b f c -> f c b')
        inputs_2d_p = F.pad(inputs_2d_p, (0,pad_right), mode='replicate')
        inputs_2d_p = rearrange(inputs_2d_p, 'f c b -> b f c')
    if inputs_3d_p.shape[0] < receptive_field:
        pad_right = receptive_field-inputs_3d_p.shape[0]
        inputs_3d_p = rearrange(inputs_3d_p, 'b f c -> f c b')
        inputs_3d_p = F.pad(inputs_3d_p, (0,pad_right), mode='replicate')
        inputs_3d_p = rearrange(inputs_3d_p, 'f c b -> b f c')
    eval_input_2d[-1,:,:,:] = inputs_2d_p[-receptive_field:,:,:]
    eval_input_3d[-1,:,:,:] = inputs_3d_p[-receptive_field:,:,:]

    return eval_input_2d, eval_input_3d

#######
def Displacement_2d(batch_2d):
    displacement = torch.zeros_like(batch_2d)
    displacement[:, 1:, :, :] = batch_2d[:, 1:, :, :] - batch_2d[:, :-1, :, :]
    return displacement
#######
def Displacement_3d(batch_3d):
    displacement = torch.zeros_like(batch_3d)
    displacement[:, 1:, :, :] = batch_3d[:, 1:, :, :] - batch_3d[:, :-1, :, :]
    return displacement
#######
def scale_displacement(displacement, interval):
    scaled_displacements = torch.zeros_like(displacement)
    # discum = torch.cumsum(displacement, dim=3)
    for idx in range(1, displacement.size(3), interval):
        dis_group = displacement[:, :, :, idx:idx+interval, :, :]
        dis_cum = torch.sum(dis_group, dim=3).unsqueeze(3).expand((-1, -1, -1, dis_group.size(3), -1, -1))
        min_displacement = torch.min(torch.zeros_like(dis_cum), dis_cum)
        max_displacement = torch.max(torch.zeros_like(dis_cum), dis_cum)
        scaled_dis_in_interval = torch.minimum(
            torch.maximum(dis_group, min_displacement),
            max_displacement
        )
        scaled_displacements[:, :, :, idx:idx+interval, :, :] = scaled_dis_in_interval
    
    return scaled_displacements
#######
# Evaluate
def evaluate(test_generator, action=None, return_predictions=False, use_trajectory_model=False, newmodel=None):
    epoch_loss_3d_pos = torch.zeros(args.sampling_timesteps_dis).cuda()
    epoch_loss_3d_pos_h = torch.zeros(args.sampling_timesteps_dis).cuda()
    epoch_loss_3d_pos_mean = torch.zeros(args.sampling_timesteps_dis).cuda()
    epoch_loss_3d_pos_select = torch.zeros(args.sampling_timesteps_dis).cuda()
    epoch_loss_3d_pos_p2 = torch.zeros(args.sampling_timesteps_dis)
    epoch_loss_3d_pos_h_p2 = torch.zeros(args.sampling_timesteps_dis)
    epoch_loss_3d_pos_mean_p2 = torch.zeros(args.sampling_timesteps_dis)
    epoch_loss_3d_pos_select_p2 = torch.zeros(args.sampling_timesteps_dis)

    epoch_loss_3d_first = torch.zeros(args.sampling_timesteps_first).cuda()
    epoch_loss_3d_first_h = torch.zeros(args.sampling_timesteps_first).cuda()
    epoch_loss_3d_first_mean = torch.zeros(args.sampling_timesteps_first).cuda()
    epoch_loss_3d_first_select = torch.zeros(args.sampling_timesteps_first).cuda()


    epoch_loss_3d_dis = torch.zeros(args.sampling_timesteps_dis).cuda()
    epoch_loss_3d_dis_h = torch.zeros(args.sampling_timesteps_dis).cuda()
    epoch_loss_3d_dis_mean = torch.zeros(args.sampling_timesteps_dis).cuda()
    epoch_loss_3d_dis_select = torch.zeros(args.sampling_timesteps_dis).cuda()

    with torch.no_grad():
        if newmodel is not None:
            print('Loading comparison model')
            model_eval = newmodel
            chk_file_path = '/mnt/data3/home/zjl/workspace/3dpose/PoseFormer/checkpoint/train_pf_00/epoch_60.bin'
            print('Loading evaluate checkpoint of comparison model', chk_file_path)
            checkpoint = torch.load(chk_file_path, map_location=lambda storage, loc: storage)
            model_eval.load_state_dict(checkpoint['model_pos'], strict=False)
            model_eval.eval()
        else:
            model_eval_first = model_first
            model_eval_dis = model_dis
            if not use_trajectory_model:
                # load best checkpoint
                if args.evaluate == '':
                    chk_file_path_first = os.path.join(args.checkpoint_first, 'best_epoch.bin')
                    print('Loading best FIRST checkpoint', chk_file_path_first)
                    chk_file_path_dis = os.path.join(args.checkpoint_dis, 'best_epoch.bin')
                    print('Loading best DISPLACEMENT checkpoint', chk_file_path_dis)
                elif args.evaluate != '':
                    chk_file_path_first = os.path.join(args.checkpoint_first, args.evaluate)
                    print('Loading evaluate FIRST checkpoint', chk_file_path_first)
                    chk_file_path_dis = os.path.join(args.checkpoint_dis, args.evaluate)
                    print('Loading evaluate FIRST checkpoint', chk_file_path_dis)
                checkpoint_first = torch.load(chk_file_path_first, map_location=lambda storage, loc: storage)
                print('This FIRST model was trained for {} epochs'.format(checkpoint_first['epoch']))
                model_eval_first.load_state_dict(checkpoint_first['model_first'])
                model_eval_first.eval()

                checkpoint_dis = torch.load(chk_file_path_dis, map_location=lambda storage, loc: storage)
                print('This DISPLACEMENT model was trained for {} epochs'.format(checkpoint_dis['epoch']))
                model_eval_dis.load_state_dict(checkpoint_dis['model_dis'])
                model_eval_dis.eval()

        N = 0
        N_first = 0
        iteration = 0

        quickdebug=args.debug
        elapsed_sum = 0
        for cam, batch, batch_2d in test_generator.next_epoch():
            cam = torch.from_numpy(cam.astype('float32'))
            original_3d = torch.from_numpy(batch.astype('float32')) 
            original_2d = torch.from_numpy(batch_2d.astype('float32')) 

            ##### apply test-time-augmentation (following Videopose3d)
            original_2d_flip = original_2d.clone()
            original_2d_flip[:, :, :, 0] *= -1
            original_2d_flip[:, :, kps_left + kps_right, :] = original_2d_flip[:, :, kps_right + kps_left, :]

            ##### convert size
            original_3d_p = original_3d

            if newmodel is not None:
                def eval_data_prepare_pf(receptive_field, inputs_2d, inputs_3d):
                    inputs_2d_p = torch.squeeze(inputs_2d)
                    inputs_3d_p = inputs_3d.permute(1,0,2,3)
                    padding = int(receptive_field//2)
                    inputs_2d_p = rearrange(inputs_2d_p, 'b f c -> f c b')
                    inputs_2d_p = F.pad(inputs_2d_p, (padding,padding), mode='replicate')
                    inputs_2d_p = rearrange(inputs_2d_p, 'f c b -> b f c')
                    out_num = inputs_2d_p.shape[0] - receptive_field + 1
                    eval_input_2d = torch.empty(out_num, receptive_field, inputs_2d_p.shape[1], inputs_2d_p.shape[2])
                    for i in range(out_num):
                        eval_input_2d[i,:,:,:] = inputs_2d_p[i:i+receptive_field, :, :]
                    return eval_input_2d, inputs_3d_p
                
                original_2d, original_3d = eval_data_prepare_pf(81, original_2d, original_3d_p)
                original_2d_flip, _ = eval_data_prepare_pf(81, original_2d_flip, original_3d_p)
            else:
                original_2d, original_3d = eval_data_prepare(receptive_field, original_2d, original_3d_p)
                original_2d_flip, _ = eval_data_prepare(receptive_field, original_2d_flip, original_3d_p)

            if torch.cuda.is_available():
                original_2d = original_2d.cuda()
                original_2d_flip = original_2d_flip.cuda()
                original_3d = original_3d.cuda()
                cam = cam.cuda()

            original_traj = original_3d[:, :, :1].clone()
            original_3d[:, :, 0] = 0
            displacements_2d = Displacement_2d(original_2d)
            displacements_3d = Displacement_3d(original_3d)
            displacements_traj = displacements_3d[:, :, :1].clone()

            bs = args.batch_size
            total_batch = (displacements_3d.shape[0] + bs - 1) // bs

            for batch_cnt in range(total_batch):

                if (batch_cnt + 1) * bs > displacements_3d.shape[0]:
                    original_2d_single = original_2d[batch_cnt * bs:]
                    original_2d_flip_single = original_2d_flip[batch_cnt * bs:]
                    original_3d_single = original_3d[batch_cnt * bs:]
                    original_traj_single = original_traj[batch_cnt * bs:]
                    displacements_2d_single = displacements_2d[batch_cnt * bs:]
                    displacements_3d_single = displacements_3d[batch_cnt * bs:]
                    displacements_traj_single = displacements_traj[batch_cnt * bs:]
                else:
                    original_2d_single = original_2d[batch_cnt * bs:(batch_cnt+1) * bs]
                    original_2d_flip_single = original_2d_flip[batch_cnt * bs:(batch_cnt+1) * bs]
                    original_3d_single = original_3d[batch_cnt * bs:(batch_cnt+1) * bs]
                    original_traj_single = original_traj[batch_cnt * bs:(batch_cnt + 1) * bs]
                    displacements_2d_single = displacements_2d[batch_cnt * bs:(batch_cnt+1) * bs]
                    displacements_3d_single = displacements_3d[batch_cnt * bs:(batch_cnt+1) * bs]
                    displacements_traj_single = displacements_traj[batch_cnt * bs:(batch_cnt + 1) * bs]

                # time
                start_time = time()
                # Predict 3D first pose
                original_first_traj_single = original_traj_single[:, torch.arange(0, original_3d_single.size(1), interval_keyframe), :, :]
                original_2d_first_error = original_2d_single[:, torch.arange(0, original_2d_single.size(1), interval_keyframe), :, :]
                original_3d_first_single = original_3d_single[:, torch.arange(0, original_3d_single.size(1), interval_keyframe), :, :]
                
                b, f, n, c = original_2d_single.shape
                zero_frame = original_2d_single[:, 0:1]
                zero_frame = zero_frame.repeat(1, interval_keyframe//2, 1, 1)
                original_2d_zero = torch.cat((zero_frame, original_2d_single), dim=1)
                original_2d_zero = original_2d_zero[:, :-interval_keyframe//2 + 1, :, :]
                original_2d_groups = original_2d_zero.chunk(original_3d_first_single.size(1), dim=1)
                original_2d_first = torch.stack(original_2d_groups, dim=1)
                original_2d_first_single = rearrange(original_2d_first, 'b f g n c  -> b f n (g c)', )

                zero_frame_flip = original_2d_flip_single[:, 0:1]
                zero_frame_flip = zero_frame_flip.repeat(1, interval_keyframe//2, 1, 1)
                original_2d_flip_zero = torch.cat((zero_frame_flip, original_2d_flip_single), dim=1)
                original_2d_flip_zero = original_2d_flip_zero[:, :-interval_keyframe//2 + 1, :, :]
                original_2d_flip_groups = original_2d_flip_zero.chunk(original_3d_first_single.size(1), dim=1)
                original_2d_first_flip = torch.stack(original_2d_flip_groups, dim=1)
                original_2d_first_flip_single = rearrange(original_2d_first_flip, 'b f g n c  -> b f n (g c)', )

                predicted_3d_first_single = model_eval_first(original_2d_first_single, original_3d_first_single, input_2d_flip=original_2d_first_flip_single)
                predicted_3d_first_single[:, :, :, :, 0] = 0

                # Predict 3D displacement
                
                group_num = receptive_field // interval_displacement
                _, steps, _, _, _, _ = predicted_3d_first_single.shape
                keyframe_pred_0 = predicted_3d_first_single[:, steps-1:steps, :, :, :, :]
                predicted_3d_first_single_t = torch.squeeze(keyframe_pred_0, dim=1)
                keyframe_pred = predicted_3d_first_single_t.chunk(group_num,dim=2)
                keyframe_pred = torch.cat(keyframe_pred,dim=0)
                keyframe_pred = keyframe_pred[:,:,0:1]
                keyframe_pred_flip = keyframe_pred.clone()
                keyframe_pred_flip[:, :, :, :, 0] *= -1
                keyframe_pred_flip[:, :, :, kps_left + kps_right, :] = keyframe_pred_flip[:, :, :, kps_right + kps_left, :]

                displacements_3d_chunk = displacements_3d_single.chunk(group_num,dim=1)
                displacements_3d_group = torch.cat(displacements_3d_chunk,dim=0) # b*group_num, interval_displacement, 17, 3
                displacements_3d_group[:,0] = 0
                displacements_3d_reverse = displacements_3d_group.chunk(group_num, dim=0)
                displacements_3d_single = torch.cat(displacements_3d_reverse, dim=1)
                original_2d_pose = original_2d_single.chunk(group_num,dim=1)
                original_2d_pose = torch.cat(original_2d_pose,dim=0) # b*group_num, interval_displacement, 17, 2
                original_2d_pose_flip = original_2d_flip_single.chunk(group_num,dim=1)
                original_2d_pose_flip = torch.cat(original_2d_pose_flip,dim=0) # b*group_num, interval_displacement, 17, 2
                predicted_3d_dis_group = model_eval_dis(original_2d_pose, displacements_3d_group, keyframe_pred, 
                                                        input_2d_flip=original_2d_pose_flip, first_flip=keyframe_pred_flip)
                predicted_3d_dis_group[:, :, :, 0, :] = 0
                predicted_3d_dis_group[:, :, :, :, 0] = 0
                predicted_3d_dis = predicted_3d_dis_group.chunk(group_num,dim=0)
                predicted_3d_dis_single = torch.cat(predicted_3d_dis,dim=3) # b, f, 17, 3

                # Predict 3D pose
                gn = interval_displacement // interval_keyframe
                dis_group = predicted_3d_dis_group.chunk(gn,dim=3)
                dis_group = torch.cat(dis_group,dim=0)
                dis_group[:,:,:,0] = 0
                dis_group = torch.cumsum(dis_group,dim=3)
                g_num = receptive_field // interval_keyframe //gn
                keyframe_group = keyframe_pred_0.chunk(g_num,dim=3)
                keyframe_group = torch.cat(keyframe_group,dim=0)
                keyframe_group = keyframe_group.chunk(gn,dim=3)
                keyframe_group = torch.cat(keyframe_group,dim=0)
                predicted_3d_pose_group = keyframe_group + dis_group
                predicted_3d_pose = predicted_3d_pose_group.chunk(gn,dim=0)
                predicted_3d_pose = torch.cat(predicted_3d_pose,dim=3)
                predicted_3d_pose = predicted_3d_pose.chunk(group_num,dim=0)
                predicted_3d_pos_single = torch.cat(predicted_3d_pose,dim=3)
                predicted_3d_pos_single[:, :, :, :, 0] = 0

                elapsed = time() - start_time 
                elapsed_sum += elapsed

                if return_predictions:
                    return predicted_3d_pos_single.squeeze().cpu().numpy()

                # 2d reprojection
                b_sz, t_sz, h_sz, f_sz, j_sz, c_sz =predicted_3d_pos_single.shape
                original_traj_single_all = original_traj_single.unsqueeze(1).unsqueeze(1).repeat(1, t_sz, h_sz, 1, 1, 1)
                predicted_3d_pos_abs_single = predicted_3d_pos_single + original_traj_single_all
                predicted_3d_pos_abs_single = predicted_3d_pos_abs_single.reshape(b_sz*t_sz*h_sz*f_sz, j_sz, c_sz)
                cam_single_all = cam.repeat(b_sz*t_sz*h_sz*f_sz, 1)
                reproject_2d =project_to_2d(predicted_3d_pos_abs_single, cam_single_all)
                reproject_2d = reproject_2d.reshape(b_sz, t_sz, h_sz, f_sz, j_sz, 2)
                error = mpjpe_diffusion_all_min(predicted_3d_pos_single, original_3d_single) # J-Best
                error_h = mpjpe_diffusion(predicted_3d_pos_single, original_3d_single) # P-Best
                error_mean = mpjpe_diffusion_all_min(predicted_3d_pos_single, original_3d_single, mean_pos=True) # P-Agg
                error_reproj_select = mpjpe_diffusion_reproj(predicted_3d_pos_single, original_3d_single, reproject_2d, original_2d_single) # J-Agg
                
                

                epoch_loss_3d_pos += original_3d_single.shape[0] * original_3d_single.shape[1] * error.clone()
                epoch_loss_3d_pos_h += original_3d_single.shape[0] * original_3d_single.shape[1] * error_h.clone()
                epoch_loss_3d_pos_mean += original_3d_single.shape[0] * original_3d_single.shape[1] * error_mean.clone()
                epoch_loss_3d_pos_select += original_3d_single.shape[0] * original_3d_single.shape[1] * error_reproj_select.clone()

                b_sz_first, t_sz_first, h_sz_first, f_sz_first, j_sz_first, c_sz_first =predicted_3d_first_single.shape
                original_first_traj_single_all = original_first_traj_single.unsqueeze(1).unsqueeze(1).repeat(1, t_sz_first, h_sz_first, 1, 1, 1)
                predicted_3d_first_abs_single = predicted_3d_first_single + original_first_traj_single_all
                predicted_3d_first_abs_single = predicted_3d_first_abs_single.reshape(b_sz_first*t_sz_first*h_sz_first*f_sz_first, j_sz_first, c_sz_first)
                cam_first_single_all = cam.repeat(b_sz_first*t_sz_first*h_sz_first*f_sz_first, 1)
                reproject_first_2d =project_to_2d(predicted_3d_first_abs_single, cam_first_single_all)
                reproject_first_2d = reproject_first_2d.reshape(b_sz_first, t_sz_first, h_sz_first, f_sz_first, j_sz_first, 2)
                error_first = mpjpe_diffusion_all_min(predicted_3d_first_single, original_3d_first_single) # J-Best
                error_first_h = mpjpe_diffusion(predicted_3d_first_single, original_3d_first_single) # P-Best
                error_first_mean = mpjpe_diffusion_all_min(predicted_3d_first_single, original_3d_first_single, mean_pos=True) # P-Agg
                error_first_reproj_select = mpjpe_diffusion_reproj(predicted_3d_first_single, original_3d_first_single, reproject_first_2d, original_2d_first_error) # J-Agg
                epoch_loss_3d_first += original_3d_first_single.shape[0] * original_3d_first_single.shape[1] * error_first.clone()
                epoch_loss_3d_first_h += original_3d_first_single.shape[0] * original_3d_first_single.shape[1] * error_first_h.clone()
                epoch_loss_3d_first_mean += original_3d_first_single.shape[0] * original_3d_first_single.shape[1] * error_first_mean.clone()
                epoch_loss_3d_first_select += original_3d_first_single.shape[0] * original_3d_first_single.shape[1] * error_first_reproj_select.clone() 


                b_sz_dis, t_sz_dis, h_sz_dis, f_sz_dis, j_sz_dis, c_sz_dis =predicted_3d_dis_single.shape
                displacements_traj_single_all = displacements_traj_single.unsqueeze(1).unsqueeze(1).repeat(1, t_sz_dis, h_sz_dis, 1, 1, 1)
                predicted_3d_dis_abs_single = predicted_3d_dis_single + displacements_traj_single_all
                predicted_3d_dis_abs_single = predicted_3d_dis_abs_single.reshape(b_sz_dis*t_sz_dis*h_sz_dis*f_sz_dis, j_sz_dis, c_sz_dis)
                cam_dis_single_all = cam.repeat(b_sz_dis*t_sz_dis*h_sz_dis*f_sz_dis, 1)
                reproject_dis_2d =project_to_2d(predicted_3d_dis_abs_single, cam_dis_single_all)
                reproject_dis_2d = reproject_dis_2d.reshape(b_sz_dis, t_sz_dis, h_sz_dis, f_sz_dis, j_sz_dis, 2)
                error_dis = mpjpe_diffusion_all_min(predicted_3d_dis_single, displacements_3d_single) # J-Best
                error_dis_h = mpjpe_diffusion(predicted_3d_dis_single, displacements_3d_single) # P-Best
                error_dis_mean = mpjpe_diffusion_all_min(predicted_3d_dis_single, displacements_3d_single, mean_pos=True) # P-Agg
                error_dis_reproj_select = mpjpe_diffusion_reproj(predicted_3d_dis_single, displacements_3d_single, reproject_dis_2d, displacements_2d_single) # J-Agg
                epoch_loss_3d_dis += displacements_3d_single.shape[0] * displacements_3d_single.shape[1] * error_dis.clone()
                epoch_loss_3d_dis_h += displacements_3d_single.shape[0] * displacements_3d_single.shape[1] * error_dis_h.clone()
                epoch_loss_3d_dis_mean += displacements_3d_single.shape[0] * displacements_3d_single.shape[1] * error_dis_mean.clone()
                epoch_loss_3d_dis_select += displacements_3d_single.shape[0] * displacements_3d_single.shape[1] * error_dis_reproj_select.clone()
                
                if args.p2:
                    error_p2 = p_mpjpe_diffusion_all_min(predicted_3d_pos_single, original_3d_single)
                    error_h_p2 = p_mpjpe_diffusion(predicted_3d_pos_single, original_3d_single)
                    error_mean_p2 = p_mpjpe_diffusion_all_min(predicted_3d_pos_single, original_3d_single, mean_pos=True)
                    error_reproj_select_p2 = p_mpjpe_diffusion_reproj(predicted_3d_pos_single, original_3d_single, reproject_2d, original_2d_single)

                    epoch_loss_3d_pos_p2 += original_3d_single.shape[0] * original_3d_single.shape[1] * torch.from_numpy(error_p2)
                    epoch_loss_3d_pos_h_p2 += original_3d_single.shape[0] * original_3d_single.shape[1] * torch.from_numpy(error_h_p2)
                    epoch_loss_3d_pos_mean_p2 += original_3d_single.shape[0] * original_3d_single.shape[1] * torch.from_numpy(error_mean_p2)
                    epoch_loss_3d_pos_select_p2 += original_3d_single.shape[0] * original_3d_single.shape[1] * torch.from_numpy(error_reproj_select_p2)


                N += displacements_3d_single.shape[0] * displacements_3d_single.shape[1]
                N_first += original_3d_first_single.shape[0] * original_3d_first_single.shape[1]

                if quickdebug:
                    if N == displacements_3d_single.shape[0] * displacements_3d_single.shape[1]:
                        break
            if quickdebug:
                if N == displacements_3d_single.shape[0] * displacements_3d_single.shape[1]:
                    break


    log_path = os.path.join(args.checkpoint_dis, 'h36m_test_log_H%d_K%d.txt' %(args.num_proposals_dis, args.sampling_timesteps_dis))
    log_path_p2 = os.path.join(args.checkpoint_dis, 'p2_h36m_test_log_H%d_K%d.txt' %(args.num_proposals_dis, args.sampling_timesteps_dis))
    f = open(log_path, mode='a')
    f_p2 = open(log_path_p2, mode='a')
    if action is None:
        print('----------')
    else:
        print('----'+action+'----')
        f.write('----'+action+'----\n')
    e1 = (epoch_loss_3d_pos / N)*1000
    e1_h = (epoch_loss_3d_pos_h / N) * 1000
    e1_mean = (epoch_loss_3d_pos_mean / N) * 1000
    e1_select = (epoch_loss_3d_pos_select / N) * 1000
    if args.p2:
        if action is None:
            print('----------')
        else:
            print('----'+action+'----')
            f_p2.write('----'+action+'----\n')
        e2 = (epoch_loss_3d_pos_p2 / N) * 1000
        e2_h = (epoch_loss_3d_pos_h_p2 / N) * 1000
        e2_mean = (epoch_loss_3d_pos_mean_p2 / N) * 1000
        e2_select = (epoch_loss_3d_pos_select_p2 / N) * 1000
    print('Test time augmentation:', test_generator.augment_enabled())
    for ii in range(e1.shape[0]):
        print('step %d : Protocol #1 Error (MPJPE) J_Best:' % ii, e1[ii].item(), 'mm')
        f.write('step %d : Protocol #1 Error (MPJPE) J_Best: %f mm\n' % (ii, e1[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) P_Best:' % ii, e1_h[ii].item(), 'mm')
        f.write('step %d : Protocol #1 Error (MPJPE) P_Best: %f mm\n' % (ii, e1_h[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) P_Agg:' % ii, e1_mean[ii].item(), 'mm')
        f.write('step %d : Protocol #1 Error (MPJPE) P_Agg: %f mm\n' % (ii, e1_mean[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) J_Agg:' % ii, e1_select[ii].item(), 'mm')
        f.write('step %d : Protocol #1 Error (MPJPE) J_Agg: %f mm\n' % (ii, e1_select[ii].item()))
        
        if args.p2:
            print('step %d : Protocol #2 Error (MPJPE) J_Best:' % ii, e2[ii].item(), 'mm')
            f_p2.write('step %d : Protocol #2 Error (MPJPE) J_Best: %f mm\n' % (ii, e2[ii].item()))
            print('step %d : Protocol #2 Error (MPJPE) P_Best:' % ii, e2_h[ii].item(), 'mm')
            f_p2.write('step %d : Protocol #2 Error (MPJPE) P_Best: %f mm\n' % (ii, e2_h[ii].item()))
            print('step %d : Protocol #2 Error (MPJPE) P_Agg:' % ii, e2_mean[ii].item(), 'mm')
            f_p2.write('step %d : Protocol #2 Error (MPJPE) P_Agg: %f mm\n' % (ii, e2_mean[ii].item()))
            print('step %d : Protocol #2 Error (MPJPE) J_Agg:' % ii, e2_select[ii].item(), 'mm')
            f_p2.write('step %d : Protocol #2 Error (MPJPE) J_Agg: %f mm\n' % (ii, e2_select[ii].item()))

    print('----------')
    f.write('----------\n')
    f.close()
    f_p2.write('----------\n')
    f_p2.close()

    log_path_dis = os.path.join(args.checkpoint_dis, 'h36m_test_dis_log_H%d_K%d.txt' %(args.num_proposals_dis, args.sampling_timesteps_dis))
    f_dis = open(log_path_dis, mode='a')
    if action is None:
        print('----------')
    else:
        print('----'+action+'----')
        f_dis.write('----'+action+'----\n')
    e1_dis = (epoch_loss_3d_dis / N)*1000
    e1_dis_h = (epoch_loss_3d_dis_h / N) * 1000
    e1_dis_mean = (epoch_loss_3d_dis_mean / N) * 1000
    e1_dis_select = (epoch_loss_3d_dis_select / N) * 1000

    print('Test time augmentation:', test_generator.augment_enabled())
    for ii in range(e1_dis.shape[0]):
        print('step %d : Protocol #1 Error (MPJPE) J_Best:' % ii, e1_dis[ii].item(), 'mm')
        f_dis.write('step %d : Protocol #1 Error (MPJPE) J_Best: %f mm\n' % (ii, e1_dis[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) P_Best:' % ii, e1_dis_h[ii].item(), 'mm')
        f_dis.write('step %d : Protocol #1 Error (MPJPE) P_Best: %f mm\n' % (ii, e1_dis_h[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) P_Agg:' % ii, e1_dis_mean[ii].item(), 'mm')
        f_dis.write('step %d : Protocol #1 Error (MPJPE) P_Agg: %f mm\n' % (ii, e1_dis_mean[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) J_Agg:' % ii, e1_dis_select[ii].item(), 'mm')
        f_dis.write('step %d : Protocol #1 Error (MPJPE) J_Agg: %f mm\n' % (ii, e1_dis_select[ii].item()))

    print('----DISPLACEMENT------')
    f_dis.write('----------\n')
    f_dis.close()

    log_path_first = os.path.join(args.checkpoint_first, 'h36m_test_first_log_H%d_K%d.txt' %(args.num_proposals_first, args.sampling_timesteps_first))
    f_first = open(log_path_first, mode='a')
    if action is None:
        print('----------')
    else:
        print('----'+action+'----')
        f_first.write('----'+action+'----\n')
    e1_first = (epoch_loss_3d_first / N_first)*1000
    e1_first_h = (epoch_loss_3d_first_h / N_first) * 1000
    e1_first_mean = (epoch_loss_3d_first_mean / N_first) * 1000
    e1_first_select = (epoch_loss_3d_first_select / N_first) * 1000

    print('Test time augmentation:', test_generator.augment_enabled())
    for ii in range(e1_first.shape[0]):
        print('step %d : Protocol #1 Error (MPJPE) J_Best:' % ii, e1_first[ii].item(), 'mm')
        f_first.write('step %d : Protocol #1 Error (MPJPE) J_Best: %f mm\n' % (ii, e1_first[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) P_Best:' % ii, e1_first_h[ii].item(), 'mm')
        f_first.write('step %d : Protocol #1 Error (MPJPE) P_Best: %f mm\n' % (ii, e1_first_h[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) P_Agg:' % ii, e1_first_mean[ii].item(), 'mm')
        f_first.write('step %d : Protocol #1 Error (MPJPE) P_Agg: %f mm\n' % (ii, e1_first_mean[ii].item()))
        print('step %d : Protocol #1 Error (MPJPE) J_Agg:' % ii, e1_first_select[ii].item(), 'mm')
        f_first.write('step %d : Protocol #1 Error (MPJPE) J_Agg: %f mm\n' % (ii, e1_first_select[ii].item()))

    print('-----FIRST-----')
    f_first.write('----------\n')
    f_first.close()

    if args.p2:        
        return e1, e1_h, e1_mean, e1_select, e2, e2_h, e2_mean, e2_select, e1_first, e1_first_h, e1_first_mean, e1_first_select, e1_dis, e1_dis_h, e1_dis_mean, e1_dis_select
    else:
        return e1, e1_h, e1_mean, e1_select, e1_first, e1_first_h, e1_first_mean, e1_first_select, e1_dis, e1_dis_h, e1_dis_mean, e1_dis_select

if args.render:
    print('Rendering...')
    input_keypoints = keypoints[args.viz_subject][args.viz_action][args.viz_camera].copy()
    ground_truth = None
    if args.viz_subject in dataset.subjects() and args.viz_action in dataset[args.viz_subject]:
        if 'positions_3d' in dataset[args.viz_subject][args.viz_action]:
            ground_truth = dataset[args.viz_subject][args.viz_action]['positions_3d'][args.viz_camera].copy()
    if ground_truth is None:
        print('INFO: this action is unlabeled. Ground truth will not be rendered.')

    gen = UnchunkedGenerator_Seq(None, [ground_truth], [input_keypoints],
                             pad=pad, causal_shift=causal_shift, augment=args.test_time_augmentation,
                             kps_left=kps_left, kps_right=kps_right, joints_left=joints_left, joints_right=joints_right)
    prediction = evaluate(gen, return_predictions=True)
    if args.compare:
        from common.model_poseformer import PoseTransformer
        model_pf = PoseTransformer(num_frame=81, num_joints=17, in_chans=2, num_heads=8, mlp_ratio=2., qkv_bias=False, qk_scale=None,drop_path_rate=0.1)
        if torch.cuda.is_available():
            model_pf = nn.DataParallel(model_pf)
            model_pf = model_pf.cuda()
        prediction_pf = evaluate(gen, newmodel=model_pf, return_predictions=True)
        

    if ground_truth.shape[0] / receptive_field > ground_truth.shape[0] // receptive_field: 
        batch_num = (ground_truth.shape[0] // receptive_field) +1
        prediction2 = np.empty_like(ground_truth)
        for i in range(batch_num-1):
            prediction2[i*receptive_field:(i+1)*receptive_field,:,:] = prediction[i,:,:,:]
        left_frames = ground_truth.shape[0] - (batch_num-1)*receptive_field
        prediction2[-left_frames:,:,:] = prediction[-1,-left_frames:,:,:]
        prediction = prediction2
    elif ground_truth.shape[0] / receptive_field == ground_truth.shape[0] // receptive_field:
        prediction.reshape(ground_truth.shape[0], 17, 3)

    if args.viz_export is not None:
        print('Exporting joint positions to', args.viz_export)
        # Predictions are in camera space
        np.save(args.viz_export, prediction)

    if args.viz_output is not None:
        if ground_truth is not None:
            # Reapply trajectory
            trajectory = ground_truth[:, :1]
            ground_truth[:, 1:] += trajectory
            prediction += trajectory
            if args.compare:
                prediction_pf += trajectory

        # Invert camera transformation
        cam = dataset.cameras()[args.viz_subject][args.viz_camera]
        if ground_truth is not None:
            if args.compare:
                prediction_pf = camera_to_world(prediction_pf, R=cam['orientation'], t=cam['translation'])
            prediction = camera_to_world(prediction, R=cam['orientation'], t=cam['translation'])
            ground_truth = camera_to_world(ground_truth, R=cam['orientation'], t=cam['translation'])
        else:
            # If the ground truth is not available, take the camera extrinsic params from a random subject.
            # They are almost the same, and anyway, we only need this for visualization purposes.
            for subject in dataset.cameras():
                if 'orientation' in dataset.cameras()[subject][args.viz_camera]:
                    rot = dataset.cameras()[subject][args.viz_camera]['orientation']
                    break
            if args.compare:
                prediction_pf = camera_to_world(prediction_pf, R=rot, t=0)
                prediction_pf[:, :, 2] -= np.min(prediction_pf[:, :, 2])
            prediction = camera_to_world(prediction, R=rot, t=0)
            # We don't have the trajectory, but at least we can rebase the height
            prediction[:, :, 2] -= np.min(prediction[:, :, 2])
        
        if args.compare:
            anim_output = {'PoseFormer': prediction_pf}
            anim_output['Ours'] = prediction
            # print(prediction_pf.shape, prediction.shape)
        else:
            # anim_output = {'Reconstruction': prediction}
            anim_output = {'Reconstruction': ground_truth + np.random.normal(loc=0.0, scale=0.1, size=[ground_truth.shape[0], 17, 3])}
        
        if ground_truth is not None and not args.viz_no_ground_truth:
            anim_output['Ground truth'] = ground_truth

        input_keypoints = image_coordinates(input_keypoints[..., :2], w=cam['res_w'], h=cam['res_h'])

        from common.visualization import render_animation
        render_animation(input_keypoints, keypoints_metadata, anim_output,
                        dataset.skeleton(), dataset.fps(), args.viz_bitrate, cam['azimuth'], args.viz_output,
                        limit=args.viz_limit, downsample=args.viz_downsample, size=args.viz_size,
                        input_video_path=args.viz_video, viewport=(cam['res_w'], cam['res_h']),
                        input_video_skip=args.viz_skip)

else:
    print('Evaluating...')
    all_actions = {}
    all_actions_flatten = []
    all_actions_by_subject = {}
    for subject in subjects_test:
        if subject not in all_actions_by_subject:
            all_actions_by_subject[subject] = {}

        for action in dataset[subject].keys():
            action_name = action.split(' ')[0]
            if action_name not in all_actions:
                all_actions[action_name] = []
            if action_name not in all_actions_by_subject[subject]:
                all_actions_by_subject[subject][action_name] = []
            all_actions[action_name].append((subject, action))
            all_actions_flatten.append((subject, action))
            all_actions_by_subject[subject][action_name].append((subject, action))

    def fetch_actions(actions):
        out_poses_3d = []
        out_poses_2d = []
        out_camera_params = []

        for subject, action in actions:
            poses_2d = keypoints[subject][action]
            for i in range(len(poses_2d)): # Iterate across cameras
                out_poses_2d.append(poses_2d[i])

            poses_3d = dataset[subject][action]['positions_3d']
            assert len(poses_3d) == len(poses_2d), 'Camera count mismatch'
            for i in range(len(poses_3d)): # Iterate across cameras
                out_poses_3d.append(poses_3d[i])

            if subject in dataset.cameras():
                cams = dataset.cameras()[subject]
                assert len(cams) == len(poses_2d), 'Camera count mismatch'
                for cam in cams:
                    if 'intrinsic' in cam:
                        out_camera_params.append(cam['intrinsic'])

        stride = args.downsample
        if stride > 1:
            # Downsample as requested
            for i in range(len(out_poses_2d)):
                out_poses_2d[i] = out_poses_2d[i][::stride]
                if out_poses_3d is not None:
                    out_poses_3d[i] = out_poses_3d[i][::stride]

        return out_camera_params, out_poses_3d, out_poses_2d

    def run_evaluation(actions, action_filter=None):
        errors_p1 = []
        errors_p1_h = []
        errors_p1_mean = []
        errors_p1_select = []
        errors_p2 = []
        errors_p2_h = []
        errors_p2_mean = []
        errors_p2_select = []

        errors_p1_dis = []
        errors_p1_dis_h = []
        errors_p1_dis_mean = []
        errors_p1_dis_select = []


        errors_p1_first = []
        errors_p1_first_h = []
        errors_p1_first_mean = []
        errors_p1_first_select = []

        errors_vel = []
 


        for action_key in actions.keys():
            if action_filter is not None:
                found = False
                for a in action_filter:
                    if action_key.startswith(a):
                        found = True
                        break
                if not found:
                    continue

            cameras_act, poses_act, poses_2d_act = fetch_actions(actions[action_key])
            gen = UnchunkedGenerator_Seq(cameras_act, poses_act, poses_2d_act,
                                     pad=pad, causal_shift=causal_shift, augment=args.test_time_augmentation,
                                     kps_left=kps_left, kps_right=kps_right, joints_left=joints_left,
                                     joints_right=joints_right)

            if args.p2:
                e1, e1_h, e1_mean, e1_select, e2, e2_h, e2_mean, e2_select, e1_first, e1_first_h, e1_first_mean, e1_first_select, e1_dis, e1_dis_h, e1_dis_mean, e1_dis_select = evaluate(gen, action_key)
            else:
                e1, e1_h, e1_mean, e1_select, e1_first, e1_first_h, e1_first_mean, e1_first_select, e1_dis, e1_dis_h, e1_dis_mean, e1_dis_select = evaluate(gen, action_key)

            errors_p1.append(e1)
            errors_p1_h.append(e1_h)
            errors_p1_mean.append(e1_mean)
            errors_p1_select.append(e1_select)
            errors_p1_first.append(e1_first)
            errors_p1_first_h.append(e1_first_h)
            errors_p1_first_mean.append(e1_first_mean)
            errors_p1_first_select.append(e1_first_select)
            errors_p1_dis.append(e1_dis)
            errors_p1_dis_h.append(e1_dis_h)
            errors_p1_dis_mean.append(e1_dis_mean)
            errors_p1_dis_select.append(e1_dis_select)

            if args.p2:
                errors_p2.append(e2)
                errors_p2_h.append(e2_h)
                errors_p2_mean.append(e2_mean)
                errors_p2_select.append(e2_select)
   
        errors_p1 = torch.stack(errors_p1)
        errors_p1_actionwise = torch.mean(errors_p1, dim=0)
        errors_p1_h = torch.stack(errors_p1_h)
        errors_p1_actionwise_h = torch.mean(errors_p1_h, dim=0)
        errors_p1_mean = torch.stack(errors_p1_mean)
        errors_p1_actionwise_mean = torch.mean(errors_p1_mean, dim=0)
        errors_p1_select = torch.stack(errors_p1_select)
        errors_p1_actionwise_select = torch.mean(errors_p1_select, dim=0)
        errors_p1_first = torch.stack(errors_p1_first)
        errors_p1_first_actionwise = torch.mean(errors_p1_first, dim=0)
        errors_p1_first_h = torch.stack(errors_p1_first_h)
        errors_p1_first_actionwise_h = torch.mean(errors_p1_first_h, dim=0)
        errors_p1_first_mean = torch.stack(errors_p1_first_mean)
        errors_p1_first_actionwise_mean = torch.mean(errors_p1_first_mean, dim=0)
        errors_p1_first_select = torch.stack(errors_p1_first_select)
        errors_p1_first_actionwise_select = torch.mean(errors_p1_first_select, dim=0)
        errors_p1_dis = torch.stack(errors_p1_dis)
        errors_p1_dis_actionwise = torch.mean(errors_p1_dis, dim=0)
        errors_p1_dis_h = torch.stack(errors_p1_dis_h)
        errors_p1_dis_actionwise_h = torch.mean(errors_p1_dis_h, dim=0)
        errors_p1_dis_mean = torch.stack(errors_p1_dis_mean)
        errors_p1_dis_actionwise_mean = torch.mean(errors_p1_dis_mean, dim=0)
        errors_p1_dis_select = torch.stack(errors_p1_dis_select)
        errors_p1_dis_actionwise_select = torch.mean(errors_p1_dis_select, dim=0)

        if args.p2:
            errors_p2 = torch.stack(errors_p2)
            errors_p2_actionwise = torch.mean(errors_p2, dim=0)
            errors_p2_h = torch.stack(errors_p2_h)
            errors_p2_actionwise_h = torch.mean(errors_p2_h, dim=0)
            errors_p2_mean = torch.stack(errors_p2_mean)
            errors_p2_actionwise_mean = torch.mean(errors_p2_mean, dim=0)
            errors_p2_select = torch.stack(errors_p2_select)
            errors_p2_actionwise_select = torch.mean(errors_p2_select, dim=0)


        log_path = os.path.join(args.checkpoint_dis, 'h36m_test_log_H%d_K%d.txt' %(args.num_proposals_dis, args.sampling_timesteps_dis))
        f = open(log_path, mode='a')
        log_path_p2 = os.path.join(args.checkpoint_dis, 'p2_h36m_test_log_H%d_K%d.txt' %(args.num_proposals_dis, args.sampling_timesteps_dis))
        f_p2 = open(log_path_p2, mode='a')
        for ii in range(errors_p1_actionwise.shape[0]):
            print('step %d Protocol #1   (MPJPE) action-wise average J_Best: %f mm' % (ii, errors_p1_actionwise[ii].item()))
            f.write('step %d Protocol #1   (MPJPE) action-wise average J_Best: %f mm\n' % (ii, errors_p1_actionwise[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average P_Best: %f mm' % (ii, errors_p1_actionwise_h[ii].item()))
            f.write('step %d Protocol #1   (MPJPE) action-wise average P_Best: %f mm\n' % (ii, errors_p1_actionwise_h[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average P_Agg: %f mm' % (ii, errors_p1_actionwise_mean[ii].item()))
            f.write('step %d Protocol #1   (MPJPE) action-wise average P_Agg: %f mm\n' % (ii, errors_p1_actionwise_mean[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average J_Agg: %f mm' % (ii, errors_p1_actionwise_select[ii].item()))
            f.write('step %d Protocol #1   (MPJPE) action-wise average J_Agg: %f mm\n' % (ii, errors_p1_actionwise_select[ii].item()))
            
            if args.p2:
                print('step %d Protocol #2   (MPJPE) action-wise average J_Best: %f mm' % (ii, errors_p2_actionwise[ii].item()))
                f_p2.write('step %d Protocol #2   (MPJPE) action-wise average J_Best: %f mm\n' % (ii, errors_p2_actionwise[ii].item()))
                print('step %d Protocol #2   (MPJPE) action-wise average P_Best: %f mm' % (
                ii, errors_p2_actionwise_h[ii].item()))
                f_p2.write('step %d Protocol #2   (MPJPE) action-wise average P_Best: %f mm\n' % (
                ii, errors_p2_actionwise_h[ii].item()))
                print('step %d Protocol #2   (MPJPE) action-wise average P_Agg: %f mm' % (
                ii, errors_p2_actionwise_mean[ii].item()))
                f_p2.write('step %d Protocol #2   (MPJPE) action-wise average P_Agg: %f mm\n' % (
                ii, errors_p2_actionwise_mean[ii].item()))
                print('step %d Protocol #2   (MPJPE) action-wise average J_Agg: %f mm' % (
                    ii, errors_p2_actionwise_select[ii].item()))
                f_p2.write('step %d Protocol #2   (MPJPE) action-wise average J_Agg: %f mm\n' % (
                    ii, errors_p2_actionwise_select[ii].item()))

        f.close()
        f_p2.close()

        log_path_first = os.path.join(args.checkpoint_first, 'h36m_test_first_log_H%d_K%d.txt' %(args.num_proposals_first, args.sampling_timesteps_first))
        f_first = open(log_path_first, mode='a')
        for ii in range(errors_p1_first_actionwise.shape[0]):
            print('step %d Protocol #1   (MPJPE) action-wise average J_Best: %f mm' % (ii, errors_p1_first_actionwise[ii].item()))
            f_first.write('step %d Protocol #1   (MPJPE) action-wise average J_Best: %f mm\n' % (ii, errors_p1_first_actionwise[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average P_Best: %f mm' % (ii, errors_p1_first_actionwise_h[ii].item()))
            f_first.write('step %d Protocol #1   (MPJPE) action-wise average P_Best: %f mm\n' % (ii, errors_p1_first_actionwise_h[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average P_Agg: %f mm' % (ii, errors_p1_first_actionwise_mean[ii].item()))
            f_first.write('step %d Protocol #1   (MPJPE) action-wise average P_Agg: %f mm\n' % (ii, errors_p1_first_actionwise_mean[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average J_Agg: %f mm' % (
            ii, errors_p1_first_actionwise_select[ii].item()))
            f_first.write('step %d Protocol #1   (MPJPE) action-wise average J_Agg: %f mm\n' % (
            ii, errors_p1_first_actionwise_select[ii].item()))

        f_first.close()

        log_path_dis = os.path.join(args.checkpoint_dis, 'h36m_test_dis_log_H%d_K%d.txt' %(args.num_proposals_dis, args.sampling_timesteps_dis))
        f_dis = open(log_path_dis, mode='a')
        for ii in range(errors_p1_dis_actionwise.shape[0]):
            print('step %d Protocol #1   (MPJPE) action-wise average J_Best: %f mm' % (ii, errors_p1_dis_actionwise[ii].item()))
            f_dis.write('step %d Protocol #1   (MPJPE) action-wise average J_Best: %f mm\n' % (ii, errors_p1_dis_actionwise[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average P_Best: %f mm' % (ii, errors_p1_dis_actionwise_h[ii].item()))
            f_dis.write('step %d Protocol #1   (MPJPE) action-wise average P_Best: %f mm\n' % (ii, errors_p1_dis_actionwise_h[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average P_Agg: %f mm' % (ii, errors_p1_dis_actionwise_mean[ii].item()))
            f_dis.write('step %d Protocol #1   (MPJPE) action-wise average P_Agg: %f mm\n' % (ii, errors_p1_dis_actionwise_mean[ii].item()))
            print('step %d Protocol #1   (MPJPE) action-wise average J_Agg: %f mm' % (
            ii, errors_p1_dis_actionwise_select[ii].item()))
            f_dis.write('step %d Protocol #1   (MPJPE) action-wise average J_Agg: %f mm\n' % (
            ii, errors_p1_dis_actionwise_select[ii].item()))

        f_dis.close()




    if not args.by_subject:
        run_evaluation(all_actions, action_filter)
    else:
        for subject in all_actions_by_subject.keys():
            print('Evaluating on subject', subject)
            run_evaluation(all_actions_by_subject[subject], action_filter)
            print('')
if not args.nolog:
    writer.close()