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

from common.diffusionpose_keyframe import *
from common.diffusionpose_displacement import *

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
min_loss_dis = args.min_loss_dis
min_loss_pos = args.min_loss_pos
width = cam['res_w']
height = cam['res_h']
num_joints = keypoints_metadata['num_joints']


model_first_test_temp = FIRST(args,joints_left, joints_right, is_train=False)
model_dis_train = OURS_displacement(args, joints_left, joints_right, is_train=True)
model_dis_test_temp = OURS_displacement(args,joints_left, joints_right, is_train=False)
model_dis = OURS_displacement(args,joints_left, joints_right,  is_train=False, num_proposals=args.num_proposals_dis, sampling_timesteps=args.sampling_timesteps_dis)

causal_shift = 0
model_params_dis = 0

for parameter in model_dis.parameters():
    model_params_dis += parameter.numel()

print('INFO: Trainable parameter count for DIS module:', model_params_dis/1000000, 'Million')
if not args.nolog:
    writer.add_text(args.log+'_'+TIMESTAMP + '/Trainable parameter count DIS', str(model_params_dis/1000000) + ' Million')

# make model parallel
if torch.cuda.is_available():

    model_first_test_temp = nn.DataParallel(model_first_test_temp)
    model_first_test_temp = model_first_test_temp.cuda()
    model_dis = nn.DataParallel(model_dis)
    model_dis = model_dis.cuda()
    model_dis_train = nn.DataParallel(model_dis_train)
    model_dis_train = model_dis_train.cuda()
    model_dis_test_temp = nn.DataParallel(model_dis_test_temp)
    model_dis_test_temp = model_dis_test_temp.cuda()

if args.resume or args.evaluate:

    chk_filename_dis = os.path.join(args.checkpoint_dis, args.resume if args.resume else args.evaluate)
    print('Loading checkpoint', chk_filename_dis)
    checkpoint_dis = torch.load(chk_filename_dis, map_location=lambda storage, loc: storage)
    print('This model was trained for {} epochs'.format(checkpoint_dis['epoch']))    
    model_dis_train.load_state_dict(checkpoint_dis['model_dis'], strict=False)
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
        # inputs_2d_p = np.pad(inputs_2d_p, ((0, receptive_field-inputs_2d_p.shape[0]), (0, 0), (0, 0)), 'edge')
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

# Training start
if not args.evaluate:
    cameras_train, poses_train, poses_train_2d = fetch(subjects_train, action_filter, subset=args.subset)

    chk_file_path_first = os.path.join(args.checkpoint_first, 'best_epoch.bin')
    print('Loading best KEYFRAME checkpoint', chk_file_path_first)
    checkpoint_first = torch.load(chk_file_path_first, map_location=lambda storage, loc: storage)
    print('This KEYFRAME model was trained for {} epochs'.format(checkpoint_first['epoch']))
    model_first_test_temp.load_state_dict(checkpoint_first['model_first'])
    model_first_test_temp.eval()

    lr_dis = args.learning_rate_dis
    optimizer_dis = optim.AdamW(model_dis_train.parameters(), lr=lr_dis, weight_decay=0.1)

    lr_decay = args.lr_decay
    
    losses_3d_train_first = []
    losses_3d_first_train = []
    losses_3d_valid_first = []
    
    losses_3d_train_dis = []
    losses_3d_dis_train = []
    losses_3d_valid_dis = []
    losses_3d_train_pos = []
    losses_3d_pos_train = []
    losses_3d_valid_pos = []

    losses_3d_diff_train = []
    losses_3d_train_eval = []
    losses_3d_depth_valid = []
    

    epoch = 0
    best_epoch_dis = 0
    initial_momentum = 0.1
    final_momentum = 0.001

    # get training data
    train_generator_dis = ChunkedGenerator_Seq(args.batch_size//args.stride, cameras_train, poses_train, poses_train_2d, args.number_of_frames,
                                       pad=pad, causal_shift=causal_shift, shuffle=True, augment=args.data_augmentation,
                                       kps_left=kps_left, kps_right=kps_right, joints_left=joints_left, joints_right=joints_right)
    train_generator_eval = UnchunkedGenerator_Seq(cameras_train, poses_train, poses_train_2d,
                                              pad=pad, causal_shift=causal_shift, augment=False)

    print('INFO: Training on {} frames'.format(train_generator_eval.num_frames()))
    if not args.nolog:
        writer.add_text(args.log+'_'+TIMESTAMP + '/Training Frames', str(train_generator_eval.num_frames()))

    if args.resume:
        epoch = checkpoint_dis['epoch']
        if 'optimizer' in checkpoint_dis and checkpoint_dis['optimizer'] is not None:
            optimizer_dis.load_state_dict(checkpoint_dis['optimizer'])
            train_generator_dis.set_random_state(checkpoint_dis['random_state'])
        else:
            print('WARNING: this checkpoint_dis does not contain an optimizer state. The optimizer will be reinitialized.')

        if not args.coverlr:
            lr_dis = checkpoint_dis['lr_dis']
    

    print('** Note: reported losses are averaged over all frames.')
    print('** The final evaluation will be carried out after the last training epoch.')

    # Pos model only
    while epoch < args.epochs:
        start_time = time()
        epoch_loss_3d_train_first = 0
        epoch_loss_3d_first_train = 0
        
        epoch_loss_3d_train_dis = 0
        epoch_loss_3d_dis_train = 0

        epoch_loss_3d_train_pos = 0
        epoch_loss_3d_pos_train = 0
             
        epoch_loss_3d_diff_train = 0
        epoch_loss_traj_train = 0
        epoch_loss_2d_train_unlabeled = 0
        N = 0
        N_first = 0
        N_semi = 0
        model_dis_train.train()
        iteration = 0

        num_batches = train_generator_dis.batch_num()

        # Just train 1 time, for quick debug
        quickdebug=args.debug
        for cameras_train, batch_3d, batch_2d in train_generator_dis.next_epoch():

            if iteration % 1000 == 0:
                print("%d/%d"% (iteration, num_batches))

            if cameras_train is not None:
                cameras_train = torch.from_numpy(cameras_train.astype('float32'))
            original_3d = torch.from_numpy(batch_3d.astype('float32')) 
            original_2d = torch.from_numpy(batch_2d.astype('float32')) 
            original_2d_flip = original_2d.clone()
            original_2d_flip[:, :, :, 0] *= -1
            original_2d_flip[:, :, kps_left + kps_right, :] = original_2d_flip[:, :, kps_right + kps_left, :]

            if torch.cuda.is_available():
                original_2d = original_2d.cuda()
                original_3d = original_3d.cuda()
                original_2d_flip = original_2d_flip.cuda()            
                if cameras_train is not None:
                    cameras_train = cameras_train.cuda()
            original_3d[:, :, 0] = 0
            displacements_2d = Displacement_2d(original_2d)
            displacements_3d = Displacement_3d(original_3d)

            optimizer_dis.zero_grad()
            # 3D first pose
            original_3d_first = original_3d[:, torch.arange(0, original_3d.size(1), interval_keyframe), :, :]
            
            # Predict 3D displacement
            original_3d_first_p = original_3d_first[:, 0, 0]
            group_num = receptive_field // interval_displacement # number of displacement group
            original_2d_pose = original_2d.chunk(group_num,dim=1)
            original_2d_pose = torch.cat(original_2d_pose,dim=0) # b*group_num, interval_displacement, 17, 2
            displacements_3d_chunk = displacements_3d.chunk(group_num,dim=1)
            displacements_3d_group = torch.cat(displacements_3d_chunk,dim=0) # b*group_num, interval_displacement, 17, 3
            displacements_3d_group[:,0] = 0          
            predicted_3d_keyframe = original_3d_first_p.chunk(group_num,dim=1)
            predicted_3d_keyframe = torch.cat(predicted_3d_keyframe,dim=0) # b*group_num, 3, 17, 3
            keyframe_pred = predicted_3d_keyframe[:,0:1]

            predicted_3d_dis_group = model_dis_train(original_2d_pose, displacements_3d_group, keyframe_pred)
            predicted_3d_dis = predicted_3d_dis_group.chunk(group_num,dim=0)
            predicted_3d_dis = torch.cat(predicted_3d_dis,dim=1) # b, f, 17, 3
            loss_3d_dis = mpjpe(predicted_3d_dis, displacements_3d) # MSE loss displacement

            # Predict 3D pose
            gn = interval_displacement // interval_keyframe # number of keyframe in one displacement group
            dis_group = predicted_3d_dis_group.chunk(gn,dim=1)
            dis_group = torch.cat(dis_group,dim=0) # b*group_num*gn, interval_keyframe, 17, 3
            dis_group[:,0] = 0
            dis_group = torch.cumsum(dis_group,dim=1) # b*group_num*gn, interval_keyframe, 17, 3
            g_num = receptive_field // interval_keyframe // gn
            keyframe_group = original_3d_first_p.chunk(g_num,dim=1)
            keyframe_group = torch.cat(keyframe_group,dim=0) # b*group_num, 3, 17, 3
            keyframe_group = keyframe_group.chunk(gn,dim=1)
            keyframe_group = torch.cat(keyframe_group,dim=0) # b*group_num*gn, 1, 17, 3
            predicted_3d_pose_group = keyframe_group + dis_group
            predicted_3d_pose = predicted_3d_pose_group.chunk(gn,dim=0)
            predicted_3d_pose = torch.cat(predicted_3d_pose,dim=1) # b*group_num, interval_displacement, 17, 3
            predicted_3d_pose = predicted_3d_pose.chunk(group_num,dim=0)
            predicted_3d_pose = torch.cat(predicted_3d_pose,dim=1) # b, f, 17, 3
            loss_3d_pos = mpjpe(predicted_3d_pose, original_3d) # MSE loss pose

            # displacement loss
            loss_total_dis = loss_3d_dis
            lambda_dis = 20
            loss_total_pos = loss_3d_pos
            loss_total = lambda_dis * loss_3d_dis + loss_3d_pos
            loss_total.backward(loss_total_dis.clone().detach())

            loss_total_dis = torch.mean(loss_total_dis)
            loss_total_pos = torch.mean(loss_total_pos)

            epoch_loss_3d_train_pos += original_3d.shape[0] * original_3d.shape[1] * loss_total_pos.item()
            epoch_loss_3d_pos_train += original_3d.shape[0] * original_3d.shape[1] * loss_3d_pos.item()
            epoch_loss_3d_train_dis += original_3d.shape[0] * original_3d.shape[1] * loss_total_dis.item()
            epoch_loss_3d_dis_train += original_3d.shape[0] * original_3d.shape[1] * loss_3d_dis.item()
            N += original_3d.shape[0] * original_3d.shape[1]
            optimizer_dis.step() 

            iteration += 1

            if quickdebug:
                if N==original_3d.shape[0] * original_3d.shape[1]:
                    break

        losses_3d_train_dis.append(epoch_loss_3d_train_dis / N)
        losses_3d_dis_train.append(epoch_loss_3d_dis_train / N)
        losses_3d_train_pos.append(epoch_loss_3d_train_pos / N)
        losses_3d_pos_train.append(epoch_loss_3d_pos_train / N)
        # torch.cuda.empty_cache()

        # End-of-epoch evaluation
        with torch.no_grad():
            model_dis_test_temp.load_state_dict(model_dis_train.state_dict(), strict=False)
            model_dis_test_temp.eval()

            epoch_loss_3d_valid_first = None
            epoch_loss_3d_valid_pos = None
            epoch_loss_3d_valid_dis = None
            epoch_loss_3d_depth_valid = 0
            epoch_loss_traj_valid = 0
            epoch_loss_2d_valid = 0
            epoch_loss_3d_vel = 0
            N = 0
            N_first = 0
            iteration = 0
            if not args.no_eval:
                # Evaluate on test set
                for cam, batch, batch_2d in test_generator.next_epoch():                    
                    original_3d = torch.from_numpy(batch.astype('float32')) 
                    original_2d = torch.from_numpy(batch_2d.astype('float32')) 
                    
                    ##### apply test-time-augmentation (following Videopose3d)
                    original_2d_flip = original_2d.clone()
                    original_2d_flip[:, :, :, 0] *= -1
                    original_2d_flip[:, :, kps_left + kps_right, :] = original_2d_flip[:, :, kps_right + kps_left, :]
                    

                    ##### convert size
                    original_3d_p = original_3d
                    original_2d, original_3d = eval_data_prepare(receptive_field, original_2d, original_3d_p)
                    original_2d_flip, _ = eval_data_prepare(receptive_field, original_2d_flip, original_3d_p)
                    
                    if torch.cuda.is_available():
                        original_2d = original_2d.cuda()
                        original_3d = original_3d.cuda()
                        original_2d_flip = original_2d_flip.cuda()
                        
                    original_3d[:, :, 0] = 0
                    displacements_2d = Displacement_2d(original_2d)
                    displacements_3d = Displacement_3d(original_3d)

                    # Predict 3D first pose
                    original_3d_first = original_3d[:, torch.arange(0, original_3d.size(1), interval_keyframe), :, :]
                    b, f, n, c = original_2d.shape
                    zero_frame = original_2d[:, 0:1, :, :]
                    original_2d_zero = torch.cat((zero_frame, original_2d), dim=1)
                    original_2d_zero = original_2d_zero[:, :-1, :, :]
                    original_2d_groups = original_2d_zero.chunk(original_3d_first.size(1), dim=1)
                    original_2d_first = torch.stack(original_2d_groups, dim=1)
                    original_2d_first = rearrange(original_2d_first, 'b f g n c  -> b f n (g c)', )

                    zero_frame_flip = original_2d_flip[:, 0:1, :, :]
                    original_2d_zero_flip = torch.cat((zero_frame_flip, original_2d_flip), dim=1)
                    original_2d_zero_flip = original_2d_zero_flip[:, :-1, :, :]
                    original_2d_groups_flip = original_2d_zero_flip.chunk(original_3d_first.size(1), dim=1)
                    original_2d_first_flip = torch.stack(original_2d_groups_flip, dim=1)
                    original_2d_first_flip = rearrange(original_2d_first_flip, 'b f g n c  -> b f n (g c)', )

                    predicted_3d_first = model_first_test_temp(original_2d_first, original_3d_first, input_2d_flip=original_2d_first_flip)
                    predicted_3d_first[:, :, :, :, 0] = 0

                    # Predict 3D displacement
                    group_num = receptive_field // interval_displacement
                    keyframe_pred = torch.squeeze(predicted_3d_first,dim=1) # b, h, f/interval_keyframe, 17, 3
                    keyframe_pred = keyframe_pred.chunk(group_num,dim=2)
                    keyframe_pred = torch.cat(keyframe_pred,dim=0)
                    keyframe_pred = keyframe_pred[:,:,0:1]
                    keyframe_pred_flip = keyframe_pred.clone()
                    keyframe_pred_flip[:, :, :, :, 0] *= -1
                    keyframe_pred_flip[:, :, :, kps_left + kps_right, :] = keyframe_pred_flip[:, :, :, kps_right + kps_left, :]
                
                    displacements_3d_chunk = displacements_3d.chunk(group_num,dim=1)
                    displacements_3d_group = torch.cat(displacements_3d_chunk,dim=0) # b*group_num, interval_displacement, 17, 3
                    displacements_3d_group[:,0] = 0
                    original_2d_pose = original_2d.chunk(group_num,dim=1)
                    original_2d_pose = torch.cat(original_2d_pose,dim=0) # b*group_num, interval_displacement, 17, 2
                    original_2d_pose_flip = original_2d_flip.chunk(group_num,dim=1)
                    original_2d_pose_flip = torch.cat(original_2d_pose_flip,dim=0) # b*group_num, interval_displacement, 17, 2
                    predicted_3d_dis_group = model_dis_test_temp(original_2d_pose, displacements_3d_group, keyframe_pred, 
                                                                 input_2d_flip=original_2d_pose_flip, first_flip=keyframe_pred_flip)
                    predicted_3d_dis_group[:, :, :, :, 0] = 0
                    predicted_3d_dis = predicted_3d_dis_group.chunk(group_num,dim=0)
                    predicted_3d_dis = torch.cat(predicted_3d_dis,dim=3) # b, f, 17, 3

                    # Predict 3D pose
                    gn = interval_displacement // interval_keyframe
                    dis_group = predicted_3d_dis_group.chunk(gn,dim=3)
                    dis_group = torch.cat(dis_group,dim=0)
                    dis_group[:,:,:,0] = 0
                    dis_group = torch.cumsum(dis_group,dim=3)
                    g_num = receptive_field // interval_keyframe //gn
                    keyframe_group = predicted_3d_first.chunk(g_num,dim=3)
                    keyframe_group = torch.cat(keyframe_group,dim=0)
                    keyframe_group = keyframe_group.chunk(gn,dim=3)
                    keyframe_group = torch.cat(keyframe_group,dim=0)
                    predicted_3d_pose_group = keyframe_group + dis_group
                    predicted_3d_pose = predicted_3d_pose_group.chunk(gn,dim=0)
                    predicted_3d_pose = torch.cat(predicted_3d_pose,dim=3)
                    predicted_3d_pose = predicted_3d_pose.chunk(group_num,dim=0)
                    predicted_3d_pose = torch.cat(predicted_3d_pose,dim=3)

                    # Errors
                    # keyframe error
                    error_first = mpjpe_diffusion(predicted_3d_first, original_3d_first)
                    # displacement error
                    error_dis = mpjpe_diffusion(predicted_3d_dis, displacements_3d)
                    # pose error
                    error_pos = mpjpe_diffusion(predicted_3d_pose, original_3d)


                    if iteration == 0:
                        epoch_loss_3d_valid_first = original_3d_first.shape[0] * original_3d_first.shape[1] * error_first.clone()
                        epoch_loss_3d_valid_dis = displacements_3d.shape[0] * displacements_3d.shape[1] * error_dis.clone()
                        epoch_loss_3d_valid_pos = original_3d.shape[0] * original_3d.shape[1] * error_pos.clone()
                    else:
                        epoch_loss_3d_valid_first += original_3d_first.shape[0] * original_3d_first.shape[1] * error_first.clone()
                        epoch_loss_3d_valid_dis += displacements_3d.shape[0] * displacements_3d.shape[1] * error_dis.clone()
                        epoch_loss_3d_valid_pos += original_3d.shape[0] * original_3d.shape[1] * error_pos.clone()
    
                    N += displacements_3d.shape[0] * displacements_3d.shape[1]
                    N_first += original_3d_first.shape[0] * original_3d_first.shape[1]

                    iteration += 1

                    if quickdebug:
                        if N == original_3d.shape[0] * original_3d.shape[1]:
                            break

                losses_3d_valid_first.append(epoch_loss_3d_valid_first / N_first)
                losses_3d_valid_dis.append(epoch_loss_3d_valid_dis / N)
                losses_3d_valid_pos.append(epoch_loss_3d_valid_pos / N)


        elapsed = (time() - start_time) / 60

        if args.no_eval:
            log_path_first = os.path.join(args.checkpoint_first, 'training_log_first.txt')
            f_first = open(log_path_first, mode='a')
            f_first.write('[%d] time %.2f 3d_train   3d_first_train   3d_diff_train %f\n' % (
                epoch + 1,
                elapsed,
                losses_3d_diff_train[-1] * 1000
            ))
            f_first.close()

            log_path_dis = os.path.join(args.checkpoint_dis, 'training_log_dis.txt')
            f_dis = open(log_path_dis, mode='a')
            f_dis.write('[%d] time %.2f lr_dis %f 3d_train %f 3d_dis_train %f 3d_diff_train %f\n' % (
                epoch + 1,
                elapsed,
                lr_dis,
                losses_3d_train_dis[-1] * 1000,
                losses_3d_dis_train[-1] * 1000,
                losses_3d_diff_train[-1] * 1000
            ))
            f_dis.close()

            log_path_dis = os.path.join(args.checkpoint_dis, 'training_log_pos.txt')
            f_pos = open(log_path_dis, mode='a')
            f_pos.write('[%d] time %.2f lr_dis %f 3d_train %f 3d_pos_train %f 3d_diff_train %f\n' % (
                epoch + 1,
                elapsed,
                lr_dis,
                losses_3d_train_pos[-1] * 1000,
                losses_3d_pos_train[-1] * 1000,
                losses_3d_diff_train[-1] * 1000
            ))
            f_pos.close()

        else:
            log_path_first = os.path.join(args.checkpoint_first, 'training_log_first.txt')
            f_first = open(log_path_first, mode='a')
            f_first.write('[%d] time %.2f 3d_train  3d_first_train   3d_first_valid %f\n' % (
                epoch + 1,
                elapsed,
                losses_3d_valid_first[-1][0] * 1000
            ))
            f_first.close()

            log_path_dis = os.path.join(args.checkpoint_dis, 'training_log_dis.txt')
            f_dis = open(log_path_dis, mode='a')
            f_dis.write('[%d] time %.2f lr_dis %f 3d_train %f 3d_dis_train %f 3d_dis_valid %f\n' % (
                epoch + 1,
                elapsed,
                lr_dis,
                losses_3d_train_dis[-1] * 1000,
                losses_3d_dis_train[-1] * 1000,
                losses_3d_valid_dis[-1][0] * 1000
            ))
            f_dis.close()

            log_path_pose = os.path.join(args.checkpoint_dis, 'training_log_pos.txt')
            f_pos = open(log_path_pose, mode='a')
            f_pos.write('[%d] time %.2f lr_dis %f 3d_train %f 3d_pos_train %f 3d_pos_valid %f\n' % (
                epoch + 1,
                elapsed,
                lr_dis,
                losses_3d_train_pos[-1] * 1000,
                losses_3d_pos_train[-1] * 1000,
                losses_3d_valid_pos[-1][0] * 1000
            ))
            f_pos.close()


            if not args.nolog:
                writer.add_scalar("Loss/3d validation loss displacement", losses_3d_valid_dis[-1] * 1000, epoch+1)
                writer.add_scalar("Loss/3d validation loss pose", losses_3d_valid_pos[-1] * 1000, epoch+1)
        if not args.nolog:
            writer.add_scalar("Loss/3d training loss pose", losses_3d_train_pos[-1] * 1000, epoch+1)
            writer.add_scalar("Loss/3d training loss displacement", losses_3d_train_dis[-1] * 1000, epoch+1)
            writer.add_scalar("Parameters/learing rate displacement", lr_dis, epoch+1)
            writer.add_scalar('Parameters/training time per epoch', elapsed, epoch+1)
        # Decay learning rate exponentially
        lr_dis *= lr_decay
        for param_group in optimizer_dis.param_groups:
            param_group['lr'] *= lr_decay
        epoch += 1

        # Decay BatchNorm momentum
        # momentum = initial_momentum * np.exp(-epoch/args.epochs * np.log(initial_momentum/final_momentum))
        # model_pos_train.set_bn_momentum(momentum)

        # Save checkpoint if necessary
        if epoch % args.checkpoint_frequency == 0:
            chk_path_dis = os.path.join(args.checkpoint_dis, 'epoch_{}.bin'.format(epoch))
            print('Saving DISPLACEMENT checkpoint to', chk_path_dis)
            torch.save({
                'epoch': epoch,
                'lr_dis': lr_dis,
                'random_state': train_generator_dis.random_state(),
                'optimizer': optimizer_dis.state_dict(),
                'model_dis': model_dis_train.state_dict(),
            }, chk_path_dis)


        best_chk_path_pose = os.path.join(args.checkpoint_dis, 'best_epoch.bin')
        if losses_3d_valid_pos[-1][0] * 1000 < min_loss_pos:
            min_loss_pos = losses_3d_valid_pos[-1] * 1000
            best_epoch_pos = epoch
            print("save best pose checkpoint")
            torch.save({
                'epoch': epoch,
                'lr_dis': lr_dis,
                'random_state': train_generator_dis.random_state(),
                'optimizer': optimizer_dis.state_dict(),
                'model_dis': model_dis_train.state_dict(),
            }, best_chk_path_pose)
            f_dis = open(log_path_pose, mode='a')
            f_dis.write('best epoch\n')
            f_dis.close()
        
# Training end

