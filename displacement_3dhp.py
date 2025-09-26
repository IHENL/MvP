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

# from einops import rearrange, repeat
from einops import rearrange, repeat
from copy import deepcopy

from common.camera import *
import collections

from common.diffusionpose_3dhp_keyframe import *
from common.diffusionpose_3dhp_displacement import *

from common.loss import *
from common.generators_3dhp import ChunkedGenerator_Seq, UnchunkedGenerator_Seq
from time import time
from common.utils import *
from common.logging import Logger
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

import scipy.io as scio

#cudnn.benchmark = True       
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# import ptvsd
# ptvsd.enable_attach(address = ('192.168.210.130', 5678))
# print("ptvsd start")
# ptvsd.wait_for_attach()
# print("start debuging")
# joints_errs = []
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
dataset_path = 'data/data_3d_' + args.dataset + '.npz'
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

out_poses_3d_train = {}
out_poses_2d_train = {}
out_poses_3d_test = {}
out_poses_2d_test = {}
valid_frame = {}

kps_left, kps_right = [5, 6, 7, 11, 12, 13], [2, 3, 4, 8, 9, 10]
joints_left, joints_right = [5, 6, 7, 11, 12, 13], [2, 3, 4, 8, 9, 10]


data_train = np.load("data/data_train_3dhp_ori.npz", allow_pickle=True)['data'].item()
for seq in data_train.keys():
    for cam in data_train[seq][0].keys():
        anim = data_train[seq][0][cam]

        subject_name, seq_name = seq.split(" ")

        data_3d = anim['data_3d']
        data_3d[:, :14] -= data_3d[:, 14:15]
        data_3d[:, 15:] -= data_3d[:, 14:15]
        out_poses_3d_train[(subject_name, seq_name, cam)] = data_3d

        data_2d = anim['data_2d']

        data_2d[..., :2] = normalize_screen_coordinates(data_2d[..., :2], w=2048, h=2048)
        out_poses_2d_train[(subject_name, seq_name, cam)] = data_2d


data_test = np.load("data/data_test_3dhp_ori.npz", allow_pickle=True)['data'].item()
for seq in data_test.keys():

    anim = data_test[seq]

    valid_frame[seq] = anim["valid"]

    data_3d = anim['data_3d']
    data_3d[:, :14] -= data_3d[:, 14:15]
    data_3d[:, 15:] -= data_3d[:, 14:15]
    out_poses_3d_test[seq] = data_3d

    data_2d = anim['data_2d']

    if seq == "TS5" or seq == "TS6":
        width = 1920
        height = 1080
    else:
        width = 2048
        height = 2048
    data_2d[..., :2] = normalize_screen_coordinates(data_2d[..., :2], w=width, h=height)
    out_poses_2d_test[seq] = data_2d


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

#cameras_valid, poses_valid, poses_valid_2d = fetch(subjects_test, action_filter)

# set receptive_field as number assigned
receptive_field = args.number_of_frames
interval_keyframe = args.interval_keyframe
interval_displacement = args.interval_displacement
receptive_field_first = receptive_field // interval_keyframe
receptive_field_displacement = interval_displacement

# receptive_field = receptive_field_sum // 9
print('INFO: Receptive field: {} frames'.format(receptive_field))
if not args.nolog:
    writer.add_text(args.log+'_'+TIMESTAMP + '/Receptive field', str(receptive_field))
pad = (receptive_field -1) // 2 # Padding on each side
min_loss_dis = args.min_loss_dis
min_loss_pos = args.min_loss_pos


model_first_test_temp = FIRST(args,joints_left, joints_right, is_train=False)
model_first = FIRST(args,joints_left, joints_right,  is_train=False, num_proposals=args.num_proposals_first, sampling_timesteps=args.sampling_timesteps_first)
model_dis_train = DISPLACEMENT(args, joints_left, joints_right, is_train=True)
model_dis_test_temp = DISPLACEMENT(args,joints_left, joints_right, is_train=False)
model_dis = DISPLACEMENT(args,joints_left, joints_right,  is_train=False, num_proposals=args.num_proposals_dis, sampling_timesteps=args.sampling_timesteps_dis)

#################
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
    model_first = nn.DataParallel(model_first)
    model_first = model_first.cuda()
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


test_generator = UnchunkedGenerator_Seq(None, out_poses_3d_test, out_poses_2d_test,
                                    pad=pad, causal_shift=causal_shift, augment=False,
                                    kps_left=kps_left, kps_right=kps_right, joints_left=joints_left, joints_right=joints_right, valid_frame=valid_frame)
print('INFO: Testing on {} frames'.format(test_generator.num_frames()))
if not args.nolog:
    writer.add_text(args.log+'_'+TIMESTAMP + '/Testing Frames', str(test_generator.num_frames()))

def eval_data_prepare(receptive_field, inputs_2d, inputs_3d, valid_frame):

    assert inputs_2d.shape[:-1] == inputs_3d.shape[:-1], "2d and 3d inputs shape must be same! "+str(inputs_2d.shape)+str(inputs_3d.shape)
    inputs_2d_p = torch.squeeze(inputs_2d)
    inputs_3d_p = torch.squeeze(inputs_3d)
    valid_frame = valid_frame.unsqueeze(1)

    if inputs_2d_p.shape[0] / receptive_field > inputs_2d_p.shape[0] // receptive_field: 
        out_num = inputs_2d_p.shape[0] // receptive_field+1
    elif inputs_2d_p.shape[0] / receptive_field == inputs_2d_p.shape[0] // receptive_field:
        out_num = inputs_2d_p.shape[0] // receptive_field

    eval_input_2d = torch.empty(out_num, receptive_field, inputs_2d_p.shape[1], inputs_2d_p.shape[2])
    eval_input_3d = torch.empty(out_num, receptive_field, inputs_3d_p.shape[1], inputs_3d_p.shape[2])
    eval_valid_frame = torch.empty(out_num, receptive_field, 1)

    for i in range(out_num-1):
        eval_input_2d[i,:,:,:] = inputs_2d_p[i*receptive_field:i*receptive_field+receptive_field,:,:]
        eval_input_3d[i,:,:,:] = inputs_3d_p[i*receptive_field:i*receptive_field+receptive_field,:,:]
        eval_valid_frame[i, :, :] = valid_frame[i * receptive_field:i * receptive_field + receptive_field, :]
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
    if valid_frame.shape[0] < receptive_field:
        pad_right = receptive_field-valid_frame.shape[0]
        valid_frame = rearrange(valid_frame, 'f c -> c f')
        valid_frame = F.pad(valid_frame, (0,pad_right), mode='replicate')
        valid_frame = rearrange(valid_frame, 'c f -> f c')
    eval_input_2d[-1,:,:,:] = inputs_2d_p[-receptive_field:,:,:]
    eval_input_3d[-1,:,:,:] = inputs_3d_p[-receptive_field:,:,:]
    eval_valid_frame[-1, :, :] = valid_frame[-receptive_field:, :]

    return eval_input_2d, eval_input_3d, eval_valid_frame


def pose_post_process(pose_pred, data_list, keys, receptive_field):
    for ii in range(pose_pred.shape[0] - 1):
        data_list[keys][:, ii * receptive_field:(ii + 1) * receptive_field] = pose_pred[ii]
    data_list[keys][:, -receptive_field:] = pose_pred[-1]
    data_list[keys] = data_list[keys].transpose(3, 2, 1, 0)
    return data_list

def cam_mm_to_pix(cam, cam_data):
    # w, h, ss_x, ss_y
    mx = cam_data[0] / cam_data[2]
    my = cam_data[1] / cam_data[3]
    cam[0] = cam[0] * mx
    cam[1] = cam[1] * my
    cam[2] = cam[2] * mx + cam_data[0]/2
    cam[3] = cam[3] * my + cam_data[1]/2

    return cam
###################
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

# Training start
if not args.evaluate:
    #cameras_train, poses_train, poses_train_2d = fetch(subjects_train, action_filter, subset=args.subset)

    chk_file_path_first = os.path.join(args.checkpoint_first, 'best_epoch.bin')
    print('Loading best FIRST checkpoint', chk_file_path_first)
    checkpoint_first = torch.load(chk_file_path_first, map_location=lambda storage, loc: storage)
    print('This FIRST model was trained for {} epochs'.format(checkpoint_first['epoch']))
    model_first_test_temp.load_state_dict(checkpoint_first['model_first'])
    model_first_test_temp.eval()

    lr_dis = args.learning_rate_dis
    optimizer_dis = optim.AdamW(model_dis_train.parameters(), lr=lr_dis, weight_decay=0.1)
    lr_decay = args.lr_decay

    losses_3d_train_dis = []
    losses_3d_train_pos = []
    losses_3d_pos_train = []
    losses_3d_first_train = []
    losses_3d_dis_train = []
    losses_3d_diff_train = []
    losses_3d_train_eval = []
    losses_3d_valid_pos = []
    losses_3d_valid_first = []
    losses_3d_valid_dis = []
    losses_3d_depth_valid = []

    epoch = 0
    best_epoch_dis = 0
    initial_momentum = 0.1
    final_momentum = 0.001

    # get training data

    train_generator = ChunkedGenerator_Seq(args.batch_size//args.stride, None, out_poses_3d_train, out_poses_2d_train, args.number_of_frames,
                                       pad=pad, causal_shift=causal_shift, shuffle=True, augment=args.data_augmentation,
                                       kps_left=kps_left, kps_right=kps_right, joints_left=joints_left, joints_right=joints_right)
    train_generator_eval = UnchunkedGenerator_Seq(None, out_poses_3d_train, out_poses_2d_train,
                                              pad=pad, causal_shift=causal_shift, augment=False)
    print('INFO: Training on {} frames'.format(train_generator_eval.num_frames()))
    if not args.nolog:
        writer.add_text(args.log+'_'+TIMESTAMP + '/Training Frames', str(train_generator_eval.num_frames()))

    if args.resume:
        epoch = checkpoint_dis['epoch']
        if 'optimizer' in checkpoint_dis and checkpoint_dis['optimizer'] is not None:
            optimizer_dis.load_state_dict(checkpoint_dis['optimizer'])
            train_generator.set_random_state(checkpoint_dis['random_state'])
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
        epoch_loss_3d_train_pos = 0
        epoch_loss_3d_train_dis = 0
        epoch_loss_3d_first_train = 0
        epoch_loss_3d_pos_train = 0
        epoch_loss_3d_dis_train = 0
        epoch_loss_3d_diff_train = 0
        epoch_loss_traj_train = 0
        epoch_loss_2d_train_unlabeled = 0
        N = 0
        N_first = 0
        N_semi = 0
        model_dis_train.train()
        iteration = 0

        num_batches = train_generator.batch_num()

        # Just train 1 time, for quick debug
        quickdebug=args.debug
        for cameras_train, batch_3d, batch_2d in train_generator.next_epoch():

            if iteration % 1000 == 0:
                print("%d/%d"% (iteration, num_batches))

            if cameras_train is not None:
                cameras_train = torch.from_numpy(cameras_train.astype('float32'))
            original_3d = torch.from_numpy(batch_3d.astype('float32')) 
            original_2d = torch.from_numpy(batch_2d.astype('float32')) 

            ##### apply test-time-augmentation (following Videopose3d)
            original_2d_flip = original_2d.clone()
            original_2d_flip[:, :, :, 0] *= -1
            original_2d_flip[:, :, kps_left + kps_right, :] = original_2d_flip[:, :, kps_right + kps_left, :]


            if torch.cuda.is_available():
                original_2d = original_2d.cuda()
                original_3d = original_3d.cuda()
                original_2d_flip = original_2d_flip.cuda()
                
                if cameras_train is not None:
                    cameras_train = cameras_train.cuda()
            original_traj = original_3d[:, :, :1].clone()
            original_3d[:, :, 14] = 0
            displacements_3d = Displacement_3d(original_3d)
            displacements_2d = Displacement_2d(original_2d)

            # predicted 3d keyframe pose
            original_3d_first = original_3d[:, torch.arange(0, original_3d.size(1), interval_keyframe), :, :]

            # Predict 3D displacement
            optimizer_dis.zero_grad()
            original_3d_first_p = original_3d_first[:, 0, 0]
            group_num = receptive_field // interval_displacement # number of displacement group
            original_2d_pose = original_2d.chunk(group_num,dim=1)
            original_2d_pose = torch.cat(original_2d_pose,dim=0) # b*group_num, interval_displacement, 17, 2
            displacements_3d_chunk = displacements_3d.chunk(group_num,dim=1)
            displacements_3d_group = torch.cat(displacements_3d_chunk,dim=0) # b*group_num, interval_displacement, 17, 3
            displacements_3d_group[:,0] = 0   
            displacements_3d_reverse = displacements_3d_group.chunk(group_num,dim=0)
            displacements_3d = torch.cat(displacements_3d_reverse, dim=1)       
            predicted_3d_keyframe = original_3d_first_p.chunk(group_num,dim=1)
            predicted_3d_keyframe = torch.cat(predicted_3d_keyframe,dim=0) # b*group_num, 3, 17, 3
            keyframe_pred = predicted_3d_keyframe[:,0:1]

            predicted_3d_dis_group = model_dis_train(original_2d_pose, displacements_3d_group, keyframe_pred)
            predicted_3d_dis = predicted_3d_dis_group.chunk(group_num,dim=0)
            predicted_3d_dis = torch.cat(predicted_3d_dis,dim=1) # b, f, 17, 3
            loss_3d_dis = mpjpe(predicted_3d_dis, displacements_3d) # MSE loss displacement

            # Predict 3D pose
            gn = interval_displacement // interval_keyframe # number of keyframe in one displacement group
            dis_group = torch.cumsum(predicted_3d_dis_group,dim=1) # b*group_num, interval_displacement, 17, 3
            g_num = receptive_field // interval_keyframe // gn
            keyframe_group = original_3d_first_p.chunk(g_num,dim=1)
            keyframe_group = torch.cat(keyframe_group,dim=0) # b*group_num, 3, 17, 3
            keyframe_group = keyframe_group[:, 0:1]
            predicted_3d_pose_group = keyframe_group + dis_group
            predicted_3d_pose = predicted_3d_pose_group.chunk(group_num,dim=0)
            predicted_3d_pose = torch.cat(predicted_3d_pose,dim=1) # b, f, 17, 3
            # loss_3d_pos = mpjpe(predicted_3d_pose, original_3d) # MSE loss pose

            w_mpjpe = torch.tensor([1.5, 1, 1.5, 4, 4, 1.5, 4, 4, 1, 2.5, 2.5, 1, 2.5, 2.5, 1, 1, 1]).cuda()
            

            loss_3d_pos = weighted_mpjpe(predicted_3d_pose, original_3d, w_mpjpe)
            loss_total_dis = loss_3d_dis
            lambda_dis = 20
            loss_total_pos = lambda_dis * loss_3d_dis + loss_3d_pos 
            loss_total = lambda_dis * loss_3d_dis + loss_3d_pos 
            loss_total.backward()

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
            N_dis = 0
            N_keyframe = 0
            iteration = 0
            if not args.no_eval:
                # Evaluate on test set
                for cam, batch, batch_2d, batch_valid, _ in test_generator.next_epoch():
                    inputs_valid = torch.from_numpy(batch_valid.astype('float32')) #inputs_valid[6151]
                    original_3d = torch.from_numpy(batch.astype('float32')) 
                    original_2d = torch.from_numpy(batch_2d.astype('float32')) 


                    ##### apply test-time-augmentation (following Videopose3d)
                    original_2d_flip = original_2d.clone()
                    original_2d_flip[:, :, :, 0] *= -1
                    original_2d_flip[:, :, kps_left + kps_right, :] = original_2d_flip[:, :, kps_right + kps_left, :]
                    
                    ##### convert size
                    original_3d_p = original_3d
                    original_2d, original_3d, valid_frame_original = eval_data_prepare(receptive_field, original_2d, original_3d_p, inputs_valid) #valid_frame[26,243,1]
                    original_2d_flip, _, _ = eval_data_prepare(receptive_field, original_2d_flip, original_3d_p, inputs_valid)
                    

                    if torch.cuda.is_available():
                        original_2d = original_2d.cuda()
                        original_3d = original_3d.cuda()
                        original_2d_flip = original_2d_flip.cuda()

                    original_3d[:, :, 14] = 0
                    displacements_2d = Displacement_2d(original_2d)
                    displacements_3d = Displacement_3d(original_3d)
                    valid_frame_dis = valid_frame_original


                    bs = 4
                    total_batch = (original_3d.shape[0] + bs - 1) // bs

                    for batch_cnt in range(total_batch):

                        if (batch_cnt + 1) * bs > original_3d.shape[0]:
                            original_2d_single = original_2d[batch_cnt * bs:]
                            original_2d_flip_single = original_2d_flip[batch_cnt * bs:]
                            original_3d_single = original_3d[batch_cnt * bs:]
                            valid_frame_original_single = valid_frame_original[batch_cnt * bs:] #valid_frame_single[4,243,1]
                            displacements_2d_single = displacements_2d[batch_cnt * bs:]
                            displacements_3d_single = displacements_3d[batch_cnt * bs:]
                            valid_frame_dis_single = valid_frame_dis[batch_cnt * bs:]
                        else:
                            original_2d_single = original_2d[batch_cnt * bs:(batch_cnt + 1) * bs]
                            original_2d_flip_single = original_2d_flip[batch_cnt * bs:(batch_cnt + 1) * bs]
                            original_3d_single = original_3d[batch_cnt * bs:(batch_cnt + 1) * bs]
                            valid_frame_original_single = valid_frame_original[batch_cnt * bs:(batch_cnt + 1) * bs]
                            displacements_2d_single = displacements_2d[batch_cnt * bs:(batch_cnt + 1) * bs]
                            displacements_3d_single = displacements_3d[batch_cnt * bs:(batch_cnt + 1) * bs]
                            valid_frame_dis_single = valid_frame_dis[batch_cnt * bs:(batch_cnt + 1) * bs]

                        #  predicted 3d keyframe
                        original_3d_first_single = original_3d_single[:, torch.arange(0, original_3d_single.size(1), interval_keyframe), :, :]
                        valid_keyframe_original_single = valid_frame_original_single[:, torch.arange(0, original_3d_single.size(1), interval_keyframe)]

                        b, f, n, c = original_2d_single.shape
                        zero_frame = original_2d_single[:, 0:1, :, :]
                        zero_frame = zero_frame.repeat(1, interval_keyframe//2, 1, 1)
                        original_2d_zero_single = torch.cat((zero_frame, original_2d_single), dim=1)
                        original_2d_zero_single = original_2d_zero_single[:, :-interval_keyframe//2 + 1, :, :]
                        original_2d_groups_single = original_2d_zero_single.chunk(original_3d_first_single.size(1), dim=1)
                        original_2d_first_single = torch.stack(original_2d_groups_single, dim=1)
                        original_2d_first_single = rearrange(original_2d_first_single, 'b f g n c  -> b f n (g c)', )
                        zero_frame_flip = original_2d_flip_single[:, 0:1, :, :]
                        zero_frame_flip = zero_frame_flip.repeat(1, interval_keyframe//2, 1, 1)
                        original_2d_zero_flip_single = torch.cat((zero_frame_flip, original_2d_flip_single), dim=1)
                        original_2d_zero_flip_single = original_2d_zero_flip_single[:, :-interval_keyframe//2 + 1, :, :]
                        original_2d_groups_flip_single = original_2d_zero_flip_single.chunk(original_3d_first_single.size(1), dim=1)
                        original_2d_first_flip_single = torch.stack(original_2d_groups_flip_single, dim=1)
                        original_2d_first_flip_single = rearrange(original_2d_first_flip_single, 'b f g n c  -> b f n (g c)', )
                        predicted_3d_first_single = model_first_test_temp(original_2d_first_single, original_3d_first_single,
                                                                          input_2d_flip=original_2d_first_flip_single)  # b, t, h, f, j, c
                        predicted_3d_first_single[:, :, :, :, 14] = 0

                        # Predict 3D displacement
                        group_num = receptive_field // interval_displacement
                        keyframe_pred = torch.squeeze(predicted_3d_first_single,dim=1) # b, h, f/interval_keyframe, 17, 3
                        keyframe_pred = keyframe_pred.chunk(group_num,dim=2)
                        keyframe_pred = torch.cat(keyframe_pred,dim=0)
                        keyframe_pred = keyframe_pred[:,:,0:1]
                        keyframe_pred_flip = keyframe_pred.clone()
                        keyframe_pred_flip[:, :, :, :, 0] *= -1
                        keyframe_pred_flip[:, :, :, kps_left + kps_right, :] = keyframe_pred_flip[:, :, :, kps_right + kps_left, :]
                    
                        displacements_3d_chunk = displacements_3d_single.chunk(group_num,dim=1)
                        displacements_3d_group = torch.cat(displacements_3d_chunk,dim=0) # b*group_num, interval_displacement, 17, 3
                        displacements_3d_group[:,0] = 0
                        displacements_3d_reverse = displacements_3d_group.chunk(group_num,dim=0)
                        displacements_3d_single = torch.cat(displacements_3d_reverse, dim=1)
                        original_2d_pose = original_2d_single.chunk(group_num,dim=1)
                        original_2d_pose = torch.cat(original_2d_pose,dim=0) # b*group_num, interval_displacement, 17, 2
                        original_2d_pose_flip = original_2d_flip_single.chunk(group_num,dim=1)
                        original_2d_pose_flip = torch.cat(original_2d_pose_flip,dim=0) # b*group_num, interval_displacement, 17, 2
                        predicted_3d_dis_group = model_dis_test_temp(original_2d_pose, displacements_3d_group, keyframe_pred, 
                                                                    input_2d_flip=original_2d_pose_flip, first_flip=keyframe_pred_flip)
                        predicted_3d_dis_group[:, :, :, :, 14] = 0
                        predicted_3d_dis_single = predicted_3d_dis_group.chunk(group_num,dim=0)
                        predicted_3d_dis_single = torch.cat(predicted_3d_dis_single,dim=3) # b, f, 17, 3

                        # Predict 3D pose
                        gn = interval_displacement // interval_keyframe
                        dis_group = predicted_3d_dis_group.chunk(gn,dim=3)
                        dis_group = torch.cat(dis_group,dim=0)
                        dis_group[:,:,:,0] = 0
                        dis_group = torch.cumsum(dis_group,dim=3)
                        g_num = receptive_field // interval_keyframe //gn
                        keyframe_group = predicted_3d_first_single.chunk(g_num,dim=3)
                        keyframe_group = torch.cat(keyframe_group,dim=0)
                        keyframe_group = keyframe_group.chunk(gn,dim=3)
                        keyframe_group = torch.cat(keyframe_group,dim=0)
                        predicted_3d_pose_group = keyframe_group + dis_group
                        predicted_3d_pose = predicted_3d_pose_group.chunk(gn,dim=0)
                        predicted_3d_pose = torch.cat(predicted_3d_pose,dim=3)
                        predicted_3d_pose = predicted_3d_pose.chunk(group_num,dim=0)
                        predicted_3d_pose_single = torch.cat(predicted_3d_pose,dim=3)
                        predicted_3d_pose_single[:, :, :, :, 14] = 0
                        
                        error_first = mpjpe_diffusion_3dhp(predicted_3d_first_single, original_3d_first_single, valid_keyframe_original_single.type(torch.bool))
                        error_dis = mpjpe_diffusion_3dhp(predicted_3d_dis_single,displacements_3d_single, valid_frame_original_single.type(torch.bool))
                        error_pos = mpjpe_diffusion_3dhp(predicted_3d_pose_single,original_3d_single, valid_frame_original_single.type(torch.bool))

                        if iteration == 0:
                            epoch_loss_3d_valid_first = original_3d_first_single.shape[0] * original_3d_first_single.shape[1] * error_first.clone()
                            epoch_loss_3d_valid_dis = original_3d_single.shape[0] * original_3d_single.shape[1] * error_dis.clone()
                            epoch_loss_3d_valid_pos = original_3d_single.shape[0] * original_3d_single.shape[1] * error_pos.clone()
                            N_dis += original_3d_single.shape[0] * original_3d_single.shape[1]
                            N_keyframe += original_3d_first_single.shape[0] * original_3d_first_single.shape[1]                                                   

                        else:
                            if not math.isnan(error_first):
                                epoch_loss_3d_valid_first += original_3d_first_single.shape[0] * original_3d_first_single.shape[1] * error_first.clone()
                                N_keyframe += original_3d_first_single.shape[0] * original_3d_first_single.shape[1]
                               
                            if not math.isnan(error_dis):
                                epoch_loss_3d_valid_dis += original_3d_single.shape[0] * original_3d_single.shape[1] * error_dis.clone()
                                epoch_loss_3d_valid_pos += original_3d_single.shape[0] * original_3d_single.shape[1] * error_pos.clone()
                                N_dis += original_3d_single.shape[0] * original_3d_single.shape[1]
                            
                        N += original_3d_single.shape[0] * original_3d_single.shape[1]


                        iteration += 1

                        if quickdebug:
                            if N == original_3d_single.shape[0] * original_3d_single.shape[1]:
                                break

                    if quickdebug:
                        if N == original_3d_single.shape[0] * original_3d_single.shape[1]:
                            break

                losses_3d_valid_first.append(epoch_loss_3d_valid_first / N_keyframe)
                losses_3d_valid_dis.append(epoch_loss_3d_valid_dis / N)
                losses_3d_valid_pos.append(epoch_loss_3d_valid_pos / N)


        elapsed = (time() - start_time) / 60

        if args.no_eval:
            log_path_first = os.path.join(args.checkpoint_first, 'training_log_first.txt')
            f_first = open(log_path_first, mode='a')
            f_first.write('[%d] time %.2f 3d_diff_train %f\n' % (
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

        else:
            log_path_first = os.path.join(args.checkpoint_first, 'training_log_first.txt')
            f_first = open(log_path_first, mode='a')
            f_first.write('[%d] time %.2f 3d_first_valid %f\n' % (
                epoch + 1,
                elapsed,
                losses_3d_valid_first[-1][0] 
            ))
            f_first.close()

            log_path_dis = os.path.join(args.checkpoint_dis, 'training_log_dis.txt')
            f_dis = open(log_path_dis, mode='a')
            f_dis.write('[%d] time %.2f lr_dis %f 3d_train %f 3d_dis_train %f 3d_dis_valid %f\n' % (
                epoch + 1,
                elapsed,
                lr_dis,
                losses_3d_train_dis[-1],
                losses_3d_dis_train[-1],
                losses_3d_valid_dis[-1][0]
            ))
            f_dis.close()

            log_path_pose = os.path.join(args.checkpoint_dis, 'training_log_pos.txt')
            f_pos = open(log_path_pose, mode='a')
            f_pos.write('[%d] time %.2f lr_dis %f 3d_train %f 3d_pos_train %f 3d_pos_valid %f\n' % (
                epoch + 1,
                elapsed,
                lr_dis,
                losses_3d_train_pos[-1],
                losses_3d_pos_train[-1],
                losses_3d_valid_pos[-1][0]
            ))
            f_pos.close()
            
            if not args.nolog:
                #writer.add_scalar("Loss/3d training eval loss", losses_3d_train_eval[-1] * 1000, epoch+1)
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
                'random_state': train_generator.random_state(),
                'optimizer': optimizer_dis.state_dict(),
                'model_dis': model_dis_train.state_dict(),
            }, chk_path_dis)

        #### save best checkpoint
        best_chk_path_pose = os.path.join(args.checkpoint_dis, 'best_epoch.bin')
        if losses_3d_valid_pos[-1][0] * 1000 < min_loss_pos:
            min_loss_pos = losses_3d_valid_pos[-1] * 1000
            best_epoch_pos = epoch
            print("save best pose checkpoint")
            torch.save({
                'epoch': epoch,
                'lr_dis': lr_dis,
                'random_state': train_generator.random_state(),
                'optimizer': optimizer_dis.state_dict(),
                'model_dis': model_dis_train.state_dict(),
            }, best_chk_path_pose)
            f_pos = open(log_path_pose, mode='a')
            f_pos.write('best epoch\n')
            f_pos.close()

      
# Training end

# Evaluate
def evaluate(test_generator, action=None, return_predictions=False, use_trajectory_model=False, newmodel=None):
    epoch_loss_3d_pos = torch.zeros(args.sampling_timesteps).cuda()
    epoch_loss_3d_pos_mean = torch.zeros(args.sampling_timesteps).cuda()
    epoch_loss_3d_dis = torch.zeros(args.sampling_timesteps).cuda()
    epoch_loss_3d_dis_mean = torch.zeros(args.sampling_timesteps).cuda()
    epoch_loss_3d_keyframe = torch.zeros(args.sampling_timesteps).cuda()
    epoch_loss_3d_keyframe_mean = torch.zeros(args.sampling_timesteps).cuda()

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
        # else:
            # model_traj.eval()
        N = 0
        N_keyframe = 0
        iteration = 0
        # data_inference_all = {}
        data_inference_mean_pos = {}
        data_inference_h_min_pos = {}
        data_inference_joint_min_pos = {}
        data_inference_reproj_min_pos = {}
        data_inference_mean_keyframe = {}
        data_inference_h_min_keyframe = {}
        data_inference_joint_min_keyframe = {}
        data_inference_reproj_min_keyframe = {}
        data_inference_mean_dis = {}
        data_inference_h_min_dis = {}
        data_inference_joint_min_dis = {}
        data_inference_reproj_min_dis = {}

        cam_1 = torch.tensor([7.32506, 7.32506, -0.0322884, 0.0929296, 0, 0, 0, 0, 0])
        cam_data_1 = [2048, 2048, 10, 10] #width, height, sensorSize_x, sensorSize_y
        cam_2 = torch.tensor([8.770747185, 8.770747185, -0.104908645, 0.104899704, 0, 0, 0, 0, 0])
        cam_data_2 = [1920, 1080, 10, 5.625]  # width, height, sensorSize_x, sensorSize_y
        cam_1 = cam_mm_to_pix(cam_1, cam_data_1)
        cam_2 = cam_mm_to_pix(cam_2, cam_data_2)
        #cam_2 = torch.tensor([8.770747185, 8.770747185, -0.104908645, 0.104899704, -0.276859611, 0.131125256, -0.000360494, -0.001149441, -0.049318332])
        #cam_2 = torch.tensor([8.770747185, 8.770747185, -0.104908645, 0.104899704, -0.276859611, 0.131125256, -0.049318332, -0.000360494, -0.001149441])

        #num_batches = test_generator.batch_num()
        quickdebug=args.debug
        for _, batch, batch_2d, batch_valid, keys in test_generator.next_epoch():
            # if keys != "TS5":
            #     continue
            original_3d = torch.from_numpy(batch.astype('float32')) 
            original_2d = torch.from_numpy(batch_2d.astype('float32')) 
            batch_2d = Displacement_2d(batch_2d) 
            batch_3d = Displacement_3d(batch) 
            displacements_3d = torch.from_numpy(batch_3d.astype('float32'))
            displacements_2d = torch.from_numpy(batch_2d.astype('float32'))
            inputs_valid = torch.from_numpy(batch_valid.astype('float32'))

            _, f_sz, j_sz, c_sz = original_3d.shape
            # data_inference_all[keys] = np.zeros((args.sampling_timesteps, args.num_proposals, f_sz, j_sz, c_sz))
            data_inference_mean_pos[keys] = np.zeros((args.sampling_timesteps, f_sz, j_sz, c_sz))
            data_inference_h_min_pos[keys] = np.zeros((args.sampling_timesteps, f_sz, j_sz, c_sz))
            data_inference_joint_min_pos[keys] = np.zeros((args.sampling_timesteps, f_sz, j_sz, c_sz))
            data_inference_reproj_min_pos[keys] = np.zeros((args.sampling_timesteps, f_sz, j_sz, c_sz))
            f_sz_keyframe = f_sz // interval_keyframe
            data_inference_mean_keyframe[keys] = np.zeros((args.sampling_timesteps, f_sz_keyframe, j_sz, c_sz))
            data_inference_h_min_keyframe[keys] = np.zeros((args.sampling_timesteps, f_sz_keyframe, j_sz, c_sz))
            data_inference_joint_min_keyframe[keys] = np.zeros((args.sampling_timesteps, f_sz_keyframe, j_sz, c_sz))
            data_inference_reproj_min_keyframe[keys] = np.zeros((args.sampling_timesteps, f_sz_keyframe, j_sz, c_sz))
            data_inference_mean_dis[keys] = np.zeros((args.sampling_timesteps, f_sz, j_sz, c_sz))
            data_inference_h_min_dis[keys] = np.zeros((args.sampling_timesteps, f_sz, j_sz, c_sz))
            data_inference_joint_min_dis[keys] = np.zeros((args.sampling_timesteps, f_sz, j_sz, c_sz))
            data_inference_reproj_min_dis[keys] = np.zeros((args.sampling_timesteps, f_sz, j_sz, c_sz))
            

            print(keys)

            ##### apply test-time-augmentation (following Videopose3d)
            original_2d_flip = original_2d.clone()
            original_2d_flip [:, :, :, 0] *= -1
            original_2d_flip[:, :, kps_left + kps_right,:] = original_2d_flip[:, :, kps_right + kps_left,:]

            ##### convert size
            original_3d_p = original_3d
            displacements_3d_p = displacements_3d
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
                displacements_2d, displacements_3d = eval_data_prepare_pf(81, displacements_2d, displacements_3d_p)
            else:
                original_2d, original_3d, valid_frame_original = eval_data_prepare(receptive_field, original_2d, original_3d_p, inputs_valid)
                original_2d_flip, _, _ = eval_data_prepare(receptive_field, original_2d_flip, original_3d_p, inputs_valid)
                displacements_2d, displacements_3d, valid_frame_dis = eval_data_prepare(receptive_field, displacements_2d, displacements_3d_p, inputs_valid)

            if torch.cuda.is_available():
                original_2d = original_2d.cuda()
                original_2d_flip = original_2d_flip.cuda()
                original_3d = original_3d.cuda()
                displacements_2d = displacements_2d.cuda()
                displacements_3d = displacements_3d.cuda()


            bs = 2
            total_batch = (original_3d.shape[0] + bs - 1) // bs

            for batch_cnt in range(total_batch):

                if (batch_cnt + 1) * bs > original_3d.shape[0]:
                    original_2d_single = original_2d[batch_cnt * bs:]
                    original_2d_flip_single = original_2d_flip[batch_cnt * bs:]
                    original_3d_single = original_3d[batch_cnt * bs:]
                    valid_frame_single = valid_frame_original[batch_cnt * bs:]
                    valid_frame_dis_single = valid_frame_dis[batch_cnt * bs:]
                    displacements_2d_single = displacements_2d[batch_cnt * bs:]
                    displacements_3d_single = displacements_3d[batch_cnt * bs:]
                else:
                    original_2d_single = original_2d[batch_cnt * bs:(batch_cnt+1) * bs]
                    original_2d_flip_single = original_2d_flip[batch_cnt * bs:(batch_cnt+1) * bs]
                    original_3d_single = original_3d[batch_cnt * bs:(batch_cnt+1) * bs]
                    valid_frame_single = valid_frame_original[batch_cnt * bs:(batch_cnt + 1) * bs]
                    valid_frame_dis_single = valid_frame_dis[batch_cnt * bs:(batch_cnt + 1) * bs]
                    displacements_2d_single = displacements_2d[batch_cnt * bs:(batch_cnt+1) * bs]
                    displacements_3d_single = displacements_3d[batch_cnt * bs:(batch_cnt+1) * bs]

                traj_original = original_3d_single[:, :, 14:15].clone()
                traj_keyframe = traj_original[:, torch.arange(0, traj_original.size(1), interval_keyframe), :, :]
                original_3d_single[:, :, 14] = 0
                traj_displacement = displacements_3d_single[:, :, 14:15].clone()
                original_3d_single[:, :, 14] = 0
                # predict 3d ketframe
                # original_first_traj_single = original_traj_single[:, torch.arange(0, original_3d_single.size(1), interval_keyframe), :, :]
                original_2d_first_error = original_2d_single[:, torch.arange(0, original_2d_single.size(1), interval_keyframe), :, :]
                original_3d_single_keyframe = original_3d_single[:, torch.arange(0, original_3d_single.size(1), interval_keyframe), :, :]
                
                original_2d_groups = original_2d_single.chunk(original_3d_single_keyframe.size(1), dim=1)
                original_2d_single_keyframe = torch.stack(original_2d_groups, dim=1)
                original_2d_single_keyframe = rearrange(original_2d_single_keyframe, 'b f g n c  -> b f n (g c) ')
                # original_2d_single_keyframe = rearrange(original_2d_single_keyframe, 'b f g n c  -> b f n (g c)' )

                original_2d_flip_groups = original_2d_flip_single.chunk(original_3d_single_keyframe.size(1), dim=1)
                original_2d_flip_single_keyframe = torch.stack(original_2d_flip_groups, dim=1)
                original_2d_flip_single_keyframe = rearrange(original_2d_flip_single_keyframe, 'b f g n c  -> b f n (g c)')

                # original_2d_single_keyframe = original_2d_single[:, torch.arange(0, original_2d_single.size(1), interval_keyframe), :, :]
                # original_3d_single_keyframe = original_3d_single[:, torch.arange(0, original_3d_single.size(1), interval_keyframe), :, :]
                # original_2d_flip_single_keyframe = original_2d_flip_single[:, torch.arange(0, original_2d_flip_single.size(1), interval_keyframe), :, :]
                predicted_3d_keyframe_single = model_eval(original_2d_single_keyframe, original_3d_single_keyframe, input_2d_flip=original_2d_flip_single_keyframe) #b, t, h, f, j, c
                predicted_3d_keyframe_single[:, :, :, :, 14] = 0
                valid_frame_keyframe_single = valid_frame_single[:, torch.arange(0, valid_frame_single.size(1), interval_keyframe), :]

                # predict 3d displacement
                _, steps, _, _, _, _ = predicted_3d_keyframe_single.shape
                predicted_3d_keyframe_single_t = predicted_3d_keyframe_single[:, steps-2:steps-1, :, :, :, :] #
                predicted_3d_keyframe_single_t = torch.squeeze(predicted_3d_keyframe_single_t, dim=1) # 
                predicted_3d_keyframe_single_t_flip = predicted_3d_keyframe_single_t.clone() # 
                predicted_3d_keyframe_single_t_flip[:, :, :, :, 0] *= -1
                predicted_3d_keyframe_single_t_flip[:, :, :, kps_left + kps_right, :] = predicted_3d_keyframe_single_t_flip[:, :, :, kps_right + kps_left, :]
                
                num_groups = receptive_field // interval_displacement
                key_interval = interval_displacement // interval_keyframe
                b, w, h, _, _, _ = predicted_3d_keyframe_single.shape
                _, f, _, _ = displacements_3d_single.shape
                predicted_3d_dis_single = torch.zeros(b,w,h,f,17,3)
                predicted_3d_dis_single = predicted_3d_dis_single.cuda()
                predicted_3d_pos_single = torch.zeros(b,w,h,f,17,3)
                predicted_3d_pos_single = predicted_3d_pos_single.cuda()
                for group_idx in range(num_groups):
                    start_idx = group_idx * interval_displacement
                    end_idx = start_idx + interval_displacement
                    key_idx = group_idx * key_interval
                    original_2d_group = original_2d_single[:, start_idx:end_idx, :, :]
                    original_2d_group_flip = original_2d_flip_single[:, start_idx:end_idx, :, :]
                    displacements_3d_single[:, start_idx:start_idx+1, :, :] = 0
                    displacements_3d_group = displacements_3d_single[:, start_idx:end_idx, :, :]
                    predicted_first_group = predicted_3d_keyframe_single_t[:, :, key_idx:key_idx+1, :, :]
                    predicted_first_group_flip = predicted_3d_keyframe_single_t_flip[:, :, key_idx:key_idx+1, :, :]
                    predicted_3d_dis_group = model_eval_dis(original_2d_group, displacements_3d_group, predicted_first_group, 
                                                            input_2d_flip=original_2d_group_flip, first_flip=predicted_first_group_flip)
                    predicted_3d_dis_group[:, :, :, :, 14] = 0
                    predicted_3d_dis_group[:, :, :, 0:1, :, :] = 0
                    predicted_3d_dis_group = scale_displacement(predicted_3d_dis_group, interval_keyframe)
                    predicted_3d_dis_single[:, :, :, start_idx:end_idx, :, :] = predicted_3d_dis_group
                    # pose
                    first_group = predicted_3d_keyframe_single[:, :, :, key_idx:key_idx+1, :, :]
                    dis_cum = torch.cumsum(predicted_3d_dis_group, dim=3)
                    predicted_3d_pos_single[:, :, :, start_idx:end_idx, :, :] = first_group + dis_cum
                predicted_3d_pos_single[:, :, :, :, 14] = 0


                # P-Agg key_idx = interval_displacement // interval_keyframe
                mean_keyframe = torch.mean(predicted_3d_keyframe_single, dim=2, keepdim=False)
                mean_pos = torch.mean(predicted_3d_pos_single, dim=2, keepdim=False)
                mean_dis = torch.mean(predicted_3d_dis_single, dim=2, keepdim=False)
                # P-Best
                b,t,h,f_keyframe,_,_ = predicted_3d_keyframe_single.shape #b, t, h, f, n, c
                f = f_keyframe * interval_keyframe
                target_keyframe = original_3d_single_keyframe.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                errors_keyframe = torch.norm(predicted_3d_keyframe_single - target_keyframe, dim=len(target_keyframe.shape) - 1)
                target_dis = displacements_3d_single.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                errors_dis = torch.norm(predicted_3d_dis_single - target_dis, dim=len(target_dis.shape) - 1)
                target_pos = original_3d_single.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                errors_pos = torch.norm(predicted_3d_pos_single - target_pos, dim=len(target_pos.shape) - 1)
                from einops import rearrange
                # errors = rearrange(errors, 't b h f n  -> t h b f n', ).reshape(t, h, -1)
                errors_h_keyframe = rearrange(errors_keyframe, 'b t h f n  -> t h b f n', ).reshape(t, h, -1)
                errors_h_keyframe = torch.mean(errors_h_keyframe, dim=-1, keepdim=True)
                h_min_indices_keyframe = torch.min(errors_h_keyframe, dim=1, keepdim=True).indices #t,1,1
                h_min_indices_keyframe = h_min_indices_keyframe.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).repeat(b, 1, 1, f_keyframe, j_sz, c_sz)
                h_min_keyframe = torch.gather(predicted_3d_keyframe_single, 2, h_min_indices_keyframe).squeeze(2)
                errors_h_pos = rearrange(errors_pos, 'b t h f n  -> t h b f n', ).reshape(t, h, -1)
                errors_h_pos = torch.mean(errors_h_pos, dim=-1, keepdim=True)
                h_min_indices_pos = torch.min(errors_h_pos, dim=1, keepdim=True).indices #t,1,1
                h_min_indices_pos = h_min_indices_pos.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).repeat(b, 1, 1, f, j_sz, c_sz)
                h_min_pos = torch.gather(predicted_3d_pos_single, 2, h_min_indices_pos).squeeze(2)
                errors_h_dis = rearrange(errors_dis, 'b t h f n  -> t h b f n', ).reshape(t, h, -1)
                errors_h_dis = torch.mean(errors_h_dis, dim=-1, keepdim=True)
                h_min_indices_dis = torch.min(errors_h_dis, dim=1, keepdim=True).indices #t,1,1
                h_min_indices_dis = h_min_indices_dis.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).repeat(b, 1, 1, f, j_sz, c_sz)
                h_min_dis = torch.gather(predicted_3d_dis_single, 2, h_min_indices_dis).squeeze(2)

                # J-Best
                joint_min_indices_keyframe = torch.min(errors_keyframe, dim=2, keepdim=True).indices  # b, t, 1, f, n
                joint_min_indices_keyframe = joint_min_indices_keyframe.unsqueeze(-1).repeat(1, 1, 1, 1, 1, c_sz)
                joint_min_keyframe = torch.gather(predicted_3d_keyframe_single, 2, joint_min_indices_keyframe).squeeze(2)
                joint_min_indices_pos = torch.min(errors_pos, dim=2, keepdim=True).indices  # b, t, 1, f, n
                joint_min_indices_pos = joint_min_indices_pos.unsqueeze(-1).repeat(1, 1, 1, 1, 1, c_sz)
                joint_min_pos = torch.gather(predicted_3d_pos_single, 2, joint_min_indices_pos).squeeze(2)
                joint_min_indices_dis = torch.min(errors_dis, dim=2, keepdim=True).indices  # b, t, 1, f, n
                joint_min_indices_dis = joint_min_indices_dis.unsqueeze(-1).repeat(1, 1, 1, 1, 1, c_sz)
                joint_min_dis = torch.gather(predicted_3d_dis_single, 2, joint_min_indices_dis).squeeze(2)

                # J-Agg
                inputs_traj_single_all_keyframe = traj_keyframe.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                predicted_3d_keyframe_abs_single = predicted_3d_keyframe_single + inputs_traj_single_all_keyframe
                predicted_3d_keyframe_abs_single = predicted_3d_keyframe_abs_single.reshape(b * t * h * f_keyframe, j_sz, c_sz)
                inputs_traj_single_all_pos = traj_original.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                predicted_3d_pos_abs_single = predicted_3d_pos_single + inputs_traj_single_all_pos
                predicted_3d_pos_abs_single = predicted_3d_pos_abs_single.reshape(b * t * h * f_pos, j_sz, c_sz)
                inputs_traj_single_all_dis = traj_displacement.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                predicted_3d_dis_abs_single = predicted_3d_dis_single + inputs_traj_single_all_dis
                predicted_3d_dis_abs_single = predicted_3d_dis_abs_single.reshape(b * t * h * f_dis, j_sz, c_sz)
                if keys == "TS5" or keys == "TS6":
                    cam = cam_2.clone()
                    cam_data = cam_data_2.copy()
                    reproject_func = project_to_2d
                else:
                    cam = cam_1.clone()
                    cam_data = cam_data_1.copy()
                    reproject_func = project_to_2d_linear

                # J-Agg: all hypotheses reprojection
                cam_single_all_keyframe = cam.unsqueeze(0).repeat(b * t * h * f_keyframe, 1).cuda()
                reproj_2d_keyframe = reproject_func(predicted_3d_keyframe_abs_single, cam_single_all_keyframe)
                reproj_2d_keyframe = reproj_2d_keyframe.reshape(b, t, h, f_keyframe, j_sz, 2)
                #reproj_2d[..., :2] = torch.from_numpy(normalize_screen_coordinates(reproj_2d[..., :2].cpu().numpy(), w=cam_data[0],h=cam_data[1])).cuda()
                cam_single_all_pos = cam.unsqueeze(0).repeat(b * t * h * f, 1).cuda()
                reproj_2d_pos = reproject_func(predicted_3d_pos_abs_single, cam_single_all_pos)
                reproj_2d_pos = reproj_2d_pos.reshape(b, t, h, f, j_sz, 2)
                cam_single_all_dis = cam.unsqueeze(0).repeat(b * t * h * f, 1).cuda()
                reproj_2d_dis = reproject_func(predicted_3d_dis_abs_single, cam_single_all_dis)
                reproj_2d_dis = reproj_2d_dis.reshape(b, t, h, f, j_sz, 2)

                # J-Agg: gt reprojection
                cam_single_gt_keyframe = cam.unsqueeze(0).repeat(b * f_keyframe, 1).cuda()
                input_3d_reproj_keyframe = original_3d_single_keyframe + traj_keyframe
                input_3d_reproj_keyframe = input_3d_reproj_keyframe.reshape(b * f_keyframe, 17, 3)
                reproj_2d_gt_keyframe = reproject_func(input_3d_reproj_keyframe, cam_single_gt_keyframe)
                reproj_2d_gt_keyframe = reproj_2d_gt_keyframe.reshape(b, f_keyframe, 17, 2)
                cam_single_gt_pos = cam.unsqueeze(0).repeat(b * f, 1).cuda()
                input_3d_reproj_pos = original_3d_single + traj_original
                input_3d_reproj_pos = input_3d_reproj_pos.reshape(b * f, 17, 3)
                reproj_2d_gt_pos = reproject_func(input_3d_reproj_pos, cam_single_gt_pos)
                reproj_2d_gt_pos = reproj_2d_gt_pos.reshape(b, f, 17, 2)
                cam_single_gt_dis = cam.unsqueeze(0).repeat(b * f, 1).cuda()
                input_3d_reproj_dis = displacements_3d_single + traj_displacement
                input_3d_reproj_dis = input_3d_reproj_dis.reshape(b * f, 17, 3)
                reproj_2d_gt_dis = reproject_func(input_3d_reproj_dis, cam_single_gt_dis)
                reproj_2d_gt_dis = reproj_2d_gt_dis.reshape(b, f, 17, 2)

                target_2d_keyframe = torch.from_numpy(image_coordinates(original_2d_single_keyframe[..., :2].cpu().numpy(), w=cam_data[0], h=cam_data[1])).cuda()
                target_2d_keyframe = target_2d_keyframe.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                errors_2d_keyframe = torch.norm(reproj_2d_keyframe - target_2d_keyframe, dim=len(target_2d_keyframe.shape) - 1) # b, t, h, f, n
                reproj_min_indices_keyframe = torch.min(errors_2d_keyframe, dim=2, keepdim=True).indices  # b,t,1,f,n
                reproj_min_indices_keyframe = reproj_min_indices_keyframe.unsqueeze(-1).repeat(1, 1, 1, 1, 1, c_sz)
                reproj_min_keyframe = torch.gather(predicted_3d_keyframe_single, 2, reproj_min_indices_keyframe).squeeze(2)
                target_2d_pos = torch.from_numpy(image_coordinates(original_2d_single[..., :2].cpu().numpy(), w=cam_data[0], h=cam_data[1])).cuda()
                target_2d_pos = target_2d_pos.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                errors_2d_pos = torch.norm(reproj_2d_pos - target_2d_pos, dim=len(target_2d_pos.shape) - 1) # b, t, h, f, n
                reproj_min_indices_pos = torch.min(errors_2d_pos, dim=2, keepdim=True).indices  # b,t,1,f,n
                reproj_min_indices_pos = reproj_min_indices_pos.unsqueeze(-1).repeat(1, 1, 1, 1, 1, c_sz)
                reproj_min_pos = torch.gather(predicted_3d_pos_single, 2, reproj_min_indices_pos).squeeze(2)
                target_2d_dis = torch.from_numpy(image_coordinates(displacements_2d_single[..., :2].cpu().numpy(), w=cam_data[0], h=cam_data[1])).cuda()
                target_2d_dis = target_2d_dis.unsqueeze(1).unsqueeze(1).repeat(1, t, h, 1, 1, 1)
                errors_2d_dis = torch.norm(reproj_2d_dis - target_2d_dis, dim=len(target_2d_dis.shape) - 1) # b, t, h, f, n
                reproj_min_indices_dis = torch.min(errors_2d_dis, dim=2, keepdim=True).indices  # b,t,1,f,n
                reproj_min_indices_dis = reproj_min_indices_dis.unsqueeze(-1).repeat(1, 1, 1, 1, 1, c_sz)
                reproj_min_dis = torch.gather(predicted_3d_dis_single, 2, reproj_min_indices_dis).squeeze(2)

                if batch_cnt == 0:
                    all_3d_keyframe_pred = predicted_3d_keyframe_single.cpu().numpy()
                    mean_3d_keyframe_pred = mean_keyframe.cpu().numpy()
                    h_min_3d_keyframe_pred = h_min_keyframe.cpu().numpy()
                    joint_min_3d_keyframe_pred = joint_min_keyframe.cpu().numpy()
                    reproj_min_3d_keyframe_pred = reproj_min_keyframe.cpu().numpy()
                    all_3d_pos_pred = predicted_3d_pos_single.cpu().numpy()
                    mean_3d_pos_pred = mean_pos.cpu().numpy()
                    h_min_3d_pos_pred = h_min_pos.cpu().numpy()
                    joint_min_3d_pos_pred = joint_min_pos.cpu().numpy()
                    reproj_min_3d_pos_pred = reproj_min_pos.cpu().numpy()
                    all_3d_dis_pred = predicted_3d_dis_single.cpu().numpy()
                    mean_3d_dis_pred = mean_dis.cpu().numpy()
                    h_min_3d_dis_pred = h_min_dis.cpu().numpy()
                    joint_min_3d_dis_pred = joint_min_dis.cpu().numpy()
                    reproj_min_3d_dis_pred = reproj_min_dis.cpu().numpy()
                else:
                    all_3d_keyframe_pred = np.concatenate((all_3d_keyframe_pred, predicted_3d_keyframe_single.cpu().numpy()), axis=0)
                    mean_3d_keyframe_pred = np.concatenate((mean_3d_keyframe_pred, mean_keyframe.cpu().numpy()), axis=0)
                    h_min_3d_keyframe_pred = np.concatenate((h_min_3d_keyframe_pred, h_min_keyframe.cpu().numpy()), axis=0)
                    joint_min_3d_keyframe_pred = np.concatenate((joint_min_3d_keyframe_pred, joint_min_keyframe.cpu().numpy()), axis=0)
                    reproj_min_3d_keyframe_pred = np.concatenate((reproj_min_3d_keyframe_pred, reproj_min_keyframe.cpu().numpy()), axis=0)
                    all_3d_pos_pred = np.concatenate((all_3d_pos_pred, predicted_3d_pos_single.cpu().numpy()), axis=0)
                    mean_3d_pos_pred = np.concatenate((mean_3d_pos_pred, mean_pos.cpu().numpy()), axis=0)
                    h_min_3d_pos_pred = np.concatenate((h_min_3d_pos_pred, h_min_pos.cpu().numpy()), axis=0)
                    joint_min_3d_pos_pred = np.concatenate((joint_min_3d_pos_pred, joint_min_pos.cpu().numpy()), axis=0)
                    reproj_min_3d_pos_pred = np.concatenate((reproj_min_3d_pos_pred, reproj_min_pos.cpu().numpy()), axis=0)
                    all_3d_dis_pred = np.concatenate((all_3d_dis_pred, predicted_3d_dis_single.cpu().numpy()), axis=0)
                    mean_3d_dis_pred = np.concatenate((mean_3d_dis_pred, mean_dis.cpu().numpy()), axis=0)
                    h_min_3d_dis_pred = np.concatenate((h_min_3d_dis_pred, h_min_dis.cpu().numpy()), axis=0)
                    joint_min_3d_dis_pred = np.concatenate((joint_min_3d_dis_pred, joint_min_dis.cpu().numpy()), axis=0)
                    reproj_min_3d_dis_pred = np.concatenate((reproj_min_3d_dis_pred, reproj_min_dis.cpu().numpy()), axis=0)

                # predicted_3d_pos = torch.mean(torch.cat((predicted_3d_pos, predicted_3d_pos_flip), dim=1), dim=1, keepdim=True)

                if return_predictions:
                    return predicted_3d_pos_single.squeeze().cpu().numpy()

                #error = mpjpe(predicted_3d_pos, inputs_3d)

                error_keyframe = mpjpe_diffusion_3dhp(predicted_3d_keyframe_single, original_3d_single_keyframe, valid_frame_keyframe_single.type(torch.bool))
                error_mean_keyframe = mpjpe_diffusion_3dhp(predicted_3d_keyframe_single, original_3d_single_keyframe, valid_frame_keyframe_single.type(torch.bool), mean_pos=True)
                epoch_loss_3d_keyframe += original_3d_single_keyframe.shape[0] * original_3d_single_keyframe.shape[1] * error_keyframe.clone()
                epoch_loss_3d_keyframe_mean += original_3d_single_keyframe.shape[0] * original_3d_single_keyframe.shape[1] * error_mean_keyframe.clone()

                error_pos = mpjpe_diffusion_3dhp(predicted_3d_pos_single, original_3d_single, valid_frame_single.type(torch.bool))
                error_mean_pos = mpjpe_diffusion_3dhp(predicted_3d_pos_single, original_3d_single, valid_frame_single.type(torch.bool), mean_pos=True)
                epoch_loss_3d_pos += original_3d_single.shape[0] * original_3d_single.shape[1] * error_pos.clone()
                epoch_loss_3d_pos_mean += original_3d_single.shape[0] * original_3d_single.shape[1] * error_mean_pos.clone()

                error_dis = mpjpe_diffusion_3dhp(predicted_3d_dis_single, original_3d_single, valid_frame_dis_single.type(torch.bool))
                error_mean_dis = mpjpe_diffusion_3dhp(predicted_3d_dis_single, original_3d_single, valid_frame_dis_single.type(torch.bool), mean_pos=True)
                epoch_loss_3d_dis += original_3d_single.shape[0] * original_3d_single.shape[1] * error_dis.clone()
                epoch_loss_3d_dis_mean += original_3d_single.shape[0] * original_3d_single.shape[1] * error_mean_dis.clone()


                N += original_3d_single.shape[0] * original_3d_single.shape[1]
                N_keyframe += original_3d_single_keyframe.shape[0] * original_3d_single_keyframe.shape[1]


            # for ii in range(all_3d_keyframe_pred.shape[0]-1):
            #     data_inference_all[keys][:, :, ii*receptive_field_first:(ii+1)*receptive_field_first] = all_3d_keyframe_pred[ii]
            # data_inference_all[keys][:, :, -receptive_field_first:] = all_3d_keyframe_pred[-1]
            # data_inference_all[keys] = data_inference_all[keys].transpose(4,3,2,1,0)

            data_inference_mean_keyframe = pose_post_process(mean_3d_keyframe_pred, data_inference_mean_keyframe, keys, receptive_field_first)
            data_inference_h_min_keyframe = pose_post_process(h_min_3d_keyframe_pred, data_inference_h_min_keyframe, keys, receptive_field_first)
            data_inference_joint_min_keyframe = pose_post_process(joint_min_3d_keyframe_pred, data_inference_joint_min_keyframe, keys, receptive_field_first)
            data_inference_reproj_min_keyframe = pose_post_process(reproj_min_3d_keyframe_pred, data_inference_reproj_min_keyframe, keys, receptive_field_first)
            data_inference_mean_pos = pose_post_process(mean_3d_pos_pred, data_inference_mean_pos, keys, receptive_field)
            data_inference_h_min_pos = pose_post_process(h_min_3d_pos_pred, data_inference_h_min_pos, keys, receptive_field)
            data_inference_joint_min_pos = pose_post_process(joint_min_3d_pos_pred, data_inference_joint_min_pos, keys, receptive_field)
            data_inference_reproj_min_pos = pose_post_process(reproj_min_3d_pos_pred, data_inference_reproj_min_pos, keys, receptive_field)
            data_inference_mean_dis = pose_post_process(mean_3d_dis_pred, data_inference_mean_dis, keys, receptive_field)
            data_inference_h_min_dis = pose_post_process(h_min_3d_dis_pred, data_inference_h_min_dis, keys, receptive_field)
            data_inference_joint_min_dis = pose_post_process(joint_min_3d_dis_pred, data_inference_joint_min_dis, keys, receptive_field)
            data_inference_reproj_min_dis = pose_post_process(reproj_min_3d_dis_pred, data_inference_reproj_min_dis, keys, receptive_field)


            log_path_keyframe = os.path.join(args.checkpoint_first, '3dhp_test_log_first_H%d_K%d.txt' %(args.num_proposals, args.sampling_timesteps))
            f_keyframe = open(log_path_keyframe, mode='a')
            if keys is None:
                print('----first------')
            else:
                print('----'+keys+'----')
                f.write('----'+keys+'----\n')
            e1_keyframe = (epoch_loss_3d_keyframe / N)
            e1_mean_keyframe = (epoch_loss_3d_keyframe_mean / N)
            print('Test time augmentation:', test_generator.augment_enabled())
            for ii in range(e1_keyframe.shape[0]):
                print('step %d : Protocol #1 Error (MPJPE) P_Best:' % ii, e1_keyframe[ii].item(), 'mm')
                f.write('step %d : Protocol #1 Error (MPJPE) P_Best: %f mm\n' % (ii, e1_keyframe[ii].item()))
                print('step %d : Protocol #1 Error (MPJPE) P_Agg:' % ii, e1_mean_keyframe[ii].item(), 'mm')
                f.write('step %d : Protocol #1 Error (MPJPE) P_Agg: %f mm\n' % (ii, e1_mean_keyframe[ii].item()))
            print('----------')
            f_keyframe.write('-----keyframe-----\n')
            f_keyframe.close()

            log_path_pos= os.path.join(args.checkpoint_first, '3dhp_test_log_first_H%d_K%d.txt' %(args.num_proposals, args.sampling_timesteps))
            f_pos= open(log_path_pos, mode='a')
            if keys is None:
                print('----first------')
            else:
                print('----'+keys+'----')
                f.write('----'+keys+'----\n')
            e1_pos= (epoch_loss_3d_pos/ N)
            e1_mean_pos= (epoch_loss_3d_pos_mean / N)
            print('Test time augmentation:', test_generator.augment_enabled())
            for ii in range(e1_pos.shape[0]):
                print('step %d : Protocol #1 Error (MPJPE) P_Best:' % ii, e1_pos[ii].item(), 'mm')
                f.write('step %d : Protocol #1 Error (MPJPE) P_Best: %f mm\n' % (ii, e1_pos[ii].item()))
                print('step %d : Protocol #1 Error (MPJPE) P_Agg:' % ii, e1_mean_pos[ii].item(), 'mm')
                f.write('step %d : Protocol #1 Error (MPJPE) P_Agg: %f mm\n' % (ii, e1_mean_pos[ii].item()))
            print('----------')
            f_pos.write('-----keyframe-----\n')
            f_pos.close()

            log_path_dis= os.path.join(args.checkpoint_dis, '3dhp_test_log_first_H%d_K%d.txt' %(args.num_proposals, args.sampling_timesteps))
            f_dis= open(log_path_dis, mode='a')
            if keys is None:
                print('----first------')
            else:
                print('----'+keys+'----')
                f.write('----'+keys+'----\n')
            e1_dis= (epoch_loss_3d_dis/ N)
            e1_mean_dis= (epoch_loss_3d_dis_mean / N)
            print('Test time augmentation:', test_generator.augment_enabled())
            for ii in range(e1_dis.shape[0]):
                print('step %d : Protocol #1 Error (MPJPE) P_Best:' % ii, e1_dis[ii].item(), 'mm')
                f.write('step %d : Protocol #1 Error (MPJPE) P_Best: %f mm\n' % (ii, e1_dis[ii].item()))
                print('step %d : Protocol #1 Error (MPJPE) P_Agg:' % ii, e1_mean_dis[ii].item(), 'mm')
                f.write('step %d : Protocol #1 Error (MPJPE) P_Agg: %f mm\n' % (ii, e1_mean_dis[ii].item()))
            print('----------')
            f_dis.write('-----keyframe-----\n')
            f_dis.close()
            if quickdebug:
                break

        # mat_path_all = os.path.join(args.checkpoint, 'inference_data_all.mat')
        # scio.savemat(mat_path_all, data_inference_all)
        mat_path_mean_keyframe = os.path.join(args.checkpoint_first, 'inference_data_keyframe_P_Agg.mat')
        scio.savemat(mat_path_mean_keyframe, data_inference_mean_keyframe)
        mat_path_h_min_keyframe = os.path.join(args.checkpoint_first, 'inference_data_keyframe_P_Best.mat')
        scio.savemat(mat_path_h_min_keyframe, data_inference_h_min_keyframe)
        mat_path_joint_min_keyframe = os.path.join(args.checkpoint_first, 'inference_data_keyframe_J_Best.mat')
        scio.savemat(mat_path_joint_min_keyframe, data_inference_joint_min_keyframe)
        mat_path_reproj_min_keyframe = os.path.join(args.checkpoint_first, 'inference_data_keyframe_J_Agg.mat')
        scio.savemat(mat_path_reproj_min_keyframe, data_inference_reproj_min_keyframe)
        mat_path_mean_pos = os.path.join(args.checkpoint_dis, 'inference_data_pos_P_Agg.mat')
        scio.savemat(mat_path_mean_pos, data_inference_mean_pos)
        mat_path_h_min_pos = os.path.join(args.checkpoint_dis, 'inference_data_pos_P_Best.mat')
        scio.savemat(mat_path_h_min_pos, data_inference_h_min_pos)
        mat_path_joint_min_pos = os.path.join(args.checkpoint_dis, 'inference_data_pos_J_Best.mat')
        scio.savemat(mat_path_joint_min_pos, data_inference_joint_min_pos)
        mat_path_reproj_min_pos = os.path.join(args.checkpoint_dis, 'inference_data_pos_J_Agg.mat')
        scio.savemat(mat_path_reproj_min_pos, data_inference_reproj_min_pos)
        mat_path_mean_dis = os.path.join(args.checkpoint_dis, 'inference_data_dis_P_Agg.mat')
        scio.savemat(mat_path_mean_dis, data_inference_mean_dis)
        mat_path_h_min_dis = os.path.join(args.checkpoint_dis, 'inference_data_dis_P_Best.mat')
        scio.savemat(mat_path_h_min_dis, data_inference_h_min_dis)
        mat_path_joint_min_dis = os.path.join(args.checkpoint_dis, 'inference_data_dis_J_Best.mat')
        scio.savemat(mat_path_joint_min_dis, data_inference_joint_min_dis)
        mat_path_reproj_min_dis = os.path.join(args.checkpoint_dis, 'inference_data_dis_J_Agg.mat')
        scio.savemat(mat_path_reproj_min_dis, data_inference_reproj_min_dis)

    return e1_keyframe, e1_mean_keyframe, e1_pos, e1_mean_pos, e1_dis, e1_mean_dis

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
        
        # ### reshape prediction_pf as ground truth
        # if ground_truth.shape[0] / receptive_field > ground_truth.shape[0] // receptive_field: 
        #     batch_num = (ground_truth.shape[0] // receptive_field) +1
        #     prediction_pf_2 = np.empty_like(ground_truth)
        #     for i in range(batch_num-1):
        #         prediction_pf_2[i*receptive_field:(i+1)*receptive_field,:,:] = prediction_pf[i,:,:,:]
        #     left_frames = ground_truth.shape[0] - (batch_num-1)*receptive_field
        #     prediction_pf_2[-left_frames:,:,:] = prediction_pf[-1,-left_frames:,:,:]
        #     prediction_pf = prediction_pf_2
        # elif ground_truth.shape[0] / receptive_field == ground_truth.shape[0] // receptive_field:
        #     prediction_pf.reshape(ground_truth.shape[0], 17, 3)

    # if model_traj is not None and ground_truth is None:
    #     prediction_traj = evaluate(gen, return_predictions=True, use_trajectory_model=True)
    #     prediction += prediction_traj
    ### reshape prediction as ground truth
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

    def run_evaluation_all_actions(actions, action_filter=None):
        errors_p1_keyframe = []
        errors_p1_mean_keyframe = []
        errors_p1_pos = []
        errors_p1_mean_pos = []
        errors_p1_dis = []
        errors_p1_mean_dis = []

        #poses_act, poses_2d_act = fetch_actions(actions)
        gen = UnchunkedGenerator_Seq(None, out_poses_3d_test, out_poses_2d_test,
                                     pad=pad, causal_shift=causal_shift, augment=args.test_time_augmentation,
                                     kps_left=kps_left, kps_right=kps_right, joints_left=joints_left,
                                     joints_right=joints_right, valid_frame=valid_frame)
        #e1, e2, e3, ev = evaluate(gen)
        e1_keyframe, e1_mean_keyframe, e1_pos, e1_mean_pos, e1_dis, e1_mean_dis = evaluate(gen)

        # joints_errs_list.append(joints_errs)

        errors_p1_keyframe.append(e1_keyframe)
        errors_p1_mean_keyframe.append(e1_mean_keyframe)
        errors_p1_pos.append(e1_pos)
        errors_p1_mean_pos.append(e1_mean_pos)
        errors_p1_dis.append(e1_dis)
        errors_p1_mean_dis.append(e1_mean_dis)


    if not args.by_subject:
        #run_evaluation(all_actions, action_filter)
        run_evaluation_all_actions(all_actions_flatten, action_filter)

if not args.nolog:
    writer.close()