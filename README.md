# HyperDiff: Hypergraph Guided Diffusion Model for 3D Human Pose Estimation

The PyTorch implementation for ["HyperDiff: Hypergraph Guided Diffusion Model for 3D Human Pose Estimation"](https://arxiv.org/abs/2508.14431) .
<p align="center"><img src="fig/overview.png", width="600" alt="" /></p>
<p align="center"><img src="fig/demo.gif", width="600"  alt="" /></p>

## Dependencies

Make sure you have the following dependencies installed (python):

* pytorch >= 0.4.0
* matplotlib=3.1.0
* einops
* timm
* tensorboard

You should download [MATLAB](https://www.mathworks.com/products/matlab-online.html) if you want to evaluate our model on MPI-INF-3DHP dataset.

## Datasets

Our model is evaluated on [Human3.6M](http://vision.imar.ro/human3.6m) and [MPI-INF-3DHP](https://vcai.mpi-inf.mpg.de/3dhp-dataset/) datasets. 

### Human3.6M

We set up the Human3.6M dataset in the same way as [VideoPose3D](https://github.com/facebookresearch/VideoPose3D/blob/master/DATASETS.md).  You can download the processed data from [here](https://drive.google.com/file/d/1FMgAf_I04GlweHMfgUKzB0CMwglxuwPe/view?usp=sharing).  `data_2d_h36m_gt.npz` is the ground truth of 2D keypoints. `data_2d_h36m_cpn_ft_h36m_dbb.npz` is the 2D keypoints obatined by [CPN](https://github.com/GengDavid/pytorch-cpn).  `data_3d_h36m.npz` is the ground truth of 3D human joints. Put them in the `./data` directory.

### MPI-INF-3DHP

We set up the MPI-INF-3DHP dataset following [P-STMO](https://github.com/paTRICK-swk/P-STMO). However, our training/testing data is different from theirs. They train and evaluate on 3D poses scaled to the height of the universal skeleton used by Human3.6M (officially called "univ_annot3"), while we use the ground truth 3D poses (officially called "annot3"). The former does not guarantee that the reprojection (used by the proposed JPMA) of the rescaled 3D poses is consistent with the 2D inputs, while the latter does. You can download our processed data from [here](https://drive.google.com/file/d/1zOM_CvLr4Ngv6Cupz1H-tt1A6bQPd_yg/view?usp=share_link). Put them in the `./data` directory. 

## Evaluating our models
You can download our pre-trained models, which are evaluated on Human3.6M (from [here](https://drive.google.com/file/d/1c48a2SxIkRxxqP5F1l3kpUSRWwHknYVK/view?usp=sharing)) and MPI-INF-3DHP (from [here](https://drive.google.com/file/d/1x78KEmAXJINPzJJbp7KP9RRjVZI5k-mt/view?usp=sharing)). Put them in the `./checkpoint` directory. 

### Human3.6M

To evaluate our D3DP with JPMA using the 2D keypoints obtained by CPN as inputs, please run:
```bash
python test.py -k cpn_ft_h36m_dbb -c_f checkpoint/h36m/keyframe -c_d checkpoint/h36m/displacement -gpu 0 --nolog --evaluate best_epoch.bin -num_proposals 1 -sampling_timesteps 1 -b 4
```

You can balance efficiency and accuracy by adjusting `-num_proposals` (number of hypotheses) and `-sampling_timesteps` (number of iterations).

### MPI-INF-3DHP
To evaluate our D3DP with JPMA using the ground truth 2D poses as inputs, please run:
```bash
python displacement_3dhp.py -c_f checkpoint/3dhp/keyframe -c_d checkpoint/3dhp/displacement -gpu 0 --nolog --evaluate best_epoch.bin -num_proposals 1 -sampling_timesteps 1 -b 4
```
After that, the predicted 3D poses under P-Best, P-Agg, J-Best, J-Agg settings are saved as four files (`.mat`) in `./checkpoint`. To get the MPJPE, AUC, PCK metrics, you can evaluate the predictions by running a Matlab script `./3dhp_test/test_util/mpii_test_predictions_ori_py.m` (you can change 'aggregation_mode' in line 29 to get results under different settings). Then, the evaluation results are saved in `./3dhp_test/test_util/mpii_3dhp_evaluation_sequencewise_ori_{setting name}_t{iteration index}.csv`. You can manually average the three metrics in these files over six sequences to get the final results. An example is shown in `./3dhp_test/test_util/H20_K10/mpii_3dhp_evaluation_sequencewise_ori_J_Best_t10.csv`.

## Training from scratch
### Human3.6M
To train our model using the 2D keypoints obtained by CPN as inputs, please run:
```bash
python keyframe_train.py -k cpn_ft_h36m_dbb -c_f checkpoint/h36m/keyframe -gpu 0 --nolog
python displacement_train.py -k cpn_ft_h36m_dbb -c_f checkpoint/h36m/keyframe -c_d checkpoint/h36m/displacement -gpu 0 --nolog
```

### MPI-INF-3DHP
To train our model using the ground truth 2D poses as inputs, please run:
```bash
python keyframe_3dhp.py -c_f checkpoint/3dhp/keyframe -gpu 0 --nolog
python displacement_3dhp.py -c_f checkpoint/3dhp/keyframe -c_d checkpoint/3dhp/displacement -gpu 0 --nolog
```

### Pretrained Models
[Baidu Netdisk](https://pan.baidu.com/s/1V4PZjg_196eUiz-jct4zjA?pwd=kumq)
[Google Drive](https://drive.google.com/drive/folders/1bT1IFeblIiXw3QmIzcOFqFyiIQBuPn-2?usp=drive_link)

## Reference
```

```

## Acknowledgement
Our code refers to the following repositories.
* [MixSTE](https://github.com/JinluZhang1126/MixSTE)
* [video-to-pose3D](https://github.com/zh-plus/video-to-pose3D)
* [D3DP](https://github.com/paTRICK-swk/D3DP)

We thank the authors for releasing their codes.
