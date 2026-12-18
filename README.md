# AI in Industry: perception for autonomous driving

Two projects on the perception stack of a self-driving car. The first works on camera images (what is in the scene
and how far away it is), the second on LiDAR point clouds (where the vehicles are in 3D). The two meet at the end:
the segmentation network of the first part is used to enrich the point clouds of the second.

| Folder | Project | Data | Main metrics |
| --- | --- | --- | --- |
| [`depth_semseg/`](depth_semseg/) | Semantic segmentation and monocular depth estimation | Synscapes (synthetic RGB images) | mIoU, SI-logRMSE |
| [`3d_obj_detection/`](3d_obj_detection/) | 3D object detection from LiDAR point clouds | KITTI 3D object detection, SemanticKITTI | KITTI 3D AP |

## Part 1: semantic segmentation and monocular depth estimation

**Goal.** From a single RGB image, predict at the same time a pixel-wise semantic segmentation map (road, vehicles,
pedestrians, etc.) and a dense metric depth map, and study how the two tasks are best combined in one network
(multi-task learning).

**Dataset: [Synscapes](https://synscapes.on.liu.se/)** (Wrenninge and Unger, [arXiv:1810.08705](https://arxiv.org/abs/1810.08705)).
A photorealistic synthetic dataset of street scenes, rendered with a physically based renderer, so every image comes
with exact per-pixel ground truth. 25,000 frames, split into 20,000 train / 2,500 validation / 2,500 test. For each
frame we use:

- an **RGB image** (1440 x 720), the network input;
- a **semantic label map**, one class per pixel among the 19 Cityscapes training classes (unlabeled pixels ignored),
  the segmentation target;
- a **depth map**, the metric distance of every pixel in meters, over the range 4-300 m (sky and farther pixels are
  marked invalid), the depth target.

Synthetic data gives dense, noise-free labels for both tasks on the same images, which real datasets rarely offer.
The raw release is converted once into a compact training format (JPEG images, PNG labels, depth quantized to 8-bit
disparity).

**What we did.** All models share the same encoder (ResNet-18, trained from scratch on 256 x 256 crops), data
pipeline and training schedule, so that the comparison is fair:

- **single-task baselines**: DeepLabV3+, one network for segmentation and one for depth;
- **joint** multi-task network: everything shared, one output with 19 class channels plus one depth channel;
- **branched** multi-task network: shared encoder, separate context module and decoder for each task;
- **adaptive bins** (inspired by [AdaBins](https://openaccess.thecvf.com/content/CVPR2021/html/Bhat_AdaBins_Depth_Estimation_Using_Adaptive_Bins_CVPR_2021_paper.html)):
  depth as classification over depth bins that a transformer predicts for each image.

Besides the models, we balanced the two task losses (normalizing the depth loss was the most important single
choice), implemented a scale-invariant log depth loss, and found and fixed a train/test resolution mismatch with tiled
inference. An ablation study (three seeds per configuration) measured the contribution of the main components.

**Metrics.**

- **mIoU** (mean Intersection over Union) for segmentation: the overlap between predicted and true regions,
  averaged over the 19 classes so that small classes weigh as much as large ones. Higher is better.
- **SI-logRMSE** (scale-invariant log RMSE, x100) for depth: the spread of the per-pixel log errors, which measures
  relative errors and ignores a global scale factor. Lower is better.

**Results** (test set, mean of 3 seeds; depth evaluated on the full image and on 256 x 256 tiles):

| Model | mIoU | SI-logRMSE (full image) | SI-logRMSE (tiled) |
| --- | --- | --- | --- |
| Segmentation baseline | 83.4 | - | - |
| Depth baseline | - | 19.8 | 19.3 |
| Joint | 82.8 | 21.1 | 18.5 |
| Branched | **83.8** | **19.2** | 18.3 |
| Adaptive bins (best variant) | - | 40.5 | **18.2** |

The branched network matches or beats both single-task baselines with one model. Details, commands and all results
are in [`depth_semseg/README.md`](depth_semseg/README.md).

## Part 2: 3D object detection from LiDAR point clouds

**Goal.** Detect vehicles in 3D in real driving scenes, working directly on irregular LiDAR point clouds, with a
two-stage detector.

**Datasets.**

- **[KITTI 3D object detection](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)**: real
  driving scenes recorded by a car with a Velodyne LiDAR and stereo cameras. For each frame: a **point cloud**
  (x, y, z in meters plus reflectance), the synchronized **color image**, the **calibration** matrices between the
  sensors, and the **3D bounding boxes** of the annotated objects (size, position, heading, plus truncation and
  occlusion levels). Used to train and evaluate the detector; results are on the KITTI validation split
  (3,769 frames).
- **SemanticKITTI** labels: one class per LiDAR point, used on a sample scene for the visualization part.

**What we did.**

- **Multi-modal visualization and calibration**: projection of the point cloud onto the camera image with the
  intrinsic and extrinsic matrices, points colored by semantic class, 3D boxes drawn both in the image and in a
  native 3D view (also used as a debugging tool).
- **Two-stage detector**: the first stage (region proposals) comes from OpenPCDet's pretrained PointRCNN, which we
  ran on raw KITTI to regenerate the proposals. We implemented and trained the second stage, which refines each
  proposal: proposal/ground-truth matching by IoU, RoI pooling with a fixed number of points, balanced
  foreground/background sampling, losses for the 7 box parameters (position, size, heading) and for the confidence
  score, and non-maximum suppression.
- **Proposal-relative refinement**: predicting corrections of the proposal in its own reference frame instead of
  absolute boxes, the change that made the second stage work.
- **Extensions**: PointPainting, where each LiDAR point receives the class probabilities that the Part 1
  segmentation network predicts on the KITTI image, and a first test on pedestrians and cyclists.
- An ablation study on the refinement inputs, the RoI pooling and the training targets.

**Metrics.** KITTI **3D Average Precision** (11-point) for cars, at IoU 0.7 (the official threshold) and 0.5,
on the easy, moderate and hard difficulty levels (defined by object size, occlusion and truncation); moderate is the
reference. Recall is used to judge the first stage alone.

**Results** (cars, KITTI validation, moderate 3D AP at IoU 0.7):

| Detector | Moderate AP@0.7 |
| --- | --- |
| Stage-1 proposals alone | 51.1 |
| Stage 2, absolute box regression | 15.1 |
| Stage 2, proposal-relative refinement | 72.1 |
| Stage 2, proposal-relative + PointPainting (best) | **73.0** |

## Technologies

- **Language and frameworks**: Python, PyTorch, PyTorch Lightning, torchvision.
- **Part 1**: DeepLabV3+ on a ResNet-18 encoder, transformer blocks for the adaptive bins, OpenCV / OpenEXR for the
  dataset conversion, pytest for unit and end-to-end tests.
- **Part 2**: PointNet++ (CUDA ops), OpenPCDet (pretrained PointRCNN), h5py, NumPy / Numba, Shapely, vispy for 3D
  visualization.
- **Infrastructure**: training on GPU clusters with SLURM, experiment tracking with Weights & Biases, one versioned
  configuration file per experiment.
