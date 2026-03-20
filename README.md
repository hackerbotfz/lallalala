# Task 9 – Visual Odometry with RTAB-Map (ROS 2)

## Overview

This implements **Task 9: Visual Odometry (VO) for real robot localisation**
using **RTAB-Map** (Real-Time Appearance-Based Mapping) as the recommended
framework.  The system uses the JetBot's forward-facing **RGB-D camera**
(640 × 360, fx = fy = 462.1, depth range 0.1–10 m) to estimate the robot's
pose without wheel odometry or GPS.

---

## Architecture

```
Gazebo Simulation (cwmazenew.sdf)
    │
    │  /atlas/rgbd_camera/image          (640×360 RGB, 15 Hz)
    │  /atlas/rgbd_camera/depth_image    (float32 depth metres)   ← NEW bridge channel
    │  /atlas/rgbd_camera/camera_info
    │  /atlas/odom_ground_truth          (for ATE evaluation)
    ▼
ros_gz_bridge  (single_robot_ros_gz_bridge_vo.yaml)
    │
    ├──▶  rtabmap_odom / rgbd_odometry   (package: rtabmap_odom)
    │         • ORB feature detection (2000 features, 640×360)
    │         • BF-Hamming descriptor matching + Lowe ratio test (0.75)
    │         • 3-D back-projection using depth map
    │         • PnP-RANSAC motion estimation (100 iters, 2 px threshold)
    │         • Frame-to-local-map (F2M) accumulation
    │         Publishes → /atlas/vo_odom  (nav_msgs/Odometry)
    │                   → TF: odom → atlas/base_link
    │
    ├──▶  rtabmap_slam / rtabmap         (package: rtabmap_slam)
    │         • Keyframe graph with loop-closure detection
    │         • 2-D occupancy grid (5 cm resolution, ray-tracing)
    │         • Persistent database at ~/.ros/rtabmap_atlas.db
    │         Publishes → /map  (nav_msgs/OccupancyGrid)
    │                   → TF: map → odom
    │
    └──▶  ntu_robotsim / rtabmap_vo_monitor
              • Logs per-frame speed, yaw rate, covariance norm
              • Computes ATE vs ground truth in real time
              • Saves full trajectory to ~/.ros/atlas_vo_trajectory.csv
              Publishes → /atlas/vo_diagnostics  (std_msgs/String, JSON)
```

---

## New / Modified Files

| File | Status | Purpose |
|------|--------|---------|
| `launch/rtabmap_vo.launch.py` | **NEW** | Single-command launch for the entire VO + SLAM pipeline |
| `config/single_robot_ros_gz_bridge_vo.yaml` | **NEW** | Adds the `depth_image` bridge channel required by RTAB-Map |
| `config/rtabmap_params.yaml` | **NEW** | RTAB-Map parameters tuned for the cwmaze JetBot camera |
| `config/rtabmap_vo_rviz.rviz` | **NEW** | RViz2 layout: RGB, Depth, XY map, VO odometry arrows |
| `pkg/rtabmap_vo_monitor.py` | **NEW** | ROS 2 node – live diagnostics, CSV trajectory, ATE vs GT |
| `pkg/evaluate_vo_trajectory.py` | **NEW** | Offline evaluation script – ATE / RPE / drift + plot |
| `pkg/visual_odometry.py` | existing | Pure-OpenCV ORB+PnP VO (used as baseline comparison) |
| `package.xml` | **UPDATED** | RTAB-Map and scientific Python dependencies declared |
| `CMakeLists.txt` | **UPDATED** | Installs new scripts |
| `setup.py` | **UPDATED** | Registers `rtabmap_vo_monitor` console entry point |

---

## Quick Start

### 1. Install RTAB-Map for ROS 2 Humble

```bash
sudo apt-get install -y ros-humble-rtabmap-ros
```

> Source: https://github.com/introlab/rtabmap_ros  (branch `ros2`)

### 2. Build the workspace

```bash
cd ~/ros2_ws
colcon build --packages-select ntu_robotsim --symlink-install
source install/setup.bash
```

### 3. Launch everything (simulation + VO + SLAM)

```bash
# Default: simulation only, no visualiser
ros2 launch ntu_robotsim rtabmap_vo.launch.py

# With RViz2 display
ros2 launch ntu_robotsim rtabmap_vo.launch.py rviz:=true

# With RTAB-Map 3-D visualiser
ros2 launch ntu_robotsim rtabmap_vo.launch.py viz:=true

# Localise against a previously built map (no new nodes added to graph)
ros2 launch ntu_robotsim rtabmap_vo.launch.py localize:=true
```

### 4. Drive the robot (manual tele-op)

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
     --ros-args -r /cmd_vel:=/atlas/cmd_vel
```

### 5. Monitor VO quality live

```bash
# Stream JSON diagnostics (pose, speed, ATE, covariance norm)
ros2 topic echo /atlas/vo_diagnostics

# Watch the odometry pose
ros2 topic echo /atlas/vo_odom
```

### 6. Evaluate trajectory offline

After a run, both trajectories are at `~/.ros/`:

```bash
python3 ~/ros2_ws/src/ntu_robotsim/pkg/evaluate_vo_trajectory.py \
    --vo  ~/.ros/atlas_vo_trajectory.csv \
    --gt  ~/.ros/atlas_gt_trajectory.csv \
    --out vo_eval.png
```

Outputs:
- Console table: Mean ATE, RMSE ATE, Max ATE, RPE, drift %
- `vo_eval.png`: XY path overlay + ATE-over-time plot

---

## Key RTAB-Map Parameters (rtabmap_params.yaml)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `Vis/FeatureType` | 9 (ORB) | Binary descriptor, fast on Jetson-class hardware |
| `Vis/MaxFeatures` | 1000 | Dense enough for textured maze walls |
| `Vis/MinInliers` | 15 | Minimum PnP inliers before accepting pose |
| `Vis/EstimationType` | 1 (PnP) | Optimal for RGB-D; uses 3-D↔2-D correspondences |
| `Odom/Strategy` | 0 (F2M) | Frame-to-local-map: more robust in slow corridors |
| `RGBD/DepthMax` | 8.0 m | Below sensor far-clip to avoid artefacts |
| `RGBD/DepthMin` | 0.15 m | Avoids near-field sensor noise |
| `Grid/CellSize` | 0.05 m | 5 cm occupancy grid resolution |
| `Rtabmap/TimeThr` | 700 ms | Drops SLAM update if over time budget |

---

## VO Pipeline (how it works)

```
Frame N-1                        Frame N
─────────                        ───────
RGB  image ──┐                   RGB  image ──┐
Depth image ─┘                   Depth image ─┘
             │                                │
             ▼                                ▼
        Greyscale               Greyscale
             │                                │
             ▼                                │
      ORB detect + describe ─────────────────▶ ORB detect + describe
             │                                │
             └──────────── BF-Hamming ────────┘
                           kNN match k=2
                           Lowe ratio 0.75
                                │
                                ▼
                     Good matches → depth back-project
                        (u,v,Z) → (X,Y,Z) in frame N-1
                                │
                                ▼
                     PnP-RANSAC (100 iters, 2 px)
                          rvec, tvec → R, t
                                │
                                ▼
                     Invert: R_rel = R.T,  t_rel = -R.T @ t
                     Outlier gate: |t_rel| < 1.5 m
                                │
                                ▼
                     Integrate: cur_t += cur_R @ t_rel
                                cur_R  = cur_R @ R_rel
                     SO(3) re-orthogonalise every 30 frames
                                │
                                ▼
                     Publish nav_msgs/Odometry  +  TF
```

---

## Topics Reference

| Topic | Type | Direction | Description |
|-------|------|-----------|-------------|
| `/atlas/rgbd_camera/image` | `sensor_msgs/Image` | subscribed | RGB input |
| `/atlas/rgbd_camera/depth_image` | `sensor_msgs/Image` | subscribed | Depth input (metres) |
| `/atlas/rgbd_camera/camera_info` | `sensor_msgs/CameraInfo` | subscribed | Intrinsics |
| `/atlas/odom_ground_truth` | `nav_msgs/Odometry` | subscribed | GT for ATE |
| `/atlas/vo_odom` | `nav_msgs/Odometry` | published | VO pose estimate |
| `/map` | `nav_msgs/OccupancyGrid` | published | SLAM map |
| `/atlas/vo_diagnostics` | `std_msgs/String` | published | JSON metrics |
| `TF: odom → atlas/base_link` | TF | published | Odometry transform |
| `TF: map → odom` | TF | published | SLAM correction |
