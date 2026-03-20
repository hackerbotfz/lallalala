# Task 9 – Visual Odometry (RTAB-Map) for the NTU JetBot

## Overview

This implements **Task 9: Visual Odometry** for the NTU Cognitive Computing coursework using **RTAB-Map** (Real-Time Appearance-Based Mapping) for ROS 2.

RTAB-Map is used in two-layer architecture:

```
┌─────────────────────────────────────────────────────────────────┐
│                        RTAB-Map Stack                           │
│                                                                 │
│  Gazebo RGBD Sensor                                             │
│       │                                                         │
│       ├── /atlas/rgbd_camera/image        (RGB 640×360 @ 15 Hz)│
│       ├── /atlas/rgbd_camera/depth_image  (Depth, 0.15–8 m)    │
│       └── /atlas/rgbd_camera/camera_info  (K matrix, D coeff)  │
│               │                                                 │
│               ▼                                                 │
│  ┌─────────────────────────┐                                    │
│  │  rtabmap_odom/          │  Layer 1 – Visual Odometry         │
│  │  rgbd_odometry          │  ORB features + PnP-RANSAC         │
│  │                         │  Frame-to-local-map strategy       │
│  └────────────┬────────────┘                                    │
│               │ /atlas/vo_odom  (nav_msgs/Odometry)             │
│               │ TF: odom → atlas/base_link                      │
│               ▼                                                 │
│  ┌─────────────────────────┐                                    │
│  │  rtabmap_slam/          │  Layer 2 – Graph SLAM              │
│  │  rtabmap                │  Loop-closure detection            │
│  │                         │  Occupancy grid building           │
│  └────────────┬────────────┘                                    │
│               │ /map  (nav_msgs/OccupancyGrid)                  │
│               │ TF: map → odom                                  │
│               ▼                                                 │
│  ┌─────────────────────────┐                                    │
│  │  ntu_robotsim/          │  Monitoring & Evaluation           │
│  │  rtabmap_vo_monitor     │  ATE vs ground truth               │
│  │                         │  Trajectory CSV recording          │
│  └─────────────────────────┘                                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## Files Added / Modified

| File | Role |
|---|---|
| `launch/rtabmap_vo.launch.py` | **Main launch file** – starts Gazebo, bridge, RTAB-Map nodes, monitor |
| `config/single_robot_ros_gz_bridge_vo.yaml` | Extended bridge config – adds `depth_image` channel |
| `config/rtabmap_params.yaml` | RTAB-Map tuning parameters for cwmaze |
| `config/rtabmap_vo_rviz.rviz` | RViz2 config: odom trail, map, RGB, depth, point cloud |
| `pkg/rtabmap_vo_monitor.py` | VO monitor node: diagnostics, ATE, trajectory CSV |
| `package.xml` | Added `rtabmap_odom/slam/viz/sync/msgs/launch` dependencies |
| `CMakeLists.txt` | Registers `rtabmap_vo_monitor.py` as an installed executable |
| `setup.py` | Adds `rtabmap_vo_monitor` console_scripts entry point |

---

## Prerequisites

### Install RTAB-Map for ROS 2

```bash
# Option A – apt (ROS 2 Humble)
sudo apt install ros-humble-rtabmap-ros

# Option B – from the supplied source zip
cd ~/ros2_ws/src
unzip <path-to>/rtabmap_ros-ros2.zip
cd ~/ros2_ws
colcon build --packages-select rtabmap_msgs rtabmap_conversions \
             rtabmap_sync rtabmap_odom rtabmap_slam rtabmap_viz \
             rtabmap_launch rtabmap_ros
source install/setup.bash
```

### Python dependencies

```bash
pip install numpy opencv-python scipy
```

---

## Build

```bash
cd ~/ros2_ws
colcon build --packages-select ntu_robotsim
source install/setup.bash
```

---

## Running Task 9

### Minimal (simulation + VO, no GUI)

```bash
ros2 launch ntu_robotsim rtabmap_vo.launch.py
```

### With RViz2 (recommended for demos)

```bash
ros2 launch ntu_robotsim rtabmap_vo.launch.py rviz:=true
```

### With RTAB-Map 3-D visualiser

```bash
ros2 launch ntu_robotsim rtabmap_vo.launch.py viz:=true
```

### Localise against a previously built map

```bash
# First run builds the map (~/.ros/rtabmap_atlas.db)
ros2 launch ntu_robotsim rtabmap_vo.launch.py

# Subsequent runs localise without adding new nodes
ros2 launch ntu_robotsim rtabmap_vo.launch.py localize:=true
```

### Drive the robot (to generate VO data)

```bash
# In a separate terminal
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
  --ros-args -r /cmd_vel:=/atlas/cmd_vel
```

---

## Monitoring & Evaluation

### Live diagnostics topic

```bash
ros2 topic echo /atlas/vo_diagnostics
```

Sample JSON output:
```json
{
  "frame": 450,
  "timestamp": 30.12,
  "x": 1.234,
  "y": -0.512,
  "z": 0.001,
  "yaw_deg": 45.3,
  "lin_speed_mps": 0.121,
  "ang_speed_rps": 0.034,
  "cov_norm": 0.0173,
  "ate_m": 0.032,
  "total_dist_m": 4.87
}
```

### Trajectory CSV

Saved automatically to `~/.ros/atlas_vo_trajectory.csv`:

```
timestamp_sec, x, y, z, qx, qy, qz, qw, yaw_deg
0.000000, 0.000000, 0.000000, ...
0.067000, 0.003210, 0.000120, ...
```

Plot it with:
```python
import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv('~/.ros/atlas_vo_trajectory.csv')
plt.plot(df['x'], df['y'])
plt.xlabel('x (m)'); plt.ylabel('y (m)')
plt.title('RTAB-Map VO Trajectory'); plt.axis('equal'); plt.show()
```

### Console summary (every 10 s)

```
============================================================
  VO Summary  (30.0 s elapsed)
  Frames processed : 450
  Total distance   : 4.872 m
  Mean ATE         : 0.0341 m
  RMSE ATE         : 0.0389 m
============================================================
```

---

## Algorithm Detail

### Layer 1 – RTAB-Map RGBD Odometry (`rgbd_odometry`)

| Stage | Detail |
|---|---|
| Feature detection | ORB (1 000 keypoints per frame) |
| Feature matching | Brute-Force Hamming + Lowe ratio test (0.75) |
| 3-D correspondence | Depth back-projection: `X = (u-cx)*Z/fx` |
| Motion estimation | `cv::solvePnPRansac` (100 iters, 2 px reproj error) |
| Pose integration | Frame-to-local-map (F2M) with SO(3) re-orthogonalisation every 30 frames |

The `Odom/Strategy: 0` (F2M) setting keeps a local sub-map of 1 000 points and matches new frames against it rather than against a single previous frame. This dramatically reduces drift in straight corridors compared to pure frame-to-frame VO.

### Layer 2 – RTAB-Map SLAM (`rtabmap`)

The SLAM layer consumes the VO odometry as a prior and adds:
- **Keyframe selection** – new node added when robot moves ≥ 1 cm or rotates ≥ 0.5°
- **Loop-closure detection** – bag-of-words visual place recognition; corrects accumulated drift when the robot revisits a location
- **Pose-graph optimisation** – GTSAM/TORO back-end adjusts all keyframe poses after loop closure
- **Occupancy grid** – built from depth sensor ray-casting at 5 cm resolution

### Coordinate Frame Chain

```
map ──(RTAB-Map SLAM, loop-corrected)──► odom
                                           │
                                    (rgbd_odometry, per-frame VO)
                                           │
                                           ▼
                                    atlas/base_link
```

---

## Key RTAB-Map Parameters (tuned for cwmaze)

| Parameter | Value | Reason |
|---|---|---|
| `Vis/FeatureType` | 9 (ORB) | Fast binary descriptor; good on maze wall texture |
| `Vis/MaxFeatures` | 1000 | Balance between accuracy and 15 Hz frame rate |
| `Vis/MinInliers` | 15 | Minimum PnP inliers before accepting a pose |
| `RGBD/DepthMax` | 8.0 m | Below the 10 m sensor far-clip; removes noisy far returns |
| `RGBD/DepthMin` | 0.15 m | Avoids near-field depth corruption |
| `Odom/Strategy` | 0 (F2M) | Reduces corridor drift vs frame-to-frame |
| `Grid/CellSize` | 0.05 m | 5 cm occupancy grid matches maze wall scale |
| `Rtabmap/TimeThr` | 700 ms | Prevents SLAM from blocking the 15 Hz VO loop |

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `rgbd_odometry` prints "Waiting for data" | `depth_image` bridge not active | Check `single_robot_ros_gz_bridge_vo.yaml` is loaded |
| ATE jumps suddenly | Tracking lost (few features) | Reduce `Vis/MinInliers` to 10; ensure good lighting in world |
| Map looks distorted | No loop closures | Drive the robot back to the starting area |
| `rtabmapviz` not found | Package not built | `colcon build --packages-select rtabmap_viz` |
| CSV not saved | Path permission | Set `trajectory_path` param to a writable directory |

---

## Relation to Task 10 (Real Robot)

For Task 10 (physical JetBot), the same launch file works with two changes:

1. Set `use_sim_time:=false` – uses wall-clock time from the RealSense driver
2. Launch the RealSense driver first:
   ```bash
   ros2 launch realsense2_camera rs_launch.py
   ros2 launch ntu_robotsim rtabmap_vo.launch.py use_sim_time:=false rviz:=true
   ```

The topic remapping (rgb/depth/camera_info) is handled inside the launch file; no code changes are needed.
