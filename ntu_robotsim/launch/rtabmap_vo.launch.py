"""
rtabmap_vo.launch.py
====================
Task 9 – Visual Odometry using RTAB-Map for the NTU JetBot simulation.

What this file launches
-----------------------
  1.  Gazebo simulation         (cwmaze world + jetbot)
  2.  ROS-Gazebo bridge          (including the depth-image channel added for VO)
  3.  rtabmap_odom/rgbd_odometry – per-frame RGB-D visual odometry
                                   publishes  /atlas/vo_odom  +  TF odom→base_link
  4.  rtabmap_slam/rtabmap       – graph-SLAM with loop-closure
                                   publishes  /map  +  TF map→odom
  5.  ntu_robotsim/rtabmap_vo_monitor – lightweight ROS2 node that logs pose
                                        quality metrics and saves the trajectory
  6.  (optional) rtabmapviz      – 3-D visualiser  (set  viz:=true  to enable)
  7.  (optional) RViz2           – 2-D display      (set  rviz:=true  to enable)

Usage
-----
  # Simulation only (default)
  ros2 launch ntu_robotsim rtabmap_vo.launch.py

  # With 3-D RTAB-Map visualiser
  ros2 launch ntu_robotsim rtabmap_vo.launch.py viz:=true

  # With RViz
  ros2 launch ntu_robotsim rtabmap_vo.launch.py rviz:=true

  # Localise against a previously built map (no new nodes added to graph)
  ros2 launch ntu_robotsim rtabmap_vo.launch.py localize:=true

Topic map
---------
  Gazebo RGBD sensor  →  ros_gz_bridge  →  /atlas/rgbd_camera/image
                                            /atlas/rgbd_camera/depth_image   ← NEW
                                            /atlas/rgbd_camera/camera_info
                                            /atlas/rgbd_camera/points
  rgbd_odometry       ←  above topics
  rgbd_odometry       →  /atlas/vo_odom   (nav_msgs/Odometry)
                          TF: odom → atlas/base_link
  rtabmap             ←  /atlas/vo_odom  +  RGBD topics
  rtabmap             →  /map            (nav_msgs/OccupancyGrid)
                          TF: map → odom
"""

import os
import shutil
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _namespace_bridge_config(base_cfg_path: str, namespace: str) -> str:
    """
    Clone the ROS-Gazebo bridge YAML and inject the robot namespace into
    every topic entry (mirrors the logic in single_robot_sim.launch.py).
    Returns the path to the namespaced copy.
    """
    out_path = base_cfg_path.replace(".yaml", f"_{namespace}_vo.yaml")
    shutil.copy(os.path.realpath(base_cfg_path), out_path)

    with open(out_path, "r") as fh:
        bridge_cfg = yaml.safe_load(fh)

    for entry in bridge_cfg:
        if entry.get("ros_topic_name") == "clock":
            continue
        entry["ros_topic_name"] = f"{namespace}/{entry['ros_topic_name']}"
        entry["gz_topic_name"]  = f"{namespace}/{entry['gz_topic_name']}"

    with open(out_path, "w") as fh:
        yaml.dump(bridge_cfg, fh, sort_keys=False, default_flow_style=False)

    return out_path


def _build_rtabmap_params(use_sim_time: bool) -> dict:
    """
    Return a single parameter dict shared between the odometry and SLAM nodes.
    Values are tuned for the cwmaze environment and 640×360 JetBot camera.
    """
    return {
        # ── frame IDs ────────────────────────────────────────────────────────
        "frame_id":              "atlas/base_link",
        "odom_frame_id":         "odom",
        "map_frame_id":          "map",
        # ── subscriptions ────────────────────────────────────────────────────
        "subscribe_depth":       True,
        "subscribe_rgb":         True,
        "subscribe_scan":        False,
        "subscribe_scan_cloud":  False,
        # ── synchronisation ──────────────────────────────────────────────────
        "approx_sync":           True,
        "queue_size":            10,
        # ── feature detector (ORB is fast; works well on textured maze walls) ─
        "Vis/FeatureType":       "9",    # 9 = ORB
        "Vis/MaxFeatures":       "1000",
        "Vis/MinInliers":        "15",
        "Vis/InlierDistance":    "0.1",
        "Vis/EstimationType":    "1",    # 1 = PnP (best for RGB-D)
        # ── depth filtering ──────────────────────────────────────────────────
        "RGBD/DepthMax":         "8.0",  # JetBot camera far-clip is 10 m
        "RGBD/DepthMin":         "0.15",
        # ── odometry robustness ──────────────────────────────────────────────
        "Odom/Strategy":         "0",    # 0 = F2M (frame-to-local-map), more robust
        "OdomF2M/MaxSize":       "1000",
        "Odom/ResetCountdown":   "0",
        "Odom/GuessMotion":      "true",
        # ── SLAM / loop closure ──────────────────────────────────────────────
        "RGBD/ProximityBySpace":     "true",
        "RGBD/AngularUpdate":        "0.01",  # rad – update map every ~0.5 deg
        "RGBD/LinearUpdate":         "0.01",  # m   – update map every 1 cm
        "Rtabmap/TimeThr":           "700",   # ms budget per SLAM iteration
        "Mem/IncrementalMemory":     "true",
        "Mem/InitWMWithAllNodes":    "false",
        # ── occupancy grid ───────────────────────────────────────────────────
        "Grid/Sensor":               "1",     # 1 = from depth sensor
        "Grid/RayTracing":           "true",
        "Grid/3D":                   "false",
        "Grid/RangeMax":             "5.0",
        # ── misc ─────────────────────────────────────────────────────────────
        "use_sim_time":              use_sim_time,
        "wait_for_transform":        "0.2",
    }


# ──────────────────────────────────────────────────────────────────────────────
# OpaqueFunction – runs after all LaunchConfigurations are resolved
# ──────────────────────────────────────────────────────────────────────────────

def _launch_setup(context, *args, **kwargs):
    pkg_share  = get_package_share_directory("ntu_robotsim")
    ros_gz_pkg = get_package_share_directory("ros_gz_sim")

    # ── resolve launch args ──────────────────────────────────────────────────
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context) == "true"
    viz          = LaunchConfiguration("viz").perform(context)          == "true"
    rviz_on      = LaunchConfiguration("rviz").perform(context)         == "true"
    localize     = LaunchConfiguration("localize").perform(context)     == "true"
    namespace    = "atlas"

    # ── topic names (namespaced) ─────────────────────────────────────────────
    rgb_topic        = f"/{namespace}/rgbd_camera/image"
    depth_topic      = f"/{namespace}/rgbd_camera/depth_image"
    camera_info      = f"/{namespace}/rgbd_camera/camera_info"
    odom_out_topic   = f"/{namespace}/vo_odom"

    # ── 1. Gazebo simulation ──────────────────────────────────────────────────
    gz_world = os.path.join(pkg_share, "worlds", "cwmaze", "cwmazenew.sdf")
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_pkg, "launch", "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": gz_world + " -r -v 4"}.items(),
    )

    # ── 2. Spawn robot ────────────────────────────────────────────────────────
    spawn_cfg_path = os.path.join(
        pkg_share, "config", "single_robot_maze_sim.yaml"
    )
    with open(spawn_cfg_path, "r") as fh:
        sim_cfg = yaml.safe_load(fh)
    spawn_params = sim_cfg["spawn_robot"]["ros__parameters"]
    # booleans → strings for IncludeLaunchDescription
    spawn_params = {
        k: str(v) if isinstance(v, bool) else v
        for k, v in spawn_params.items()
    }
    spawn_robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, "launch", "spawn_robot.launch.py")
        ),
        launch_arguments=spawn_params.items(),
    )

    # ── 3. ROS-Gazebo bridge ──────────────────────────────────────────────────
    base_bridge_cfg = os.path.join(
        pkg_share, "config", "single_robot_ros_gz_bridge_vo.yaml"
    )
    bridge_cfg_path = _namespace_bridge_config(base_bridge_cfg, namespace)
    ros_gz_bridge = ExecuteProcess(
        cmd=[
            "ros2", "run", "ros_gz_bridge", "parameter_bridge",
            "--ros-args", "-p", f"config_file:={bridge_cfg_path}",
        ],
        output="screen",
    )

    # ── 4. RTAB-Map shared parameters ────────────────────────────────────────
    rtabmap_params = _build_rtabmap_params(use_sim_time)
    db_path = os.path.join(
        os.path.expanduser("~"), ".ros", "rtabmap_atlas.db"
    )

    # Remappings common to both RTAB-Map nodes
    common_remaps = [
        ("rgb/image",         rgb_topic),
        ("rgb/camera_info",   camera_info),
        ("depth/image",       depth_topic),
        ("odom",              odom_out_topic),
    ]

    # ── 5. RTAB-Map odometry node (visual odometry) ───────────────────────────
    #
    #  rgbd_odometry performs frame-to-local-map feature matching using ORB
    #  descriptors and PnP-RANSAC motion estimation.  It publishes:
    #    • nav_msgs/Odometry  on  /atlas/vo_odom
    #    • TF transform       odom → atlas/base_link
    #
    rtabmap_odom_node = Node(
        package="rtabmap_odom",
        executable="rgbd_odometry",
        name="rtabmap_rgbd_odometry",
        output="screen",
        emulate_tty=True,
        parameters=[
            rtabmap_params,
            {
                "publish_tf":        True,
                "guess_frame_id":    "",      # use IMU if available
                "expected_update_rate": 0.0,
            },
        ],
        remappings=common_remaps + [
            ("odom", odom_out_topic),
        ],
    )

    # ── 6. RTAB-Map SLAM node ─────────────────────────────────────────────────
    #
    #  rtabmap builds a graph of keyframes and performs loop-closure detection.
    #  It publishes:
    #    • nav_msgs/OccupancyGrid  on  /map
    #    • TF transform            map → odom
    #
    slam_args = []
    if not localize:
        slam_args.append("--delete_db_on_start")

    rtabmap_slam_node = Node(
        package="rtabmap_slam",
        executable="rtabmap",
        name="rtabmap_slam",
        output="screen",
        emulate_tty=True,
        parameters=[
            rtabmap_params,
            {
                "database_path":         db_path,
                "Mem/IncrementalMemory": "false" if localize else "true",
                "Mem/InitWMWithAllNodes": "true" if localize else "false",
            },
        ],
        remappings=common_remaps + [
            ("grid_map", "/map"),
        ],
        arguments=slam_args,
    )

    # ── 7. VO Monitor node ────────────────────────────────────────────────────
    vo_monitor_node = Node(
        package="ntu_robotsim",
        executable="rtabmap_vo_monitor",
        name="rtabmap_vo_monitor",
        output="screen",
        parameters=[{
            "use_sim_time":      use_sim_time,
            "odom_topic":        odom_out_topic,
            "save_trajectory":   True,
            "trajectory_path":   os.path.join(
                os.path.expanduser("~"), ".ros", "atlas_vo_trajectory.csv"
            ),
        }],
    )

    # ── 8. RTAB-Map visualiser (optional) ────────────────────────────────────
    rtabmapviz_node = Node(
        package="rtabmap_viz",
        executable="rtabmapviz",
        name="rtabmapviz",
        output="screen",
        parameters=[rtabmap_params],
        remappings=common_remaps,
        condition=IfCondition(LaunchConfiguration("viz")),
    )

    # ── 9. RViz2 (optional) ───────────────────────────────────────────────────
    rviz_cfg = os.path.join(pkg_share, "config", "rtabmap_vo_rviz.rviz")
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_cfg] if os.path.isfile(rviz_cfg) else [],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    return [
        SetParameter(name="use_sim_time", value=use_sim_time),
        gz_sim,
        spawn_robot,
        ros_gz_bridge,
        rtabmap_odom_node,
        rtabmap_slam_node,
        vo_monitor_node,
        rtabmapviz_node,
        rviz_node,
    ]


# ──────────────────────────────────────────────────────────────────────────────
# LaunchDescription
# ──────────────────────────────────────────────────────────────────────────────

def generate_launch_description():
    return LaunchDescription([
        # ── declare launch arguments ─────────────────────────────────────────
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="true",
            description="Use /clock from Gazebo as time source",
        ),
        DeclareLaunchArgument(
            "viz",
            default_value="false",
            description="Launch the RTAB-Map 3-D visualiser (rtabmapviz)",
        ),
        DeclareLaunchArgument(
            "rviz",
            default_value="false",
            description="Launch RViz2 with the VO display config",
        ),
        DeclareLaunchArgument(
            "localize",
            default_value="false",
            description=(
                "If true, localise against the existing database instead of "
                "building a new map.  The map DB must already exist at "
                "~/.ros/rtabmap_atlas.db"
            ),
        ),
        # ── deferred setup (needs resolved args) ─────────────────────────────
        OpaqueFunction(function=_launch_setup),
    ])
