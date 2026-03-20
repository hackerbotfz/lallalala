#!/usr/bin/env python3
"""
rtabmap_vo_monitor.py
=====================
Task 9 – Visual Odometry Monitor Node

Purpose
-------
This node sits alongside RTAB-Map and provides three services:

  1. **Live diagnostics** – subscribes to the VO odometry output and logs
     per-frame speed, rotation rate, and covariance norms so drift can be
     spotted in real time.

  2. **Trajectory recording** – every published pose is appended to a CSV
     file so the path can be plotted offline (e.g. in Python / Excel).

  3. **Ground-truth comparison** – if the simulation ground-truth odometry
     is available (/atlas/odom_ground_truth), the node computes and logs the
     absolute translational error (ATE) between the VO estimate and ground
     truth, giving a quantitative accuracy figure for the report.

Topics subscribed
-----------------
  /atlas/vo_odom          (nav_msgs/Odometry)  – RTAB-Map VO output
  /atlas/odom_ground_truth (nav_msgs/Odometry) – Gazebo ground truth

Topics published
----------------
  /atlas/vo_diagnostics   (std_msgs/String)    – JSON diagnostic string

Parameters
----------
  odom_topic       (str)  default: /atlas/vo_odom
  gt_topic         (str)  default: /atlas/odom_ground_truth
  save_trajectory  (bool) default: True
  trajectory_path  (str)  default: ~/.ros/atlas_vo_trajectory.csv
  log_interval     (int)  default: 30   (frames between console logs)
"""

import csv
import json
import math
import os
import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped


# ──────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────────────

def _quat_to_yaw(ox: float, oy: float, oz: float, ow: float) -> float:
    """Extract yaw (rotation about z) from a quaternion."""
    siny_cosp = 2.0 * (ow * oz + ox * oy)
    cosy_cosp = 1.0 - 2.0 * (oy * oy + oz * oz)
    return math.atan2(siny_cosp, cosy_cosp)


def _pose_distance(msg_a: Odometry, msg_b: Odometry) -> float:
    """Euclidean distance between the positions of two Odometry messages."""
    dx = msg_a.pose.pose.position.x - msg_b.pose.pose.position.x
    dy = msg_a.pose.pose.position.y - msg_b.pose.pose.position.y
    dz = msg_a.pose.pose.position.z - msg_b.pose.pose.position.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _translation_error(vo_msg: Odometry, gt_msg: Odometry) -> float:
    """
    Absolute translational error (ATE) between a VO pose and the
    corresponding ground-truth pose, in metres.
    """
    return _pose_distance(vo_msg, gt_msg)


def _pose_to_row(stamp_sec: float, odom: Odometry) -> list:
    """
    Flatten an Odometry message into a flat list suitable for CSV output.
    Columns: timestamp, x, y, z, qx, qy, qz, qw, yaw_deg
    """
    p = odom.pose.pose.position
    q = odom.pose.pose.orientation
    yaw_deg = math.degrees(_quat_to_yaw(q.x, q.y, q.z, q.w))
    return [
        f"{stamp_sec:.6f}",
        f"{p.x:.6f}", f"{p.y:.6f}", f"{p.z:.6f}",
        f"{q.x:.6f}", f"{q.y:.6f}", f"{q.z:.6f}", f"{q.w:.6f}",
        f"{yaw_deg:.3f}",
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Node
# ──────────────────────────────────────────────────────────────────────────────

class RTABMapVOMonitor(Node):
    """
    Monitors RTAB-Map visual odometry quality and records the trajectory.

    Design notes
    ~~~~~~~~~~~~
    * The node never blocks the main thread – all work is done in subscription
      callbacks or the periodic timer callback.
    * Ground-truth comparison uses a simple nearest-timestamp lookup; no
      interpolation is performed so the error estimate is slightly optimistic
      when the two streams are not perfectly synchronised.
    * The CSV is flushed to disk every ``_FLUSH_INTERVAL`` frames so data is
      not lost if the node is killed mid-run.
    """

    _CSV_HEADER = [
        "timestamp_sec",
        "x", "y", "z",
        "qx", "qy", "qz", "qw",
        "yaw_deg",
    ]
    _FLUSH_INTERVAL = 50   # flush CSV every N frames

    def __init__(self):
        super().__init__("rtabmap_vo_monitor")

        # ── parameters ───────────────────────────────────────────────────────
        self.declare_parameter("odom_topic",
                               "/atlas/vo_odom")
        self.declare_parameter("gt_topic",
                               "/atlas/odom_ground_truth")
        self.declare_parameter("save_trajectory", True)
        self.declare_parameter("trajectory_path",
                               os.path.join(os.path.expanduser("~"),
                                            ".ros",
                                            "atlas_vo_trajectory.csv"))
        self.declare_parameter("log_interval", 30)

        odom_topic      = self.get_parameter("odom_topic").value
        gt_topic        = self.get_parameter("gt_topic").value
        self._save_traj = self.get_parameter("save_trajectory").value
        traj_path       = self.get_parameter("trajectory_path").value
        self._log_every = self.get_parameter("log_interval").value

        # ── state ─────────────────────────────────────────────────────────────
        self._frame_count:  int                    = 0
        self._prev_odom:    Optional[Odometry]     = None
        self._prev_sec:     Optional[float]        = None
        self._gt_buffer:    list[Odometry]         = []   # recent GT poses
        self._gt_buf_max:   int                    = 50
        self._ate_samples:  list[float]            = []
        self._start_wall:   float                  = time.monotonic()
        self._total_dist:   float                  = 0.0  # metres travelled

        # ── trajectory CSV ────────────────────────────────────────────────────
        self._csv_file   = None
        self._csv_writer = None
        if self._save_traj:
            os.makedirs(os.path.dirname(traj_path), exist_ok=True)
            self._csv_file   = open(traj_path, "w", newline="")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(self._CSV_HEADER)
            self.get_logger().info(f"Trajectory CSV → {traj_path}")

        # ── publishers ───────────────────────────────────────────────────────
        self._diag_pub = self.create_publisher(
            String, "/atlas/vo_diagnostics", 10
        )

        # ── subscriptions ─────────────────────────────────────────────────────
        self.create_subscription(
            Odometry, odom_topic, self._vo_callback, 10
        )
        self.create_subscription(
            Odometry, gt_topic, self._gt_callback, 10
        )

        # ── summary timer (every 10 s) ────────────────────────────────────────
        self.create_timer(10.0, self._summary_callback)

        self.get_logger().info(
            f"RTABMapVOMonitor started\n"
            f"  VO odom  :  {odom_topic}\n"
            f"  GT odom  :  {gt_topic}\n"
            f"  CSV save :  {self._save_traj}"
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _gt_callback(self, msg: Odometry):
        """Buffer the most recent ground-truth poses for ATE computation."""
        self._gt_buffer.append(msg)
        if len(self._gt_buffer) > self._gt_buf_max:
            self._gt_buffer.pop(0)

    def _vo_callback(self, msg: Odometry):
        """Main callback: diagnostics, CSV, ATE."""
        stamp_sec = (
            msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        )

        # ── inter-frame metrics ───────────────────────────────────────────────
        lin_speed   = 0.0
        ang_speed   = 0.0
        frame_dist  = 0.0

        if self._prev_odom is not None and self._prev_sec is not None:
            dt = stamp_sec - self._prev_sec
            if dt > 1e-6:
                frame_dist = _pose_distance(msg, self._prev_odom)
                self._total_dist += frame_dist
                lin_speed = frame_dist / dt

                prev_yaw = _quat_to_yaw(
                    self._prev_odom.pose.pose.orientation.x,
                    self._prev_odom.pose.pose.orientation.y,
                    self._prev_odom.pose.pose.orientation.z,
                    self._prev_odom.pose.pose.orientation.w,
                )
                curr_yaw = _quat_to_yaw(
                    msg.pose.pose.orientation.x,
                    msg.pose.pose.orientation.y,
                    msg.pose.pose.orientation.z,
                    msg.pose.pose.orientation.w,
                )
                dyaw = curr_yaw - prev_yaw
                # wrap to (-pi, pi)
                dyaw = math.atan2(math.sin(dyaw), math.cos(dyaw))
                ang_speed = abs(dyaw) / dt

        # ── pose covariance norm (indicator of VO confidence) ─────────────────
        cov_norm = float(np.linalg.norm(msg.pose.covariance))

        # ── ATE vs ground truth ───────────────────────────────────────────────
        ate = None
        if self._gt_buffer:
            # find the GT message whose timestamp is nearest to this VO msg
            nearest_gt = min(
                self._gt_buffer,
                key=lambda m: abs(
                    (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
                    - stamp_sec
                ),
            )
            ate = _translation_error(msg, nearest_gt)
            self._ate_samples.append(ate)

        # ── periodic console log ──────────────────────────────────────────────
        self._frame_count += 1
        if self._frame_count % self._log_every == 0:
            ate_str = f"{ate:.4f} m" if ate is not None else "N/A"
            self.get_logger().info(
                f"[VO Monitor] frame={self._frame_count:5d} | "
                f"pos=({msg.pose.pose.position.x:+.3f}, "
                f"{msg.pose.pose.position.y:+.3f}) m | "
                f"yaw={math.degrees(_quat_to_yaw(msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w)):+.1f}° | "
                f"speed={lin_speed:.3f} m/s | "
                f"cov_norm={cov_norm:.4f} | "
                f"ATE={ate_str}"
            )

        # ── publish diagnostic JSON ───────────────────────────────────────────
        diag = {
            "frame":       self._frame_count,
            "timestamp":   stamp_sec,
            "x":           msg.pose.pose.position.x,
            "y":           msg.pose.pose.position.y,
            "z":           msg.pose.pose.position.z,
            "yaw_deg":     math.degrees(
                _quat_to_yaw(
                    msg.pose.pose.orientation.x,
                    msg.pose.pose.orientation.y,
                    msg.pose.pose.orientation.z,
                    msg.pose.pose.orientation.w,
                )
            ),
            "lin_speed_mps":  lin_speed,
            "ang_speed_rps":  ang_speed,
            "cov_norm":       cov_norm,
            "ate_m":          ate,
            "total_dist_m":   self._total_dist,
        }
        self._diag_pub.publish(String(data=json.dumps(diag)))

        # ── CSV append ────────────────────────────────────────────────────────
        if self._csv_writer is not None:
            self._csv_writer.writerow(_pose_to_row(stamp_sec, msg))
            if self._frame_count % self._FLUSH_INTERVAL == 0:
                self._csv_file.flush()

        # ── update reference ──────────────────────────────────────────────────
        self._prev_odom = msg
        self._prev_sec  = stamp_sec

    def _summary_callback(self):
        """Periodic summary printed every 10 seconds."""
        elapsed = time.monotonic() - self._start_wall
        mean_ate = (
            float(np.mean(self._ate_samples))
            if self._ate_samples
            else float("nan")
        )
        rmse_ate = (
            float(np.sqrt(np.mean(np.square(self._ate_samples))))
            if self._ate_samples
            else float("nan")
        )
        self.get_logger().info(
            f"\n{'='*60}\n"
            f"  VO Summary  ({elapsed:.1f} s elapsed)\n"
            f"  Frames processed : {self._frame_count}\n"
            f"  Total distance   : {self._total_dist:.3f} m\n"
            f"  Mean ATE         : {mean_ate:.4f} m\n"
            f"  RMSE ATE         : {rmse_ate:.4f} m\n"
            f"{'='*60}"
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def destroy_node(self):
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
        super().destroy_node()


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    rclpy_init = False
    node = None
    try:
        rclpy.init()
        rclpy_init = True
        node = RTABMapVOMonitor()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy_init:
            rclpy.shutdown()


if __name__ == "__main__":
    main()
