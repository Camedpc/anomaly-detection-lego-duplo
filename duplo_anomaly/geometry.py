"""Where the wrist camera is for given joint angles of the SO-101 arm: URDF forward kinematics + the measured hand-eye
transform (arm/handeye.json), and the wrist camera's lens (inspect360/camera.py). Only what the scan analysis needs.

    cam                 the 640x480 wrist camera (pinhole + distortion)
    cam_pose(q)         4x4 pose of the camera in the robot base frame (metres) for q = {joint: radians}
    JOINTS              the five arm joints, in the order of sweep_states.npy columns 8-12
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from inspect360.camera import Camera

HERE = Path(__file__).resolve().parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def _rpy_to_R(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx  # URDF: fixed-axis roll, pitch, yaw


def _T(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).ravel()
    return T


class URDFChain:
    """Serial chain from ``base`` to ``tip`` parsed from a URDF (revolute + fixed joints)."""

    def __init__(self, urdf: Path, base: str = "base_link", tip: str = "gripper_link") -> None:
        joints = {}
        for j in ET.parse(urdf).getroot().findall("joint"):
            origin = j.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            axis = j.find("axis")
            joints[j.find("child").get("link")] = {
                "name": j.get("name"),
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "origin": _T(_rpy_to_R(*rpy), xyz),
                "axis": np.array([float(v) for v in (axis.get("xyz") if axis is not None else "0 0 1").split()]),
            }
        chain, link = [], tip
        while link != base:
            if link not in joints:
                raise ValueError(f"No path from {base} to {tip} in {urdf}")
            chain.append(joints[link])
            link = joints[link]["parent"]
        self.chain = chain[::-1]

    def fk(self, q: dict[str, float]) -> np.ndarray:
        """Pose of ``tip`` in ``base`` for joint angles ``q`` (radians)."""
        T = np.eye(4)
        for j in self.chain:
            T = T @ j["origin"]
            if j["type"] in ("revolute", "continuous"):
                rvec = j["axis"] / np.linalg.norm(j["axis"]) * q[j["name"]]
                T = T @ _T(cv2.Rodrigues(rvec)[0], [0, 0, 0])
        return T


CHAIN = URDFChain(HERE / "arm" / "so101_new_calib.urdf", tip="gripper_link")
T_GC = np.array(json.load(open(HERE / "arm" / "handeye.json"))["T_gripper_camera"]["matrix"])
cam = Camera.wrist_640x480()


def cam_pose(q: dict[str, float]) -> np.ndarray:
    return CHAIN.fk(q) @ T_GC
