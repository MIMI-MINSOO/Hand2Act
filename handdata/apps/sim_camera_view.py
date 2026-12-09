"""Camera-aligned virtual robot placement; never physical robot calibration."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def view_aligned_control_rotation(R_control_camera, view_info):
    """Align input image-right with viewer-right while preserving table height."""
    R = np.asarray(R_control_camera, float)
    view_right = np.asarray(view_info["T_sim_camera"], float)[:3, 0]
    raw_right = R[:, 0]
    if min(np.linalg.norm(view_right[:2]), np.linalg.norm(raw_right[:2])) < 1e-6:
        raise ValueError("horizontal input/view right axis is undefined")
    yaw = np.arctan2(view_right[1], view_right[0]) - np.arctan2(raw_right[1], raw_right[0])
    return Rotation.from_euler("z", yaw).as_matrix() @ R


def add_camera_view(spec, T_control_camera, intr, settings):
    T = np.asarray(T_control_camera, float).copy()
    table_z = float(settings["table_z"])
    right_m = float(settings["base_right_m"])
    backoff = float(settings.get("backoff_m", 0.))
    if not np.isfinite([table_z, right_m, backoff]).all() or backoff < 0:
        raise ValueError("camera-view placement must be finite")
    if np.any(np.asarray(intr.dist) != 0):
        raise ValueError("camera-matched view requires zero distortion; distorted rendering is unsupported")
    # The physical control table is z=0, the virtual scene table is z=table_z.
    T[:3, 3] += [0, 0, table_z]
    forward = T[:3, 2]
    if forward[2] >= -1e-6:
        raise ValueError("camera-view optical axis must intersect the table in front of the camera")
    distance = (table_z - T[2, 3]) / forward[2]
    if distance <= 0:
        raise ValueError("camera-view camera must be above the table")
    center = T[:3, 3] + distance * forward
    right = T[:3, 0].copy()
    right[2] = 0
    right /= np.linalg.norm(right)
    base_pos = center + right_m * right
    base_pos[2] = table_z
    front = forward.copy()
    front[2] = 0
    if np.linalg.norm(front) < 1e-6:
        raise ValueError("camera-view horizontal forward is undefined for a vertical optical axis")
    front /= np.linalg.norm(front)
    front = Rotation.from_euler("z", float(settings.get("work_yaw_offset_deg", 0.)),
                               degrees=True).apply(front)
    keep_base = bool(settings.get("keep_base", False))
    if keep_base:
        # Scene objects (cubes/table) are laid out for the MJCF base: front = world +X.
        front = np.array([1., 0., 0.])
    # Nominal NERO home reaches in world +X; turn it into the requested workspace.
    heading = float(np.arctan2(front[1], front[0]))
    R_heading = Rotation.from_euler("z", heading).as_matrix()
    body = spec.body(settings["base_body"])
    if body.parent.name != "world":
        raise ValueError("camera-view base body must be fixed directly in world")
    # The generated NERO is inside a translated/rotated MJCF frame. Body.pos is
    # frame-local even when body.parent is world; convert a world shift to it.
    original = spec.compile()
    base_id = original.body(settings["base_body"]).id
    R_original = Rotation.from_quat(np.roll(original.body_quat[base_id], -1)).as_matrix()
    R_frame = (R_original
               @ Rotation.from_quat(np.roll(body.quat, -1)).as_matrix().T)
    if keep_base:
        base_pos = original.body_pos[base_id].copy()
        base_pos[2] = table_z
    else:
        body.pos = np.asarray(body.pos) + R_frame.T @ (base_pos - original.body_pos[base_id])
        body.quat = np.roll(Rotation.from_matrix(R_frame.T @ R_heading @ R_original).as_quat(), 1)
    nominal_T = T.copy()
    T[:3, 3] -= backoff * forward  # Keep view direction/K; fit the full virtual arm.
    view_mode = "rgb_aligned"
    if settings.get("view_mode") == "first_person":
        back, eye_left, up = [float(settings[k]) for k in ("eye_back_m", "eye_left_m", "eye_up_m")]
        down = np.radians(float(settings["look_down_deg"]))
        if not np.isfinite([back, eye_left, up, down]).all() or not (back > 0 and up > 0 and 0 < down < np.pi / 2):
            raise ValueError("invalid first-person simulation view")
        left = np.cross([0., 0., 1.], front)
        T[:3, 3] = base_pos - back * front + eye_left * left + [0., 0., up]
        f = np.cos(down) * front - np.sin(down) * np.array([0., 0., 1.])
        r = -left
        T[:3, :3] = np.column_stack([r, np.cross(f, r), f])
        view_mode = "first_person"
    elif "view_left_deg" in settings:
        angle = np.radians(float(settings["view_left_deg"]))
        elevation = np.radians(float(settings["view_elevation_deg"]))
        distance = float(settings["view_distance_m"])
        if not np.isfinite([angle, elevation, distance]).all() or not (0 < elevation < np.pi / 2 and distance > 0):
            raise ValueError("invalid oblique simulation view")
        left = np.cross([0., 0., 1.], front)
        target = base_pos + .25 * front + [0., 0., .15]
        T[:3, 3] = target + distance * (np.cos(elevation) * (-np.cos(angle) * front + np.sin(angle) * left)
                                       + np.sin(elevation) * np.array([0., 0., 1.]))
        f = (target - T[:3, 3]) / distance
        r = np.cross(f, [0., 0., 1.])
        r /= np.linalg.norm(r)
        T[:3, :3] = np.column_stack([r, np.cross(f, r), f])
        view_mode = "workspace_oblique"
    # Optical axes x right/y down/z forward -> OpenGL x right/y up/z backward.
    R_gl = T[:3, :3] @ np.diag([1., -1., -1.])
    quat = np.roll(Rotation.from_matrix(R_gl).as_quat(), 1)
    camera = spec.worldbody.add_camera(name="d415_rgb_view", pos=T[:3, 3], quat=quat)
    camera.resolution = [intr.width, intr.height]
    camera.sensor_size = [intr.width, intr.height]  # Arbitrary common length unit.
    camera.focal_pixel = [intr.K[0, 0], intr.K[1, 1]]
    # MuJoCo principal offsets define the frustum center, opposite pixel offsets.
    camera.principal_pixel = [intr.width / 2 - intr.K[0, 2], intr.height / 2 - intr.K[1, 2]]
    camera.ipd = 0  # A single RGB viewpoint, not binocular eye offsets.
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, intr.width)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, intr.height)
    return {"camera": camera.name, "T_sim_camera": T.tolist(),
            "T_sim_rgb_camera_nominal": nominal_T.tolist(), "camera_backoff_m": backoff,
            "intrinsics_K": intr.K.tolist(), "resolution": [intr.width, intr.height],
            "robot_base_position_sim_m": base_pos.tolist(), "base_right_m": right_m,
            "robot_work_forward_sim": front.tolist(), "robot_work_heading_rad": heading,
            "view_mode": view_mode,
            "keep_base": keep_base, "work_yaw_offset_deg": float(settings.get("work_yaw_offset_deg", 0.)),
            "view_left_deg": settings.get("view_left_deg"),
            "table_z_m": table_z,
            "interpretation": "camera-aligned virtual placement; not measured camera-to-robot calibration"}
