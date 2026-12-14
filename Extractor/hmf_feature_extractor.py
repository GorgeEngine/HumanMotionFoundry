#!/usr/bin/env python3
"""Human Motion Foundry Feature Extractor v5.2.1: rich motion features from retargeted Actions.

Run this from Blender 3.6+ with the batch-retarget master .blend open, using
Blender's Scripting workspace. It can also run in background mode against a
master .blend (see the usage notes printed below).

The extractor does NOT import the individual animation FBXs. It evaluates the
retargeted Actions in the master .blend so that bone pose and armature-object
root motion are sampled from the same source of truth.

Outputs (under PROJECT_ROOT/Retargeted/Features by default):
  Clips/<clip_id>.npz          rich per-frame features for each clip
  MotionDatabase.npz           concatenated searchable rows + source indices
  feature_schema.json          names, units, conventions, normalization data
  extraction_report.json      per-clip diagnostics and extraction status
  ContactEvents/<clip_id>.json heel/ball touch intervals and footfall onsets

Coordinate convention:
  Blender world: Z up; the world ground plane is XY.
  Target armature local space: Y up; the local ground plane is XZ.
  The target rig faces local +Z; anatomical right is local -X for this rig.
  Joint positions and evaluated bone-tail endpoints are stored in armature,
  local, and world spaces. Foot/toe tail sampling is validated before any
  contact, floor, balance, or gait features are computed.
  Root-relative future trajectory is expressed in the current root frame.
  Quaternions are stored as (w, x, y, z).

Important calibration:
  FORWARD_AXIS_LOCAL, RIGHT_AXIS_LOCAL, and LOCAL_UP_AXIS describe the target
  rig's local basis. Defaults are +Z forward, -X right, and +Y up. If the
  target skeleton changes, recalibrate all three axes together.

This script is deliberately feature-rich, but it preserves raw feature groups
separately. Runtime feature weights and final search representation should be
tuned using gameplay tests rather than treating every feature as equally useful.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

# =============================================================================
# USER CONFIGURATION
# =============================================================================

def get_current_script_path():
    """Return this saved script's absolute path in Blender or CLI execution."""
    # Blender Text Editor: use the external text block filepath when available.
    space = getattr(bpy.context, "space_data", None)
    if space is not None and getattr(space, "type", None) == "TEXT_EDITOR":
        text_block = getattr(space, "text", None)
        if text_block is not None and text_block.filepath:
            return os.path.abspath(bpy.path.abspath(text_block.filepath))
        print("[HMF FEATURES] Extractor is an unsaved internal Blender text block.")
        return None

    # External script / Blender background mode.
    if "__file__" in globals():
        return os.path.abspath(__file__)
    return None


def find_project_root(script_path):
    """Find the project root above Extractor/ by its expected sibling folders."""
    if not script_path:
        raise RuntimeError(
            "Cannot determine the extractor script location. Save "
            "hmf_feature_extractor.py inside HumanMotionFoundry/Extractor/."
        )

    script_dir = Path(script_path).resolve().parent
    for candidate in (script_dir, *script_dir.parents):
        required_dirs = ("Corrected", "Retargeter", "Retargeted")
        if all((candidate / name).is_dir() for name in required_dirs):
            return candidate

    raise FileNotFoundError(
        f"Could not locate HumanMotionFoundry root from {script_path}. "
        "Expected an ancestor containing Corrected/, Retargeter/, and Retargeted/."
    )


# Keep this script in HumanMotionFoundry/Extractor/. The project root is
# discovered automatically, so no machine-specific Windows path is required.
SCRIPT_PATH = get_current_script_path()
PROJECT_ROOT = find_project_root(SCRIPT_PATH)

# If the master .blend is already open, leave this as None. For background
# execution, pass the master .blend to Blender before --python (see below).
MASTER_BLEND = None

RETARGETED_DIR = PROJECT_ROOT / "Retargeted"
OUTPUT_ROOT = RETARGETED_DIR / "Features"
CLIP_OUTPUT_DIR = OUTPUT_ROOT / "Clips"
CONTACT_OUTPUT_DIR = OUTPUT_ROOT / "ContactEvents"

# Target rig identification. Names are matched after removing namespaces.
REQUIRED_BONES = ("Hips", "Head")

# Character axes in armature-object local coordinates. The imported target
# rig retains the source character convention: local Y is up and local +Z is
# forward. Its left leg is on +X, so anatomical right is explicitly -X. If the
# target skeleton changes, recalibrate all three axes together.
FORWARD_AXIS_LOCAL = (0.0, 0.0, 1.0)
RIGHT_AXIS_LOCAL = (-1.0, 0.0, 0.0)
LOCAL_UP_AXIS = (0.0, 1.0, 0.0)

# Blender world is Z-up. Calibrate one shared ground plane from the neutral
# idle clip, whose feet are expected to be planted. Set this to a known world
# height in metres to override automatic calibration.
GROUND_PLANE_Z_WORLD_M = None
GROUND_CALIBRATION_CLIP_ID = "01_idle_neutral"
GROUND_CALIBRATION_PERCENTILE = 2.0

# Motion matching trajectory horizons. At 30 FPS these are 6, 12, 18, 24, 30 frames.
TRAJECTORY_HORIZONS_SECONDS = (0.2, 0.4, 0.6, 0.8, 1.0)
PAST_HORIZONS_SECONDS = (0.1, 0.2, 0.4)

# A frame is searchable only if every requested future horizon exists.
REQUIRE_FULL_FUTURE_TRAJECTORY = True

# Do not publish a combined database from an incomplete extraction. Per-clip
# diagnostics are still written to extraction_report.json when any Action fails.
REQUIRE_ALL_ACTIONS_SUCCESS = True

# Contact inference v5.2. This is a kinematic ground-touch annotation, not a
# foot-plant or foot-lock solver. A marker enters touch at the lower threshold
# and leaves at the upper threshold. Brief touches are retained; no minimum
# duration, stationary-anchor or horizontal-drift test can reject a touch.
CONTACT_TOUCH_ENTER_HEIGHT_M = 0.040
CONTACT_TOUCH_EXIT_HEIGHT_M = 0.060
CONTACT_SMOOTHING_RADIUS_FRAMES = 1
CONTACT_GAP_BRIDGE_FRAMES = 1
# Heel-to-ball hand-offs can contain a tiny gap even when the foot remains in
# one support episode. Bridge only at the side-union level so marker channels
# remain faithful to their own trajectories.
FOOT_TOUCH_GAP_BRIDGE_FRAMES = 2
# Footfall aggregation is separate from marker touch detection. Nearby same-foot
# marker intervals (heel/ball hand-offs) are grouped into one step event.
FOOTFALL_CLUSTER_GAP_FRAMES = FOOT_TOUCH_GAP_BRIDGE_FRAMES
FOOTFALL_GRAZE_SUPPRESS_GAP_FRAMES = 5

# Skeleton-dependent virtual contact markers. Coordinates are in the local
# coordinate system of the named foot pose bone (Blender armature units).
# These were calibrated once against the HMF YBot rest-pose surface and then
# stored here. Runtime extraction transforms these points using the evaluated
# foot-bone pose matrix; no render mesh, vertex groups or skinning are accessed.
# A different skeleton needs its own RigProfile; a visual mesh replacement on
# this same skeleton does not invalidate these coordinates or the database.
RIG_CONTACT_PROFILE_ID = "HMF_YBot_Alpha_v1"
RIG_CONTACT_MARKERS_LOCAL = {
    "left": {
        "bone": "LeftFoot",
        "heel": (0.552, -0.093, -10.786),
        "ball": (-1.699, 13.480, -4.582),
    },
    "right": {
        "bone": "RightFoot",
        "heel": (-0.552, -0.093, -10.786),
        "ball": (1.699, 13.480, -4.582),
    },
}

# Feature-vector scaling. Robust scaling is less sensitive to unusual stumble clips.
NORMALIZATION_EPSILON = 1.0e-6
NORMALIZATION_CLIP = 8.0
MAX_TURN_RADIUS_M = 50.0
MAX_PATH_CURVATURE_PER_M = 2.0
MAX_STOPPING_DISTANCE_M = 30.0

# If True, include all deform bones. Otherwise only the core semantic joints below.
INCLUDE_ALL_DEFORM_BONES = True

# Blender actions created by the batch retargeter are named HMF_<clip_id>.
ACTION_PREFIX = "HMF_"

# Search feature groups and default relative weights. These are initial design
# priors, not trained weights. The full raw groups are exported regardless.
SEARCH_GROUP_WEIGHTS = {
    "root_intent": 1.00,
    "pose_position": 0.80,
    "pose_velocity": 0.65,
    "pose_rotation": 0.35,
    "future_trajectory": 1.25,
    "foot_contact": 0.55,
    "balance": 0.20,
    "gait_phase": 0.15,
}

# Semantic joint set used in the compact nearest-neighbour descriptor.
SEMANTIC_BONES = (
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftArm", "LeftForeArm", "LeftHand",
    "RightArm", "RightForeArm", "RightHand",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
)

# =============================================================================
# GENERAL HELPERS
# =============================================================================


def log(message: str) -> None:
    print(f"[HMF FEATURES] {message}")


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def bone_key(name: str) -> str:
    return name.split(":")[-1].replace(" ", "").replace("_", "").lower()


def find_target_armature():
    required = {bone_key(n) for n in REQUIRED_BONES}
    candidates = []
    for obj in bpy.data.objects:
        if obj.type != "ARMATURE":
            continue
        found = {bone_key(b.name) for b in obj.data.bones}
        if required.issubset(found):
            score = 0
            if any("mixamorig" in b.name.lower() for b in obj.data.bones):
                score += 10
            if obj.name.lower().startswith("hmf"):
                score += 5
            candidates.append((score, obj))
    if not candidates:
        raise RuntimeError(
            "Could not find the target armature. Expected an armature with "
            f"bones {REQUIRED_BONES}. Open the batch-retarget master .blend first."
        )
    candidates.sort(key=lambda item: item[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        names = [obj.name for score, obj in candidates]
        raise RuntimeError(f"Multiple possible target armatures found: {names}")
    return candidates[0][1]


def get_bone_by_key(armature, key: str):
    wanted = bone_key(key)
    for bone in armature.data.bones:
        if bone_key(bone.name) == wanted:
            return bone
    return None


def action_custom(action, key, default=None):
    try:
        return action.get(key, default)
    except Exception:
        return default


def set_action(armature, action) -> None:
    armature.animation_data_create()
    armature.animation_data.action = action
    # Blender 4.4+ uses layered Actions and slots. The batch exporter creates
    # keyframes after assigning the Action, so the Action should have a slot.
    # Explicitly select its first slot when the API exposes one.
    if hasattr(action, "slots") and hasattr(armature.animation_data, "action_slot"):
        try:
            if len(action.slots) > 0:
                armature.animation_data.action_slot = action.slots[0]
        except Exception as exc:
            log(f"Could not explicitly assign Action slot for {action.name}: {exc}")


def action_has_animation(action) -> bool:
    # Legacy Action F-curves (Blender <= 4.3) and layered Action channelbags
    # (Blender 4.4+). The channelbag API is slot-based in newer Blender builds.
    try:
        if len(action.fcurves) > 0:
            return True
    except Exception:
        pass
    try:
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbag"):
                    for slot in action.slots:
                        try:
                            bag = strip.channelbag(slot)
                            if bag is not None and len(bag.fcurves) > 0:
                                return True
                        except Exception:
                            continue
                # Retain compatibility with builds exposing a channelbags collection.
                try:
                    for bag in strip.channelbags:
                        if len(bag.fcurves) > 0:
                            return True
                except Exception:
                    pass
    except Exception:
        pass
    return False


def quat_wxyz(q: Quaternion) -> np.ndarray:
    qn = q.normalized()
    return np.asarray((qn.w, qn.x, qn.y, qn.z), dtype=np.float32)


def quat_delta_angular_velocity(q0: Quaternion, q1: Quaternion, dt: float) -> np.ndarray:
    if dt <= 0.0:
        return np.zeros(3, dtype=np.float32)
    delta = (q1 @ q0.inverted()).normalized()
    if delta.w < 0.0:
        delta = Quaternion((-delta.w, -delta.x, -delta.y, -delta.z))
    axis, angle = delta.to_axis_angle()
    return np.asarray((axis.x, axis.y, axis.z), dtype=np.float32) * (float(angle) / dt)


def finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    if len(values) <= 1 or dt <= 0:
        return out
    out[0] = (values[1] - values[0]) / dt
    out[-1] = (values[-1] - values[-2]) / dt
    if len(values) > 2:
        out[1:-1] = (values[2:] - values[:-2]) / (2.0 * dt)
    return out


def smooth_1d(values: np.ndarray, radius: int = 1) -> np.ndarray:
    if len(values) < 3 or radius <= 0:
        return values.copy()
    kernel = np.ones(radius * 2 + 1, dtype=np.float32)
    kernel /= kernel.sum()
    padded = np.pad(values.astype(np.float32), (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def robust_normalize(matrix: np.ndarray):
    """Global robust scaling; return normalized values, median, scale and IQR.

    ``scale`` is the exact runtime denominator. It can differ from the true
    IQR for constant, binary, sparse, or near-constant channels.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape {matrix.shape}")
    width = matrix.shape[1]
    if matrix.size == 0:
        return (
            matrix.astype(np.float32),
            np.zeros(width, np.float32),
            np.ones(width, np.float32),
            np.zeros(width, np.float32),
        )

    finite = np.isfinite(matrix)
    clean = np.where(finite, matrix, np.nan).astype(np.float64)
    with np.errstate(all="ignore"):
        median = np.nanmedian(clean, axis=0)
        q05 = np.nanpercentile(clean, 5.0, axis=0)
        q25 = np.nanpercentile(clean, 25.0, axis=0)
        q75 = np.nanpercentile(clean, 75.0, axis=0)
        q95 = np.nanpercentile(clean, 95.0, axis=0)
        std = np.nanstd(clean, axis=0)

    median = np.nan_to_num(median, nan=0.0, posinf=0.0, neginf=0.0)
    iqr = np.nan_to_num(q75 - q25, nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.maximum(iqr.copy(), NORMALIZATION_EPSILON)

    for j in range(width):
        col = clean[:, j]
        vals = col[np.isfinite(col)]
        if vals.size == 0:
            median[j], scale[j] = 0.0, 1.0
            continue
        unique = np.unique(vals)
        if unique.size <= 1:
            median[j], scale[j] = float(unique[0]), 1.0
            continue
        is_binary = np.all(np.isclose(unique, 0.0) | np.isclose(unique, 1.0))
        if is_binary:
            median[j], scale[j] = 0.0, 1.0
            continue
        if not np.isfinite(scale[j]) or scale[j] <= NORMALIZATION_EPSILON * 10.0:
            robust_span = float(q95[j] - q05[j]) if np.isfinite(q95[j] - q05[j]) else 0.0
            fallback = robust_span / 2.0
            if fallback <= NORMALIZATION_EPSILON:
                fallback = float(std[j]) if np.isfinite(std[j]) else 0.0
            scale[j] = max(fallback, NORMALIZATION_EPSILON)

    normalized = (clean - median.reshape(1, -1)) / scale.reshape(1, -1)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=NORMALIZATION_CLIP, neginf=-NORMALIZATION_CLIP)
    normalized = np.clip(normalized, -NORMALIZATION_CLIP, NORMALIZATION_CLIP).astype(np.float32)
    return normalized, median.astype(np.float32), scale.astype(np.float32), iqr.astype(np.float32)


def safe_float_array(array) -> np.ndarray:
    return np.asarray(array, dtype=np.float32)


def interpolate_sample(values: np.ndarray, index_float: float) -> np.ndarray:
    lo = int(math.floor(index_float))
    hi = min(lo + 1, len(values) - 1)
    alpha = float(index_float - lo)
    lo = max(0, min(lo, len(values) - 1))
    return values[lo] * (1.0 - alpha) + values[hi] * alpha


def interpolate_matrix(a: Matrix, b: Matrix, alpha: float) -> Matrix:
    """Interpolate an affine transform without linearly blending rotation matrices."""
    t = max(0.0, min(1.0, float(alpha)))
    location = a.to_translation().lerp(b.to_translation(), t)
    rotation = a.to_quaternion().normalized().slerp(b.to_quaternion().normalized(), t)
    scale = a.to_scale().lerp(b.to_scale(), t)
    return Matrix.LocRotScale(location, rotation, scale)


def projected_local_heading(q: Quaternion, forward_axis: Vector, up_axis: Vector):
    """Return signed local-up yaw and flattened forward for a rotation."""
    forward = q @ forward_axis
    forward -= up_axis * forward.dot(up_axis)
    if forward.length_squared < 1.0e-8:
        return 0.0, Vector((0.0, 0.0, 0.0))
    forward.normalize()
    yaw_sin = up_axis.dot(forward_axis.cross(forward))
    yaw_cos = max(-1.0, min(1.0, forward_axis.dot(forward)))
    return math.atan2(yaw_sin, yaw_cos), forward


def extract_clip_id(action) -> str:
    source = str(action_custom(action, "hmf_source_bvh", ""))
    if source:
        stem = Path(source).stem
        if stem.endswith("_rootfixed"):
            stem = stem[:-10]
        return stem
    name = action.name
    return name[len(ACTION_PREFIX):] if name.startswith(ACTION_PREFIX) else name


def get_pose_bones(armature):
    bones = []
    for bone in armature.data.bones:
        if INCLUDE_ALL_DEFORM_BONES and not bone.use_deform:
            continue
        if bone.name not in armature.pose.bones:
            continue
        bones.append(bone)
    if not bones:
        raise RuntimeError("No pose bones were selected for feature extraction.")
    return bones


def build_bone_indices(bones):
    return {bone_key(b.name): i for i, b in enumerate(bones)}


def resolve_semantic_indices(bones):
    lookup = build_bone_indices(bones)
    resolved = {}
    for semantic in SEMANTIC_BONES:
        idx = lookup.get(bone_key(semantic))
        if idx is not None:
            resolved[semantic] = idx
    return resolved


def resolve_foot_indices(bones):
    lookup = build_bone_indices(bones)
    result = {}
    for side in ("Left", "Right"):
        foot = lookup.get(bone_key(f"{side}Foot"))
        toe = lookup.get(bone_key(f"{side}ToeBase"))
        if foot is None:
            # Some rigs label the foot segment as a lower leg/ankle. Do not
            # silently substitute it; foot-contact extraction needs a true foot.
            raise RuntimeError(f"Could not find {side}Foot in deform-bone set.")
        result[side.lower()] = {"foot": foot, "toe": toe}
    return result


def validate_joint_tail_sampling(joint_heads_world, joint_tails_world, bones, action_name="<unknown>"):
    """Fail early when evaluated foot/toe bone endpoints were not sampled.

    PoseBone.head and PoseBone.tail are in armature-object space. The caller
    transforms both through the evaluated armature object's world matrix and
    converts them to metres before invoking this check.
    """
    heads = np.asarray(joint_heads_world, dtype=np.float32)
    tails = np.asarray(joint_tails_world, dtype=np.float32)

    expected_shape = (heads.shape[0], len(bones), 3) if heads.ndim == 3 else None
    if heads.ndim != 3 or heads.shape[2] != 3:
        raise RuntimeError(
            f"{action_name}: joint-head array must have shape (frames, bones, 3); "
            f"received {heads.shape}."
        )
    if tails.shape != expected_shape:
        raise RuntimeError(
            f"{action_name}: joint-tail array shape {tails.shape} does not match "
            f"expected {expected_shape}."
        )
    if heads.shape[0] == 0:
        raise RuntimeError(f"{action_name}: no frames were sampled for bone-tail validation.")
    if not np.all(np.isfinite(heads)):
        raise RuntimeError(f"{action_name}: joint-head positions contain NaN or Inf.")
    if not np.all(np.isfinite(tails)):
        raise RuntimeError(f"{action_name}: joint-tail positions contain NaN or Inf.")

    foot_indices = resolve_foot_indices(bones)
    summary = {}
    min_valid_fraction = 0.98
    min_segment_length_m = 1.0e-3
    nonzero_epsilon_m = 1.0e-7
    degenerate_epsilon_m = 1.0e-4

    for side in ("left", "right"):
        for part in ("foot", "toe"):
            bone_index = foot_indices[side][part]
            if bone_index is None:
                if part == "toe":
                    summary[f"{side}_toe"] = {"present": False}
                    continue
                raise RuntimeError(f"{action_name}: missing required {side} foot bone.")

            head = heads[:, bone_index, :]
            tail = tails[:, bone_index, :]

            # This explicitly catches the previous regression: the output
            # array existed but was never populated, leaving every endpoint 0.
            max_abs_tail = float(np.max(np.abs(tail)))
            if max_abs_tail <= nonzero_epsilon_m:
                raise RuntimeError(
                    f"{action_name}: {side} {part} tail positions are all zero. "
                    "Check the joint_tail_pos_world sampling assignment."
                )

            segment_lengths = np.linalg.norm(tail - head, axis=1)
            finite_lengths = np.isfinite(segment_lengths)
            nondegenerate = finite_lengths & (segment_lengths > degenerate_epsilon_m)
            valid_fraction = float(np.mean(nondegenerate))
            median_length = float(np.median(segment_lengths[finite_lengths])) if np.any(finite_lengths) else 0.0

            if valid_fraction < min_valid_fraction or median_length < min_segment_length_m:
                raise RuntimeError(
                    f"{action_name}: {side} {part} bone geometry is degenerate. "
                    f"Median segment length={median_length:.6f} m, "
                    f"non-degenerate frames={valid_fraction:.1%}."
                )

            entry = {
                "present": True,
                "bone_name": str(bones[bone_index].name),
                "median_segment_length_m": median_length,
                "min_segment_length_m": float(np.min(segment_lengths[finite_lengths])),
                "max_segment_length_m": float(np.max(segment_lengths[finite_lengths])),
                "nondegenerate_frame_fraction": valid_fraction,
                "tail_max_abs_coordinate_m": max_abs_tail,
            }
            summary[f"{side}_{part}"] = entry
            log(
                f"Tail validation {side} {part}: "
                f"median length={median_length:.4f} m, "
                f"valid frames={valid_fraction:.1%}"
            )

    return summary

# =============================================================================
# ACTION SAMPLING
# =============================================================================


def sample_action(armature, action, bones, fps: int, frame_start: int, frame_end: int, base_world: Matrix):
    scene = bpy.context.scene
    scene.render.fps = int(fps)
    scene.render.fps_base = 1.0
    scene.frame_start = int(frame_start)
    scene.frame_end = int(frame_end)
    set_action(armature, action)

    base_world = base_world.copy()
    base_inverse = base_world.inverted_safe()
    base_rotation = base_world.to_quaternion().normalized()
    scene_unit_scale = float(scene.unit_settings.scale_length or 1.0)
    object_scale = base_world.to_scale()
    armature_scale = np.asarray((object_scale.x, object_scale.y, object_scale.z), np.float32)
    if not np.all(np.isfinite(armature_scale)) or np.any(np.abs(armature_scale) < 1.0e-8):
        raise RuntimeError(f"Invalid armature object scale: {tuple(armature_scale)}")
    armature_space_to_m = scene_unit_scale * armature_scale

    n = frame_end - frame_start + 1
    bone_count = len(bones)
    names = [bone.name for bone in bones]

    root_pos_world = np.zeros((n, 3), np.float32)
    root_displacement_from_base = np.zeros((n, 3), np.float32)
    root_rot_world_q = np.zeros((n, 4), np.float32)
    joint_pos_arm = np.zeros((n, bone_count, 3), np.float32)
    joint_rot_arm_q = np.zeros((n, bone_count, 4), np.float32)
    joint_pos_world = np.zeros((n, bone_count, 3), np.float32)
    joint_tail_pos_world = np.zeros((n, bone_count, 3), np.float32)
    joint_rot_world_q = np.zeros((n, bone_count, 4), np.float32)
    joint_local_pos = np.zeros((n, bone_count, 3), np.float32)
    joint_local_rot_q = np.zeros((n, bone_count, 4), np.float32)
    joint_local_scale = np.zeros((n, bone_count, 3), np.float32)
    contact_marker_positions_world = np.zeros((n, 2, 2, 3), np.float32)

    bone_name_lookup = {bone_key(b.name): i for i, b in enumerate(bones)}
    contact_marker_bone_indices = {}
    for side_i, side in enumerate(("left", "right")):
        profile_bone = RIG_CONTACT_MARKERS_LOCAL[side]["bone"]
        profile_index = bone_name_lookup.get(bone_key(profile_bone))
        if profile_index is None:
            raise RuntimeError(
                f"Rig profile {RIG_CONTACT_PROFILE_ID} requires deform bone "
                f"{profile_bone}, but it is not present in the sampled skeleton. "
                "Create or select a compatible RigProfile; do not fall back to "
                "the old ankle-to-toe heuristic."
            )
        contact_marker_bone_indices[profile_index] = (side_i, side)

    root_matrices = []
    root_quaternions = []
    root_positions = []

    depsgraph = bpy.context.evaluated_depsgraph_get()
    for sample_i, frame in enumerate(range(frame_start, frame_end + 1)):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        arm_eval = armature.evaluated_get(depsgraph)
        armature_world = arm_eval.matrix_world.copy()
        root_delta = armature_world @ base_inverse
        root_matrices.append(armature_world)
        root_pos = armature_world.to_translation()
        root_q = armature_world.to_quaternion().normalized()
        root_positions.append(root_pos.copy())
        root_quaternions.append(root_q.copy())
        root_pos_world[sample_i] = np.asarray((root_pos.x, root_pos.y, root_pos.z), np.float32) * scene_unit_scale
        root_displacement = root_delta.to_translation()
        root_displacement_from_base[sample_i] = np.asarray((root_displacement.x, root_displacement.y, root_displacement.z), np.float32) * scene_unit_scale
        root_rot_world_q[sample_i] = quat_wxyz(root_q)

        for bone_i, bone in enumerate(bones):
            pb = arm_eval.pose.bones.get(bone.name)
            if pb is None:
                raise RuntimeError(f"Evaluated pose is missing bone {bone.name}")
            # Pose matrix is in armature-object space; matrix_basis is the
            # local animation transform relative to the parent/rest hierarchy.
            pose_m = pb.matrix.copy()
            basis_m = pb.matrix_basis.copy()
            p = pose_m.to_translation()
            rq = pose_m.to_quaternion().normalized()
            lp = basis_m.to_translation()
            lq = basis_m.to_quaternion().normalized()
            ls = basis_m.to_scale()
            world_m = arm_eval.matrix_world @ pose_m
            marker_binding = contact_marker_bone_indices.get(bone_i)
            if marker_binding is not None:
                side_i, side_name = marker_binding
                for marker_i, marker_name in enumerate(("heel", "ball")):
                    marker_local = Vector(RIG_CONTACT_MARKERS_LOCAL[side_name][marker_name])
                    marker_armature = pose_m @ marker_local
                    marker_world = arm_eval.matrix_world @ marker_armature
                    contact_marker_positions_world[sample_i, side_i, marker_i] = (
                        np.asarray((marker_world.x, marker_world.y, marker_world.z), np.float32)
                        * scene_unit_scale
                    )
            wp = world_m.to_translation()
            wq = world_m.to_quaternion().normalized()
            tail_world = arm_eval.matrix_world @ pb.tail

            joint_pos_arm[sample_i, bone_i] = np.asarray((p.x, p.y, p.z), np.float32) * armature_space_to_m
            joint_rot_arm_q[sample_i, bone_i] = quat_wxyz(rq)
            joint_pos_world[sample_i, bone_i] = np.asarray((wp.x, wp.y, wp.z), np.float32) * scene_unit_scale
            joint_tail_pos_world[sample_i, bone_i] = (
                np.asarray((tail_world.x, tail_world.y, tail_world.z), dtype=np.float32)
                * scene_unit_scale
            )
            joint_rot_world_q[sample_i, bone_i] = quat_wxyz(wq)
            joint_local_pos[sample_i, bone_i] = np.asarray((lp.x, lp.y, lp.z), np.float32) * armature_space_to_m
            joint_local_rot_q[sample_i, bone_i] = quat_wxyz(lq)
            joint_local_scale[sample_i, bone_i] = (ls.x, ls.y, ls.z)

    tail_sampling_validation = validate_joint_tail_sampling(
        joint_pos_world,
        joint_tail_pos_world,
        bones,
        action_name=action.name,
    )

    dt = 1.0 / float(fps)
    root_velocity_world = finite_difference(root_pos_world, dt)
    root_acceleration_world = finite_difference(root_velocity_world, dt)
    root_angular_velocity_world = np.zeros((n, 3), np.float32)
    root_angular_acceleration_world = np.zeros((n, 3), np.float32)
    for i in range(1, n):
        root_angular_velocity_world[i] = quat_delta_angular_velocity(root_quaternions[i - 1], root_quaternions[i], dt)
    if n > 1:
        root_angular_velocity_world[0] = root_angular_velocity_world[1]
    root_angular_acceleration_world = finite_difference(root_angular_velocity_world, dt)

    joint_velocity_arm = finite_difference(joint_pos_arm, dt)
    joint_acceleration_arm = finite_difference(joint_velocity_arm, dt)
    joint_velocity_world = finite_difference(joint_pos_world, dt)
    joint_acceleration_world = finite_difference(joint_velocity_world, dt)
    joint_local_velocity = finite_difference(joint_local_pos, dt)
    joint_local_acceleration = finite_difference(joint_local_velocity, dt)

    joint_angular_velocity_local = np.zeros((n, bone_count, 3), np.float32)
    joint_angular_velocity_arm = np.zeros((n, bone_count, 3), np.float32)
    for bone_i in range(bone_count):
        local_qs = [Quaternion(row.tolist()) for row in joint_local_rot_q[:, bone_i]]
        arm_qs = [Quaternion(row.tolist()) for row in joint_rot_arm_q[:, bone_i]]
        for i in range(1, n):
            joint_angular_velocity_local[i, bone_i] = quat_delta_angular_velocity(local_qs[i - 1], local_qs[i], dt)
            joint_angular_velocity_arm[i, bone_i] = quat_delta_angular_velocity(arm_qs[i - 1], arm_qs[i], dt)
        if n > 1:
            joint_angular_velocity_local[0, bone_i] = joint_angular_velocity_local[1, bone_i]
            joint_angular_velocity_arm[0, bone_i] = joint_angular_velocity_arm[1, bone_i]
    joint_angular_acceleration_local = finite_difference(joint_angular_velocity_local, dt)

    return {
        "bone_names": names,
        "root_matrices": root_matrices,
        "root_positions_world": root_pos_world,
        "root_displacements_from_base_world": root_displacement_from_base,
        "root_rotations_world_wxyz": root_rot_world_q,
        "root_velocity_world": root_velocity_world,
        "root_acceleration_world": root_acceleration_world,
        "root_angular_velocity_world": root_angular_velocity_world,
        "root_angular_acceleration_world": root_angular_acceleration_world,
        "joint_positions_armature": joint_pos_arm,
        "joint_rotations_armature_wxyz": joint_rot_arm_q,
        "joint_positions_world": joint_pos_world,
        "joint_tail_positions_world": joint_tail_pos_world,
        "foot_contact_marker_positions_world": contact_marker_positions_world,
        "tail_sampling_validation": tail_sampling_validation,
        "joint_rotations_world_wxyz": joint_rot_world_q,
        "joint_local_positions": joint_local_pos,
        "joint_local_rotations_wxyz": joint_local_rot_q,
        "joint_local_scales": joint_local_scale,
        "joint_velocities_armature": joint_velocity_arm,
        "joint_accelerations_armature": joint_acceleration_arm,
        "joint_velocities_world": joint_velocity_world,
        "joint_accelerations_world": joint_acceleration_world,
        "joint_local_velocities": joint_local_velocity,
        "joint_local_accelerations": joint_local_acceleration,
        "joint_local_angular_velocities": joint_angular_velocity_local,
        "joint_armature_angular_velocities": joint_angular_velocity_arm,
        "joint_local_angular_accelerations": joint_angular_acceleration_local,
        "base_world_matrix": base_world,
        "base_rotation": base_rotation,
        "scene_unit_scale_to_m": np.asarray([scene_unit_scale], np.float32),
        "armature_space_scale_to_m": armature_space_to_m.astype(np.float32),
    }

# =============================================================================
# ROOT INTENT, TRAJECTORY, CONTACTS, BALANCE, GAIT
# =============================================================================


def compute_root_features(sampled, fps: int):
    """Compute root intent in Blender world (Z-up) and character local (Y-up)."""
    vel = np.asarray(sampled["root_velocity_world"], dtype=np.float32)
    acc = np.asarray(sampled["root_acceleration_world"], dtype=np.float32)
    omega = np.asarray(sampled["root_angular_velocity_world"], dtype=np.float32)
    rotations = sampled["root_rotations_world_wxyz"]

    # The root sample count is defined by the velocity array. The previous v3
    # build accidentally referred to an undefined `pos` local here, causing
    # every clip to fail before feature computation began.
    if vel.ndim != 2 or vel.shape[1] != 3:
        raise ValueError(f"root_velocity_world must have shape (N, 3), got {vel.shape}")
    n = int(vel.shape[0])
    if acc.shape != vel.shape or omega.shape != vel.shape:
        raise ValueError(
            "Root velocity, acceleration, and angular velocity arrays must "
            f"have identical (N, 3) shapes; got {vel.shape}, {acc.shape}, {omega.shape}"
        )
    if len(rotations) != n:
        raise ValueError(
            f"Root rotation sample count ({len(rotations)}) does not match root velocity count ({n})"
        )

    forward_local = Vector(FORWARD_AXIS_LOCAL).normalized()
    local_up = Vector(LOCAL_UP_AXIS).normalized()
    forward_local -= local_up * forward_local.dot(local_up)
    if forward_local.length_squared < 1.0e-8:
        raise RuntimeError("FORWARD_AXIS_LOCAL must have a non-zero local ground-plane component.")
    forward_local.normalize()
    right_local = Vector(RIGHT_AXIS_LOCAL).normalized()
    right_local -= local_up * right_local.dot(local_up)
    right_local -= forward_local * right_local.dot(forward_local)
    if right_local.length_squared < 1.0e-8:
        raise RuntimeError("RIGHT_AXIS_LOCAL must be perpendicular to forward and up.")
    right_local.normalize()

    world_up = np.asarray((0.0, 0.0, 1.0), np.float32)
    forward_world = np.zeros((n, 3), np.float32)
    lateral_world = np.zeros((n, 3), np.float32)
    root_vel_local = np.zeros_like(vel)
    root_acc_local = np.zeros_like(acc)

    for i, qrow in enumerate(sampled["root_rotations_world_wxyz"]):
        q = Quaternion(qrow.tolist()).normalized()
        f = q @ forward_local
        # Heading vectors are projected onto Blender's XY ground plane.
        f.z = 0.0
        if f.length_squared > 1.0e-8:
            f.normalize()
        elif i > 0:
            f = Vector(forward_world[i - 1].tolist())
        else:
            raise RuntimeError("The target's local forward axis projects vertically in Blender world.")
        # Transform the rig's explicit anatomical-right axis, flatten it, and
        # orthogonalize against the flattened forward heading.
        r = q @ right_local
        r.z = 0.0
        r -= f * r.dot(f)
        if r.length_squared <= 1.0e-8:
            r = f.cross(Vector((0.0, 0.0, 1.0)))
        if r.length_squared <= 1.0e-8:
            raise RuntimeError("Could not construct a ground-plane right vector.")
        r.normalize()
        forward_world[i] = (f.x, f.y, f.z)
        lateral_world[i] = (r.x, r.y, r.z)

        inv = q.inverted()
        v_local = inv @ Vector(vel[i].tolist())
        a_local = inv @ Vector(acc[i].tolist())
        root_vel_local[i] = (v_local.x, v_local.y, v_local.z)
        root_acc_local[i] = (a_local.x, a_local.y, a_local.z)

    planar_vel = vel.copy()
    planar_vel[:, 2] = 0.0
    planar_acc = acc.copy()
    planar_acc[:, 2] = 0.0
    planar_speed = np.linalg.norm(planar_vel, axis=1).astype(np.float32)
    root_speed = np.linalg.norm(vel, axis=1).astype(np.float32)

    # Project world-ground-plane velocity onto the flattened current heading.
    forward_speed = np.sum(planar_vel * forward_world, axis=1).astype(np.float32)
    lateral_speed = np.sum(planar_vel * lateral_world, axis=1).astype(np.float32)
    forward_accel = np.sum(planar_acc * forward_world, axis=1).astype(np.float32)
    lateral_accel = np.sum(planar_acc * lateral_world, axis=1).astype(np.float32)

    # Root angular velocity is in Blender world coordinates; world yaw is Z.
    yaw_rate = np.sum(omega * world_up.reshape(1, 3), axis=1).astype(np.float32)
    yaw_accel = finite_difference(yaw_rate, 1.0 / float(fps))

    # Signed planar curvature around world Z: (v x a).z / |v|^3.
    cross_z = planar_vel[:, 0] * planar_acc[:, 1] - planar_vel[:, 1] * planar_acc[:, 0]
    curvature = np.zeros(n, np.float32)
    moving = planar_speed > 0.10
    curvature[moving] = cross_z[moving] / np.maximum(planar_speed[moving] ** 3, 1.0e-5)
    curvature = np.clip(curvature, -MAX_PATH_CURVATURE_PER_M, MAX_PATH_CURVATURE_PER_M).astype(np.float32)
    turn_radius = np.full(n, MAX_TURN_RADIUS_M, np.float32)
    turning = np.abs(curvature) > 1.0e-4
    turn_radius[turning] = np.clip(1.0 / np.abs(curvature[turning]), 0.05, MAX_TURN_RADIUS_M)

    tangential_accel = np.zeros(n, np.float32)
    tangential_accel[moving] = (
        np.sum(planar_vel[moving] * planar_acc[moving], axis=1)
        / np.maximum(planar_speed[moving], 1.0e-5)
    )
    braking = tangential_accel < -0.05
    stopping_distance = np.zeros(n, np.float32)
    stopping_distance[braking] = (
        planar_speed[braking] ** 2
        / (2.0 * np.maximum(-tangential_accel[braking], 0.05))
    )
    stopping_distance = np.clip(stopping_distance, 0.0, MAX_STOPPING_DISTANCE_M).astype(np.float32)

    return {
        "root_forward_world": forward_world,
        "root_lateral_world": lateral_world,
        "root_velocity_planar_world": planar_vel.astype(np.float32),
        "root_acceleration_planar_world": planar_acc.astype(np.float32),
        "root_velocity_local": root_vel_local,
        "root_acceleration_local": root_acc_local,
        "root_speed": root_speed,
        "root_planar_speed": planar_speed,
        "root_forward_speed": forward_speed,
        "root_lateral_speed": lateral_speed,
        "root_forward_acceleration": forward_accel,
        "root_lateral_acceleration": lateral_accel,
        "root_tangential_acceleration": tangential_accel,
        "root_yaw_rate": yaw_rate,
        "root_yaw_acceleration": yaw_accel,
        "path_curvature": curvature,
        "turn_radius": turn_radius,
        "stopping_distance_estimate": stopping_distance,
    }


def compute_trajectory_features(sampled, fps: int):
    n = len(sampled["root_matrices"])
    root_mats = sampled["root_matrices"]
    forward_local = Vector(FORWARD_AXIS_LOCAL).normalized()
    local_up = Vector(LOCAL_UP_AXIS).normalized()
    forward_local -= local_up * forward_local.dot(local_up)
    if forward_local.length_squared < 1.0e-8:
        raise RuntimeError("FORWARD_AXIS_LOCAL must have a non-zero local ground-plane component.")
    forward_local.normalize()
    horizons = np.asarray(TRAJECTORY_HORIZONS_SECONDS, np.float32)
    past_horizons = np.asarray(PAST_HORIZONS_SECONDS, np.float32)
    future_pos = np.full((n, len(horizons), 3), np.nan, np.float32)
    future_yaw = np.full((n, len(horizons)), np.nan, np.float32)
    future_forward = np.full((n, len(horizons), 3), np.nan, np.float32)
    future_velocity = np.full((n, len(horizons), 3), np.nan, np.float32)
    future_velocity_local = np.full((n, len(horizons), 3), np.nan, np.float32)
    past_pos = np.full((n, len(past_horizons), 3), np.nan, np.float32)
    past_yaw = np.full((n, len(past_horizons)), np.nan, np.float32)
    future_valid = np.zeros((n, len(horizons)), np.uint8)
    past_valid = np.zeros((n, len(past_horizons)), np.uint8)

    for i in range(n):
        current = root_mats[i]
        current_inv = current.inverted_safe()
        current_q = current.to_quaternion().normalized()
        for h_i, seconds in enumerate(horizons):
            idx = i + float(seconds) * fps
            if idx > n - 1:
                continue
            lo = int(math.floor(idx))
            hi = min(lo + 1, n - 1)
            alpha = idx - lo
            future_matrix = interpolate_matrix(root_mats[lo], root_mats[hi], alpha)
            relative = current_inv @ future_matrix
            p = relative.to_translation()
            q = relative.to_quaternion().normalized()
            trajectory_scale = sampled["armature_space_scale_to_m"]
            future_pos[i, h_i] = np.asarray((p.x, p.y, p.z), np.float32) * trajectory_scale
            yaw, f = projected_local_heading(q, forward_local, local_up)
            future_yaw[i, h_i] = yaw
            future_forward[i, h_i] = (f.x, f.y, f.z)
            velocity_world = sampled["root_velocity_world"][min(int(round(idx)), n - 1)]
            future_velocity[i, h_i] = velocity_world
            # Rotate the metre/second vector into the current character frame.
            # Do not apply inverse object scale to a physical velocity.
            velocity_local = current_q.inverted() @ Vector(velocity_world.tolist())
            future_velocity_local[i, h_i] = (velocity_local.x, velocity_local.y, velocity_local.z)
            future_valid[i, h_i] = 1
        for h_i, seconds in enumerate(past_horizons):
            idx = i - float(seconds) * fps
            if idx < 0:
                continue
            lo = int(math.floor(idx))
            hi = min(lo + 1, n - 1)
            alpha = idx - lo
            past_matrix = interpolate_matrix(root_mats[lo], root_mats[hi], alpha)
            relative = current_inv @ past_matrix
            p = relative.to_translation()
            q = relative.to_quaternion().normalized()
            trajectory_scale = sampled["armature_space_scale_to_m"]
            past_pos[i, h_i] = np.asarray((p.x, p.y, p.z), np.float32) * trajectory_scale
            past_yaw[i, h_i], _ = projected_local_heading(q, forward_local, local_up)
            past_valid[i, h_i] = 1

    search_valid = np.all(future_valid > 0, axis=1) if REQUIRE_FULL_FUTURE_TRAJECTORY else np.any(future_valid > 0, axis=1)
    return {
        "trajectory_horizons_seconds": horizons,
        "future_root_positions_current_local": future_pos,
        "future_root_yaw_delta": future_yaw,
        "future_root_forward_current_local": future_forward,
        "future_root_velocity_world": future_velocity,
        "future_root_velocity_current_local": future_velocity_local,
        "future_valid": future_valid,
        "past_trajectory_horizons_seconds": past_horizons,
        "past_root_positions_current_local": past_pos,
        "past_root_yaw_delta": past_yaw,
        "past_valid": past_valid,
        "search_valid": search_valid.astype(np.uint8),
    }


def estimate_ground_plane_z_world(sampled, bones) -> float:
    """Estimate the shared floor from the neutral-idle RigProfile markers.

    Using the same semantic heel/ball points that are classified as contacts
    keeps floor calibration consistent with the marker geometry. It remains
    skeleton-dependent and does not inspect the render mesh.
    """
    marker_positions = np.asarray(sampled.get("foot_contact_marker_positions_world"), dtype=np.float32)
    if marker_positions.ndim != 4 or marker_positions.shape[1:] != (2, 2, 3):
        raise RuntimeError(
            "Ground calibration requires RigProfile marker positions with shape (frames, 2, 2, 3)."
        )
    values = marker_positions[..., 2].reshape(-1).astype(np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise RuntimeError("Could not estimate the ground plane: no finite foot/toe points.")
    return float(np.percentile(values, GROUND_CALIBRATION_PERCENTILE))


def _boolean_runs(mask: np.ndarray):
    """Return inclusive (start, end) intervals for contiguous true samples."""
    values = np.asarray(mask, dtype=bool).reshape(-1)
    if values.size == 0:
        return []
    edges = np.diff(np.pad(values.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def _bridge_short_contact_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill only enclosed false runs no longer than max_gap frames."""
    result = np.asarray(mask, dtype=bool).copy()
    if max_gap <= 0 or result.size < 3:
        return result
    for start, end in _boolean_runs(~result):
        length = end - start + 1
        if start > 0 and end < len(result) - 1 and length <= max_gap:
            result[start:end + 1] = True
    return result


def _touch_contact_mask(height_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a hysteretic ground-proximity touch mask and per-frame confidence.

    Confidence expresses proximity to the calibrated floor only; it is not a
    physical force estimate and does not imply that the foot is load-bearing.
    No duration or horizontal-stationarity rule is applied.
    """
    height = np.asarray(height_m, dtype=np.float32)
    if height.ndim != 1:
        raise ValueError(f"Contact marker height must be 1-D, got {height.shape}.")
    if not np.all(np.isfinite(height)):
        raise ValueError("Non-finite contact marker height encountered.")

    # Use the sampled height for state transitions so a genuine short touch is
    # not erased by a moving-average filter. Hysteresis and gap bridging handle
    # single-frame numerical chatter without imposing a duration requirement.
    clearance = np.maximum(height, 0.0)
    contact = np.zeros(len(height), dtype=np.uint8)
    state = False
    for i, value in enumerate(clearance):
        if not state and value <= CONTACT_TOUCH_ENTER_HEIGHT_M:
            state = True
        elif state and value > CONTACT_TOUCH_EXIT_HEIGHT_M:
            state = False
        contact[i] = 1 if state else 0

    contact = _bridge_short_contact_gaps(contact, CONTACT_GAP_BRIDGE_FRAMES).astype(np.uint8)
    confidence = np.zeros(len(height), dtype=np.float32)
    band = max(CONTACT_TOUCH_EXIT_HEIGHT_M - CONTACT_TOUCH_ENTER_HEIGHT_M, 1.0e-6)
    proximity = np.clip((CONTACT_TOUCH_EXIT_HEIGHT_M - clearance) / band, 0.0, 1.0)
    confidence[contact > 0] = proximity[contact > 0]
    return contact, confidence


def _marker_touch_events(
    marker_positions: np.ndarray,
    marker_heights: np.ndarray,
    marker_speeds: np.ndarray,
    contact_mask: np.ndarray,
    fps: int,
    side: str,
    marker: str,
):
    """Summarize every marker touch interval without classifying it as a plant."""
    positions = np.asarray(marker_positions, dtype=np.float32)
    heights = np.asarray(marker_heights, dtype=np.float32)
    speeds = np.asarray(marker_speeds, dtype=np.float32)
    mask = np.asarray(contact_mask, dtype=np.uint8)
    events = []
    for start, end in _boolean_runs(mask):
        points = positions[start:end + 1]
        interval_heights = heights[start:end + 1]
        interval_speeds = speeds[start:end + 1]
        steps = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1) if len(points) > 1 else np.zeros(0, np.float32)
        clearance = np.maximum(interval_heights, 0.0)
        events.append({
            "side": side,
            "marker": marker,
            "start_frame_index": int(start),
            "end_frame_index": int(end),
            "start_time_seconds": float(start / float(fps)),
            "end_time_seconds": float(end / float(fps)),
            "duration_frames": int(end - start + 1),
            "duration_seconds": float((end - start + 1) / float(fps)),
            "minimum_clearance_m": float(np.min(clearance)),
            "median_clearance_m": float(np.median(clearance)),
            "p95_clearance_m": float(np.percentile(clearance, 95)),
            "maximum_ground_penetration_m": float(max(0.0, -float(np.min(interval_heights)))),
            "mean_horizontal_speed_mps": float(np.mean(interval_speeds)) if len(interval_speeds) else 0.0,
            "p95_horizontal_speed_mps": float(np.percentile(interval_speeds, 95)) if len(interval_speeds) else 0.0,
            "max_horizontal_speed_mps": float(np.max(interval_speeds)) if len(interval_speeds) else 0.0,
            "horizontal_path_length_m": float(np.sum(steps)),
            "net_horizontal_displacement_m": float(np.linalg.norm(points[-1, :2] - points[0, :2])) if len(points) else 0.0,
            "classification": "ground_touch",
            "semantics": "kinematic ground-proximity touch; not a foot-plant or load-bearing-force claim",
        })
    return events


def _contact_transition_events(contact: np.ndarray) -> np.ndarray:
    """Encode 1=contact begin and 2=contact end, including clip-start state."""
    values = np.asarray(contact, dtype=np.uint8)
    events = np.zeros(values.shape, dtype=np.uint8)
    if len(values) == 0:
        return events
    if values[0] > 0:
        # This marks a contact interval truncated by the clip boundary; it is
        # not treated as an observed foot strike for cadence/gait-phase timing.
        events[0] = 3
    for i in range(1, len(values)):
        if values[i - 1] == 0 and values[i] == 1:
            events[i] = 1
        elif values[i - 1] == 1 and values[i] == 0:
            events[i] = 2
    return events


def _footfall_events_from_marker_touches(
    marker_events: dict,
    fps: int,
    frame_count: int,
    merge_gap_frames: int = FOOTFALL_CLUSTER_GAP_FRAMES,
    graze_suppress_gap_frames: int = FOOTFALL_GRAZE_SUPPRESS_GAP_FRAMES,
):
    """Derive per-foot step events from, but without altering, marker touches.

    Heel/ball marker intervals are first unioned per foot when they overlap or
    are separated by the small side-contact bridge gap. Each resulting episode
    is a footfall candidate; the original four marker streams are never edited.

    A one-frame per-foot episode is suppressed as a separate footfall only when
    a multi-frame episode on the same foot occurs within the short grazing
    window immediately before or after it. The one-frame touch remains in the
    marker events and per-frame marker contact arrays. Isolated one-frame
    episodes remain footfall candidates because duration alone cannot prove
    that a touch is false.

    Episodes already active at frame zero are reported as boundary contacts,
    since their touchdown onset occurred before the clip and cannot be inferred.
    """
    sides = ("left", "right")
    footfalls = []
    boundary_contacts = []

    for side in sides:
        intervals = []
        for marker in ("heel", "ball"):
            key = f"{side}_{marker}"
            for event in marker_events.get(key, []):
                intervals.append({
                    "side": side,
                    "marker": marker,
                    "start": int(event["start_frame_index"]),
                    "end": int(event["end_frame_index"]),
                    "duration_frames": int(event.get(
                        "duration_frames",
                        int(event["end_frame_index"]) - int(event["start_frame_index"]) + 1,
                    )),
                })

        intervals.sort(key=lambda e: (e["start"], e["end"], e["marker"]))
        if not intervals:
            continue

        # Merge only overlapping/nearby heel-ball intervals. Longer gaps remain
        # distinct possible footfalls, even if both episodes belong to one foot.
        episodes = []
        current = [intervals[0]]
        current_end = intervals[0]["end"]
        for event in intervals[1:]:
            if event["start"] <= current_end + int(merge_gap_frames) + 1:
                current.append(event)
                current_end = max(current_end, event["end"])
            else:
                episodes.append(current)
                current = [event]
                current_end = event["end"]
        episodes.append(current)

        episode_data = []
        for episode in episodes:
            episode_data.append({
                "start": min(e["start"] for e in episode),
                "end": max(e["end"] for e in episode),
                "duration_frames": max(e["end"] for e in episode) - min(e["start"] for e in episode) + 1,
                "markers": sorted({e["marker"] for e in episode}),
                "marker_interval_count": len(episode),
                "merged_grazing_touches": [],
            })

        suppressed_indices = set()
        for i, episode in enumerate(episode_data):
            if episode["start"] == 0 or episode["duration_frames"] != 1:
                continue
            previous = episode_data[i - 1] if i > 0 else None
            following = episode_data[i + 1] if i + 1 < len(episode_data) else None
            previous_is_near_multi = bool(
                previous is not None
                and previous["duration_frames"] >= 2
                and episode["start"] - previous["end"] - 1 <= int(graze_suppress_gap_frames)
            )
            following_is_near_multi = bool(
                following is not None
                and following["duration_frames"] >= 2
                and following["start"] - episode["end"] - 1 <= int(graze_suppress_gap_frames)
            )
            if previous_is_near_multi or following_is_near_multi:
                suppressed_indices.add(i)
                target = previous if previous_is_near_multi else following
                target["merged_grazing_touches"].append({
                    "side": side,
                    "start_frame_index": int(episode["start"]),
                    "end_frame_index": int(episode["end"]),
                    "markers": episode["markers"],
                    "reason": "single_frame_touch_near_multi_frame_same_foot_episode",
                })

        for i, episode in enumerate(episode_data):
            if episode["start"] == 0:
                boundary_contacts.append({
                    "side": side,
                    "start_frame_index": int(episode["start"]),
                    "end_frame_index": int(episode["end"]),
                    "markers": episode["markers"],
                    "marker_interval_count": int(episode["marker_interval_count"]),
                    "reason": "contact_already_active_at_clip_start",
                })
                continue
            if i in suppressed_indices:
                continue

            footfalls.append({
                "frame_index": int(episode["start"]),
                "time_seconds": float(episode["start"] / float(fps)),
                "side": side,
                "episode_end_frame_index": int(episode["end"]),
                "markers": episode["markers"],
                "marker_interval_count": int(episode["marker_interval_count"]),
                "duration_frames": int(episode["duration_frames"]),
                "merged_grazing_touches": episode["merged_grazing_touches"],
            })

    footfalls.sort(key=lambda item: (item["frame_index"], item["side"]))
    boundary_contacts.sort(key=lambda item: (item["start_frame_index"], item["side"]))
    return footfalls, boundary_contacts


def _gait_phase_from_footfall_events(footfall_events: list, frame_count: int):
    """Build PFNN-style alternating-foot phase from derived footfall events."""
    strikes = []
    for event in footfall_events:
        item = dict(event)
        item["frame_index"] = int(item["frame_index"])
        item["time_seconds"] = float(item["time_seconds"])
        item["side"] = str(item["side"])
        strikes.append(item)
    strikes.sort(key=lambda item: (item["frame_index"], item["side"]))

    # Keep all footfalls in the event report. Only alternating events define
    # the conventional single-cycle phase interpolation.
    alternating = []
    non_alternating = []
    for strike in strikes:
        if alternating and alternating[-1]["side"] == strike["side"]:
            non_alternating.append(strike)
        else:
            alternating.append(strike)

    phase = np.full(int(frame_count), -1.0, dtype=np.float32)
    for i in range(len(alternating) - 1):
        first = alternating[i]
        second = alternating[i + 1]
        a = int(first["frame_index"])
        b = int(second["frame_index"])
        if b <= a or a < 0 or b > len(phase):
            continue
        # PFNN convention: right strike at phase 0, left strike at phase 0.5.
        phase_start = 0.0 if first["side"] == "right" else 0.5
        fraction = np.arange(b - a, dtype=np.float32) / float(b - a)
        phase[a:b] = np.mod(phase_start + 0.5 * fraction, 1.0)

    return phase, strikes, non_alternating


def compute_contacts(sampled, bones, fps: int, floor_z_world_m: float):
    """Annotate four heel/ball ground-touch channels and derived footfall events.

    This function deliberately does not infer stationary foot plants, estimate
    fixed anchors, reject sliding contacts or perform IK. Contact is a smoothed,
    hysteretic ground-proximity signal derived from skeleton-relative markers.
    """
    n = len(sampled["root_positions_world"])
    foot_ids = resolve_foot_indices(bones)
    foot_names = []
    foot_pos = np.zeros((n, 2, 3), np.float32)
    toe_pos = np.zeros((n, 2, 3), np.float32)
    marker_positions = np.asarray(sampled["foot_contact_marker_positions_world"], dtype=np.float32).copy()
    if marker_positions.shape != (n, 2, 2, 3):
        raise RuntimeError(
            "Sampled rig-profile contact markers must have shape (frames, 2 sides, 2 markers, 3). "
            f"Received {marker_positions.shape}."
        )

    marker_heights = np.zeros((n, 2, 2), np.float32)
    marker_velocities = np.zeros((n, 2, 2, 3), np.float32)
    marker_speeds_raw = np.zeros((n, 2, 2), np.float32)
    marker_speeds_smoothed = np.zeros((n, 2, 2), np.float32)
    marker_contact = np.zeros((n, 2, 2), np.uint8)
    marker_confidence = np.zeros((n, 2, 2), np.float32)

    joint_heads = sampled["joint_positions_world"]
    joint_tails = sampled["joint_tail_positions_world"]
    marker_labels = ("heel", "ball")
    side_labels = ("left", "right")
    marker_events = {}
    marker_event_counts = {}

    for side_i, side in enumerate(side_labels):
        ids = foot_ids[side]
        foot_idx, toe_idx = ids["foot"], ids["toe"]
        foot_names.append(bones[foot_idx].name)
        foot_pos[:, side_i] = joint_heads[:, foot_idx]
        toe_pos[:, side_i] = joint_heads[:, toe_idx] if toe_idx is not None else joint_tails[:, foot_idx]

        for marker_i, marker_name in enumerate(marker_labels):
            points = marker_positions[:, side_i, marker_i]
            raw_velocity = finite_difference(points, 1.0 / float(fps))
            raw_velocity[:, 2] = 0.0
            marker_velocities[:, side_i, marker_i] = raw_velocity
            marker_speeds_raw[:, side_i, marker_i] = np.linalg.norm(raw_velocity[:, :2], axis=1)

            filtered_points = np.stack(
                [smooth_1d(points[:, axis], CONTACT_SMOOTHING_RADIUS_FRAMES) for axis in range(3)],
                axis=1,
            ).astype(np.float32)
            filtered_velocity = finite_difference(filtered_points, 1.0 / float(fps))
            filtered_velocity[:, 2] = 0.0
            marker_speeds_smoothed[:, side_i, marker_i] = np.linalg.norm(filtered_velocity[:, :2], axis=1)

            height = points[:, 2] - float(floor_z_world_m)
            marker_heights[:, side_i, marker_i] = height
            touch_mask, touch_confidence = _touch_contact_mask(height)
            marker_contact[:, side_i, marker_i] = touch_mask
            marker_confidence[:, side_i, marker_i] = touch_confidence
            key = f"{side}_{marker_name}"
            marker_events[key] = _marker_touch_events(
                points, height, marker_speeds_raw[:, side_i, marker_i],
                touch_mask, fps, side, marker_name,
            )
            marker_event_counts[key] = len(marker_events[key])

    # Legacy candidate field is retained as an exact alias for the touch mask.
    # This preserves existing NPZ consumers while removing the old candidate/
    # accepted-plant distinction.
    marker_candidate = marker_contact.copy()

    # Marker-level touch events remain independent. For per-foot support and
    # footfall timing, union heel/ball channels and bridge only tiny hand-off gaps.
    foot_contact = np.zeros((n, 2), dtype=np.uint8)
    for side_i in range(2):
        side_mask = np.any(marker_contact[:, side_i, :] > 0, axis=1).astype(np.uint8)
        foot_contact[:, side_i] = _bridge_short_contact_gaps(
            side_mask, FOOT_TOUCH_GAP_BRIDGE_FRAMES
        ).astype(np.uint8)

    foot_contact_confidence = np.max(marker_confidence, axis=2).astype(np.float32)
    foot_contact_events = np.stack((
        _contact_transition_events(foot_contact[:, 0]),
        _contact_transition_events(foot_contact[:, 1]),
    ), axis=1)

    # Contact points track the currently touched virtual markers. They are not
    # fixed anchors; legacy anchor arrays are retained as NaN compatibility fields.
    foot_contact_points = np.zeros((n, 2, 3), dtype=np.float32)
    foot_contact_anchors = np.full((n, 2, 3), np.nan, dtype=np.float32)
    marker_anchors = np.full((n, 2, 2, 3), np.nan, dtype=np.float32)
    marker_anchor_drift = np.full((n, 2, 2), np.nan, dtype=np.float32)
    foot_speeds = np.min(marker_speeds_raw, axis=2).astype(np.float32)
    foot_heights = np.min(marker_heights, axis=2).astype(np.float32)
    for frame_i in range(n):
        for side_i in range(2):
            active = np.flatnonzero(marker_contact[frame_i, side_i] > 0)
            if len(active):
                foot_contact_points[frame_i, side_i] = np.mean(
                    marker_positions[frame_i, side_i, active], axis=0
                )
            else:
                lowest_marker = int(np.argmin(marker_heights[frame_i, side_i]))
                foot_contact_points[frame_i, side_i] = marker_positions[frame_i, side_i, lowest_marker]

    # Fixed-anchor fields are retained for compatibility only; v5.2 does not
    # compute or imply a planted world-space anchor.
    marker_anchors_root_local = np.full((n, 2, 2, 3), np.nan, dtype=np.float32)
    foot_anchors_root_local = np.full((n, 2, 3), np.nan, dtype=np.float32)

    # Footfall events are derived separately from immutable marker-touch
    # intervals. The per-frame touch channels above remain unchanged.
    foot_strikes, boundary_contact_events = _footfall_events_from_marker_touches(
        marker_events, fps, n, FOOTFALL_CLUSTER_GAP_FRAMES
    )
    gait_phase, foot_strikes, non_alternating_strikes = _gait_phase_from_footfall_events(
        foot_strikes, n
    )
    footfall_onsets = np.zeros((n, 2), dtype=np.uint8)
    for event in foot_strikes:
        frame_index = int(event["frame_index"])
        side_index = 0 if event["side"] == "left" else 1
        if 0 <= frame_index < n:
            footfall_onsets[frame_index, side_index] = 1
    gait_valid = (gait_phase >= 0.0).astype(np.uint8)
    gait_sin = np.where(gait_valid > 0, np.sin(2.0 * np.pi * gait_phase), 0.0).astype(np.float32)
    gait_cos = np.where(gait_valid > 0, np.cos(2.0 * np.pi * gait_phase), 0.0).astype(np.float32)

    clip_duration_seconds = float(n / float(fps))
    all_touch_events = [event for events in marker_events.values() for event in events]
    touch_summary = {
        "marker_touch_interval_count": int(len(all_touch_events)),
        "footfall_count_detected": int(len(foot_strikes)),
        "footfall_cadence_steps_per_minute": float(len(foot_strikes) / max(clip_duration_seconds, 1e-8) * 60.0),
        "mean_p95_marker_speed_mps": float(np.mean([e["p95_horizontal_speed_mps"] for e in all_touch_events])) if all_touch_events else 0.0,
        "max_marker_p95_speed_mps": float(np.max([e["p95_horizontal_speed_mps"] for e in all_touch_events])) if all_touch_events else 0.0,
        "touching_marker_frames": int(np.count_nonzero(marker_contact)),
        "left_touch_frames": int(np.sum(foot_contact[:, 0])),
        "right_touch_frames": int(np.sum(foot_contact[:, 1])),
        "boundary_contact_interval_count": int(len(boundary_contact_events)),
        "suppressed_grazing_touch_count": int(sum(len(e["merged_grazing_touches"]) for e in foot_strikes)),
    }

    side_events = {"left": [], "right": []}
    for side_i, side in enumerate(side_labels):
        for start, end in _boolean_runs(foot_contact[:, side_i]):
            side_events[side].append({
                "start_frame_index": int(start),
                "end_frame_index": int(end),
                "duration_seconds": float((end - start + 1) / float(fps)),
                "mean_contact_confidence": float(np.mean(foot_contact_confidence[start:end + 1, side_i])),
                "active_markers": [
                    marker_labels[m] for m in range(2)
                    if np.any(marker_contact[start:end + 1, side_i, m] > 0)
                ],
            })

    contact_events_json = {
        "schema_version": "5.2.1",
        "contact_semantics": "Four skeleton-relative heel/ball ground-proximity touch channels with hysteresis. Marker touch intervals are preserved independently; footfall events are derived by grouping nearby same-foot marker intervals. Touches are not classified as foot plants or load-bearing support.",
        "footfall_aggregation": {
            "method": "per-foot clustering of heel/ball marker-touch intervals",
            "marker_union_gap_frames": int(FOOTFALL_CLUSTER_GAP_FRAMES),
            "single_frame_graze_suppression_gap_frames": int(FOOTFALL_GRAZE_SUPPRESS_GAP_FRAMES),
            "single_frame_rule": "A one-frame per-foot episode is retained in marker data but does not create a separate footfall when a multi-frame episode on the same foot occurs within the suppression window before or after it. Isolated one-frame episodes remain candidates.",
            "clip_start_rule": "A contact cluster already active at frame zero is reported as a boundary contact, not assigned an invented touchdown time.",
        },
        "left": side_events["left"],
        "right": side_events["right"],
        "markers": marker_events,
        "foot_strikes": foot_strikes,
        "footfall_events": foot_strikes,
        "boundary_contact_events": boundary_contact_events,
        "non_alternating_strikes_excluded_from_gait_phase": non_alternating_strikes,
        "gait_phase_convention": {
            "stored_unit": "normalized cycle [0, 1)",
            "right_foot_strike": 0.0,
            "left_foot_strike": 0.5,
            "interpolation": "linear between consecutive alternating foot-touch onsets",
            "validity": "only between observed consecutive alternating foot-touch onsets; outside those intervals is invalid",
        },
        "touch_summary": touch_summary,
    }

    return {
        "foot_names": np.asarray(foot_names, dtype="U64"),
        "foot_positions_world": foot_pos,
        "toe_positions_world": toe_pos,
        "foot_contact_marker_names": np.asarray(marker_labels, dtype="U16"),
        "foot_contact_marker_positions_world": marker_positions,
        "foot_contact_marker_velocities_world": marker_velocities,
        "foot_contact_marker_speeds_world": marker_speeds_raw,
        "foot_contact_marker_speeds_smoothed": marker_speeds_smoothed,
        "foot_contact_marker_heights_above_estimated_floor": marker_heights,
        "foot_contact_marker_contact": marker_contact,
        "foot_contact_marker_candidate": marker_candidate,
        "foot_contact_marker_confidence": marker_confidence,
        "foot_contact_marker_events": np.stack((
            np.stack([_contact_transition_events(marker_contact[:, 0, m]) for m in range(2)], axis=1),
            np.stack([_contact_transition_events(marker_contact[:, 1, m]) for m in range(2)], axis=1),
        ), axis=1),
        "foot_contact_marker_anchor_world": marker_anchors,
        "foot_contact_marker_anchor_root_local": marker_anchors_root_local,
        "foot_contact_marker_anchor_drift": marker_anchor_drift,
        "foot_contact_points_world": foot_contact_points,
        "foot_speeds_world": foot_speeds,
        "foot_heights_above_estimated_floor": foot_heights,
        "foot_contact": foot_contact,
        "foot_contact_confidence": foot_contact_confidence,
        "foot_contact_events": foot_contact_events,
        "footfall_onsets": footfall_onsets,
        "foot_contact_anchor_world": foot_contact_anchors,
        "foot_contact_anchor_root_local": foot_anchors_root_local,
        "gait_phase": gait_phase,
        "gait_phase_valid": gait_valid,
        "gait_phase_sin": gait_sin,
        "gait_phase_cos": gait_cos,
        "estimated_floor_z_world": np.asarray([floor_z_world_m], np.float32),
        "foot_strike_events": foot_strikes,
        "non_alternating_foot_strikes": non_alternating_strikes,
        "boundary_contact_events": boundary_contact_events,
        "contact_marker_event_counts": marker_event_counts,
        "contact_summary": touch_summary,
        "contact_events_json": contact_events_json,
    }

def compute_balance(sampled, bones, contacts):
    # Approximate whole-body COM from a deliberately coarse segment weighting.
    # It is a gameplay feature, not a biomechanically exact mass model.
    lookup = build_bone_indices(bones)
    weighted = [
        ("Hips", 0.38), ("Spine", 0.16), ("Spine1", 0.10),
        ("Head", 0.08), ("LeftUpLeg", 0.07), ("RightUpLeg", 0.07),
        ("LeftArm", 0.035), ("RightArm", 0.035),
        ("LeftForeArm", 0.02), ("RightForeArm", 0.02),
    ]
    chosen = [(lookup.get(bone_key(name)), weight) for name, weight in weighted]
    chosen = [(idx, weight) for idx, weight in chosen if idx is not None]
    total = sum(weight for idx, weight in chosen)
    n = len(sampled["root_positions_world"])
    com = np.zeros((n, 3), np.float32)
    if total > 0:
        for idx, weight in chosen:
            com += sampled["joint_positions_world"][:, idx] * (weight / total)
    support = np.zeros((n, 3), np.float32)
    support_valid = np.zeros(n, np.uint8)
    for i in range(n):
        active = np.where(contacts["foot_contact"][i] > 0)[0]
        if len(active):
            support[i] = contacts["foot_contact_points_world"][i, active].mean(axis=0)
            support_valid[i] = 1
        else:
            # Keep invalid support explicit. Do not fabricate a zero COM offset.
            support[i] = np.nan
    offset = com - support
    offset[~support_valid.astype(bool)] = np.nan
    planar_offset = offset.copy()
    planar_offset[:, 2] = 0.0
    balance_error = np.linalg.norm(planar_offset, axis=1).astype(np.float32)
    balance_error[~support_valid.astype(bool)] = np.nan
    offset_root_local = np.full_like(offset, np.nan)
    scene_scale = float(sampled["scene_unit_scale_to_m"][0])
    armature_scale_to_m = sampled["armature_space_scale_to_m"]
    for i, root_matrix in enumerate(sampled["root_matrices"]):
        if not support_valid[i]:
            continue
        # Offset is in metres. Convert to Blender world units, transform to
        # armature local space, then convert that local vector back to metres.
        offset_world_bu = Vector((offset[i] / max(scene_scale, 1.0e-8)).tolist())
        local_offset_bu = root_matrix.to_3x3().inverted_safe() @ offset_world_bu
        offset_root_local[i] = np.asarray((local_offset_bu.x, local_offset_bu.y, local_offset_bu.z), np.float32) * armature_scale_to_m
    return {
        "estimated_com_world": com,
        "support_center_world": support,
        "support_center_valid": support_valid,
        "com_to_support_offset_world": offset,
        "com_to_support_offset_root_local": offset_root_local,
        "com_to_support_planar_distance": balance_error,
    }

# =============================================================================
# COMPACT SEARCH DESCRIPTOR
# =============================================================================


def build_search_descriptor(sampled, root, trajectory, contacts, balance, bones):
    n = len(sampled["root_positions_world"])
    names = sampled["bone_names"]
    lookup = {bone_key(name): i for i, name in enumerate(names)}
    feature_parts, feature_names, feature_groups = [], [], []

    def add(names_or_prefix, values, group):
        arr = np.asarray(values, dtype=np.float32).reshape(n, -1)
        feature_parts.append(arr)
        feature_groups.extend([group] * arr.shape[1])
        if isinstance(names_or_prefix, str):
            feature_names.extend([names_or_prefix] if arr.shape[1] == 1 else [f"{names_or_prefix}_{j}" for j in range(arr.shape[1])])
        else:
            if len(names_or_prefix) != arr.shape[1]:
                raise RuntimeError(f"Feature-name count mismatch for {group}: {len(names_or_prefix)} names for {arr.shape[1]} values")
            feature_names.extend(names_or_prefix)

    root_intent = np.column_stack((
        root["root_velocity_local"], root["root_speed"], root["root_planar_speed"],
        root["root_forward_speed"], root["root_lateral_speed"], root["root_acceleration_local"],
        root["root_yaw_rate"], root["root_yaw_acceleration"], root["path_curvature"],
        root["turn_radius"], root["stopping_distance_estimate"],
    ))
    root_names = [
        "root_velocity_local_x", "root_velocity_local_y", "root_velocity_local_z",
        "root_speed_3d", "root_speed_planar", "root_forward_speed", "root_lateral_speed",
        "root_acceleration_local_x", "root_acceleration_local_y", "root_acceleration_local_z",
        "root_yaw_rate", "root_yaw_acceleration", "path_curvature", "turn_radius",
        "stopping_distance_estimate",
    ]
    add(root_names, root_intent, "root_intent")

    pose_position, pose_velocity, pose_rotation = [], [], []
    position_names, velocity_names, rotation_names = [], [], []
    for semantic in SEMANTIC_BONES:
        idx = lookup.get(bone_key(semantic))
        if idx is None:
            continue
        pose_position.append(sampled["joint_positions_armature"][:, idx])
        pose_velocity.append(sampled["joint_velocities_armature"][:, idx])
        pose_rotation.append(sampled["joint_local_rotations_wxyz"][:, idx])
        position_names.extend([f"{semantic}_position_{axis}" for axis in ("x", "y", "z")])
        velocity_names.extend([f"{semantic}_velocity_{axis}" for axis in ("x", "y", "z")])
        rotation_names.extend([f"{semantic}_rotation_{axis}" for axis in ("w", "x", "y", "z")])
    if pose_position:
        add(position_names, np.concatenate(pose_position, axis=1), "pose_position")
        add(velocity_names, np.concatenate(pose_velocity, axis=1), "pose_velocity")
        add(rotation_names, np.concatenate(pose_rotation, axis=1), "pose_rotation")

    traj_parts, traj_names = [], []
    for h_idx, horizon in enumerate(TRAJECTORY_HORIZONS_SECONDS):
        label = f"{int(round(horizon * 1000)):04d}ms"
        traj_parts.extend((
            trajectory["future_root_positions_current_local"][:, h_idx, :][:, (0, 2)],
            trajectory["future_root_yaw_delta"][:, h_idx:h_idx + 1],
            trajectory["future_root_velocity_current_local"][:, h_idx, :][:, (0, 2)],
        ))
        traj_names.extend([f"future_{label}_x", f"future_{label}_z", f"future_{label}_yaw",
                           f"future_{label}_velocity_x", f"future_{label}_velocity_z"])
    add(traj_names, np.concatenate(traj_parts, axis=1), "future_trajectory")

    marker_contact = contacts["foot_contact_marker_contact"].astype(np.float32).reshape(n, 4)
    marker_confidence = contacts["foot_contact_marker_confidence"].astype(np.float32).reshape(n, 4)
    add(
        ["left_heel_contact", "left_ball_contact", "right_heel_contact", "right_ball_contact"],
        marker_contact, "foot_contact",
    )
    add(
        ["left_heel_contact_confidence", "left_ball_contact_confidence", "right_heel_contact_confidence", "right_ball_contact_confidence"],
        marker_confidence, "foot_contact",
    )
    balance_values = np.column_stack((
        balance["com_to_support_offset_root_local"][:, (0, 2)],
        balance["com_to_support_planar_distance"],
    ))
    # Invalid support samples are represented by zero plus an explicit validity
    # channel, never by NaN in the searchable matrix.
    add(["com_support_offset_x", "com_support_offset_z", "com_support_distance"],
        np.nan_to_num(balance_values, nan=0.0, posinf=0.0, neginf=0.0), "balance")
    add("balance_support_valid", balance["support_center_valid"].astype(np.float32), "balance")
    add(["gait_phase_sin", "gait_phase_cos"], np.column_stack((contacts["gait_phase_sin"], contacts["gait_phase_cos"])), "gait_phase")
    add("gait_phase_valid", contacts["gait_phase_valid"].astype(np.float32), "gait_phase")

    raw = np.concatenate(feature_parts, axis=1).astype(np.float32)
    groups = np.asarray(feature_groups, dtype="U32")
    weights = np.zeros(raw.shape[1], np.float32)
    for group, group_weight in SEARCH_GROUP_WEIGHTS.items():
        mask = groups == group
        dimension_count = int(np.count_nonzero(mask))
        if dimension_count:
            # Euclidean squared distance now contributes approximately
            # group_weight * mean_squared_error for this group, rather than
            # allowing 60/80-D pose groups to dominate by dimensionality.
            weights[mask] = float(group_weight) / float(dimension_count)
    unweighted = weights <= 0.0
    if np.any(unweighted):
        raise RuntimeError(f"Search features have no configured group weight: {sorted(set(groups[unweighted].tolist()))}")
    return raw, feature_names, groups, weights

# =============================================================================
# PER-CLIP / DATABASE WRITING
# =============================================================================


def save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {}
    for key, value in arrays.items():
        if isinstance(value, np.ndarray):
            clean[key] = value
        elif isinstance(value, (list, tuple)):
            clean[key] = np.asarray(value)
        elif isinstance(value, (int, float, np.number)):
            clean[key] = np.asarray([value])
    np.savez_compressed(str(path), **clean)


def process_action(armature, action, bones, clip_index: int, base_world: Matrix, floor_z_world_m: float):
    clip_id = extract_clip_id(action)
    fps = int(round(float(action_custom(action, "hmf_fps", 30))))
    frame_start = int(round(float(action_custom(action, "hmf_frame_start", action.frame_range[0]))))
    frame_end = int(round(float(action_custom(action, "hmf_frame_end", action.frame_range[1]))))
    if fps <= 0 or frame_end < frame_start:
        raise RuntimeError(f"Invalid timing metadata on Action {action.name}: fps={fps}, range={frame_start}-{frame_end}")
    if not action_has_animation(action):
        raise RuntimeError(f"Action {action.name} has no detectable animation curves/channels.")

    log(f"Sampling {clip_id}: frames {frame_start}-{frame_end} at {fps} FPS")
    sampled = sample_action(armature, action, bones, fps, frame_start, frame_end, base_world)
    root = compute_root_features(sampled, fps)
    trajectory = compute_trajectory_features(sampled, fps)
    contacts = compute_contacts(sampled, bones, fps, floor_z_world_m)
    balance = compute_balance(sampled, bones, contacts)
    search_raw, search_names, search_groups, search_weights = build_search_descriptor(
        sampled, root, trajectory, contacts, balance, bones
    )

    n = frame_end - frame_start + 1
    frame_numbers = np.arange(frame_start, frame_end + 1, dtype=np.int32)
    time_seconds = np.arange(n, dtype=np.float32) / float(fps)
    search_valid = trajectory["search_valid"].astype(bool)

    # Inertialization-ready features: local pose channels, local angular rates,
    # root rates, and derivatives. Runtime computes source-to-target deltas.
    # Storing these per frame avoids a later re-extraction pass.
    arrays = {
        "clip_id": np.asarray([clip_id], dtype="U128"),
        "action_name": np.asarray([action.name], dtype="U128"),
        "clip_index": np.asarray([clip_index], np.int32),
        "fps": np.asarray([fps], np.int32),
        "frame_start": np.asarray([frame_start], np.int32),
        "frame_end": np.asarray([frame_end], np.int32),
        "frame_numbers": frame_numbers,
        "time_seconds": time_seconds,
        "bone_names": np.asarray(sampled["bone_names"], dtype="U96"),
        "root_positions_world": sampled["root_positions_world"],
        "root_displacements_from_base_world": sampled["root_displacements_from_base_world"],
        "root_rotations_world_wxyz": sampled["root_rotations_world_wxyz"],
        "root_velocity_world": sampled["root_velocity_world"],
        "root_acceleration_world": sampled["root_acceleration_world"],
        "root_angular_velocity_world": sampled["root_angular_velocity_world"],
        "root_angular_acceleration_world": sampled["root_angular_acceleration_world"],
        "root_forward_world": root["root_forward_world"],
        "root_lateral_world": root["root_lateral_world"],
        "root_velocity_planar_world": root["root_velocity_planar_world"],
        "root_acceleration_planar_world": root["root_acceleration_planar_world"],
        "root_velocity_local": root["root_velocity_local"],
        "root_acceleration_local": root["root_acceleration_local"],
        "root_speed": root["root_speed"],
        "root_planar_speed": root["root_planar_speed"],
        "root_forward_speed": root["root_forward_speed"],
        "root_lateral_speed": root["root_lateral_speed"],
        "root_forward_acceleration": root["root_forward_acceleration"],
        "root_lateral_acceleration": root["root_lateral_acceleration"],
        "root_yaw_rate": root["root_yaw_rate"],
        "root_yaw_acceleration": root["root_yaw_acceleration"],
        "path_curvature": root["path_curvature"],
        "turn_radius": root["turn_radius"],
        "stopping_distance_estimate": root["stopping_distance_estimate"],
        "root_tangential_acceleration": root["root_tangential_acceleration"],
        "joint_positions_armature": sampled["joint_positions_armature"],
        "joint_rotations_armature_wxyz": sampled["joint_rotations_armature_wxyz"],
        "joint_positions_world": sampled["joint_positions_world"],
        "joint_tail_positions_world": sampled["joint_tail_positions_world"],
        "joint_rotations_world_wxyz": sampled["joint_rotations_world_wxyz"],
        "joint_local_positions": sampled["joint_local_positions"],
        "joint_local_rotations_wxyz": sampled["joint_local_rotations_wxyz"],
        "joint_local_scales": sampled["joint_local_scales"],
        "joint_velocities_armature": sampled["joint_velocities_armature"],
        "joint_accelerations_armature": sampled["joint_accelerations_armature"],
        "joint_velocities_world": sampled["joint_velocities_world"],
        "joint_accelerations_world": sampled["joint_accelerations_world"],
        "joint_local_velocities": sampled["joint_local_velocities"],
        "joint_local_accelerations": sampled["joint_local_accelerations"],
        "joint_local_angular_velocities": sampled["joint_local_angular_velocities"],
        "joint_armature_angular_velocities": sampled["joint_armature_angular_velocities"],
        "joint_local_angular_accelerations": sampled["joint_local_angular_accelerations"],
        "trajectory_horizons_seconds": trajectory["trajectory_horizons_seconds"],
        "future_root_positions_current_local": trajectory["future_root_positions_current_local"],
        "future_root_yaw_delta": trajectory["future_root_yaw_delta"],
        "future_root_forward_current_local": trajectory["future_root_forward_current_local"],
        "future_root_velocity_world": trajectory["future_root_velocity_world"],
        "future_root_velocity_current_local": trajectory["future_root_velocity_current_local"],
        "future_valid": trajectory["future_valid"],
        "past_trajectory_horizons_seconds": trajectory["past_trajectory_horizons_seconds"],
        "past_root_positions_current_local": trajectory["past_root_positions_current_local"],
        "past_root_yaw_delta": trajectory["past_root_yaw_delta"],
        "past_valid": trajectory["past_valid"],
        "search_valid": trajectory["search_valid"],
        "foot_names": contacts["foot_names"],
        "foot_positions_world": contacts["foot_positions_world"],
        "toe_positions_world": contacts["toe_positions_world"],
        "foot_contact_marker_names": contacts["foot_contact_marker_names"],
        "foot_contact_marker_positions_world": contacts["foot_contact_marker_positions_world"],
        "foot_contact_marker_velocities_world": contacts["foot_contact_marker_velocities_world"],
        "foot_contact_marker_speeds_world": contacts["foot_contact_marker_speeds_world"],
        "foot_contact_marker_speeds_smoothed": contacts["foot_contact_marker_speeds_smoothed"],
        "foot_contact_marker_heights_above_estimated_floor": contacts["foot_contact_marker_heights_above_estimated_floor"],
        "foot_contact_marker_contact": contacts["foot_contact_marker_contact"],
        "foot_contact_marker_candidate": contacts["foot_contact_marker_candidate"],
        "foot_contact_marker_confidence": contacts["foot_contact_marker_confidence"],
        "foot_contact_marker_events": contacts["foot_contact_marker_events"],
        "foot_contact_marker_anchor_world": contacts["foot_contact_marker_anchor_world"],
        "foot_contact_marker_anchor_root_local": contacts["foot_contact_marker_anchor_root_local"],
        "foot_contact_marker_anchor_drift": contacts["foot_contact_marker_anchor_drift"],
        "foot_contact_points_world": contacts["foot_contact_points_world"],
        "foot_speeds_world": contacts["foot_speeds_world"],
        "foot_heights_above_estimated_floor": contacts["foot_heights_above_estimated_floor"],
        "foot_contact": contacts["foot_contact"],
        "foot_contact_confidence": contacts["foot_contact_confidence"],
        "foot_contact_events": contacts["foot_contact_events"],
        "footfall_onsets": contacts["footfall_onsets"],
        "foot_contact_anchor_world": contacts["foot_contact_anchor_world"],
        "foot_contact_anchor_root_local": contacts["foot_contact_anchor_root_local"],
        "gait_phase": contacts["gait_phase"],
        "gait_phase_valid": contacts["gait_phase_valid"],
        "gait_phase_sin": contacts["gait_phase_sin"],
        "gait_phase_cos": contacts["gait_phase_cos"],
        "estimated_floor_z_world": contacts["estimated_floor_z_world"],
        "scene_unit_scale_to_m": sampled["scene_unit_scale_to_m"],
        "armature_space_scale_to_m": sampled["armature_space_scale_to_m"],
        "estimated_com_world": balance["estimated_com_world"],
        "support_center_world": balance["support_center_world"],
        "support_center_valid": balance["support_center_valid"],
        "com_to_support_offset_world": balance["com_to_support_offset_world"],
        "com_to_support_offset_root_local": balance["com_to_support_offset_root_local"],
        "com_to_support_planar_distance": balance["com_to_support_planar_distance"],
        "search_features_raw": search_raw,
        "search_feature_names": np.asarray(search_names, dtype="U128"),
        "search_feature_groups": search_groups,
        "search_feature_weights": search_weights,
    }

    clip_path = CLIP_OUTPUT_DIR / f"{clip_id}.npz"
    save_npz(clip_path, arrays)
    contact_path = CONTACT_OUTPUT_DIR / f"{clip_id}.json"
    contact_path.parent.mkdir(parents=True, exist_ok=True)
    contact_path.write_text(json.dumps(contacts["contact_events_json"], indent=2), encoding="utf-8")

    # Return only the compact searchable rows for combined database assembly.
    valid_indices = np.where(search_valid)[0].astype(np.int32)
    return {
        "clip_id": clip_id,
        "clip_index": clip_index,
        "fps": fps,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frame_count": n,
        "searchable_count": int(len(valid_indices)),
        "search_valid_indices": valid_indices,
        "search_features_raw": search_raw[valid_indices],
        "search_feature_names": search_names,
        "search_feature_groups": search_groups,
        "search_feature_weights": search_weights,
        "search_valid_mask": search_valid.astype(np.uint8),
        "clip_npz": str(clip_path.relative_to(OUTPUT_ROOT)),
        "contact_json": str(contact_path.relative_to(OUTPUT_ROOT)),
        "root_speed_mean": float(np.mean(root["root_planar_speed"])),
        "root_speed_max": float(np.max(root["root_planar_speed"])),
        "root_yaw_rate_max_abs": float(np.max(np.abs(root["root_yaw_rate"]))),
        "left_contact_frames": int(np.sum(contacts["foot_contact"][:, 0])),
        "right_contact_frames": int(np.sum(contacts["foot_contact"][:, 1])),
        "footfall_count_detected": int(len(contacts["foot_strike_events"])),
        "footfall_events": contacts["foot_strike_events"],
        "boundary_contact_events": contacts["boundary_contact_events"],
        "non_alternating_foot_strikes": contacts["non_alternating_foot_strikes"],
        "contact_marker_event_counts": contacts["contact_marker_event_counts"],
        "contact_summary": contacts["contact_summary"],
        "estimated_floor_z_world": float(contacts["estimated_floor_z_world"][0]),
        "tail_sampling_validation": sampled["tail_sampling_validation"],
    }


def main():
    if MASTER_BLEND:
        master_path = Path(MASTER_BLEND)
        if not master_path.is_file():
            raise FileNotFoundError(f"Master .blend not found: {master_path}")
        log(f"Opening master project: {master_path}")
        bpy.ops.wm.open_mainfile(filepath=str(master_path))

    current_file = bpy.data.filepath
    if not current_file:
        raise RuntimeError("No Blender project is open. Open the batch-retarget master .blend first.")

    project_root = Path(PROJECT_ROOT)
    if not project_root.exists():
        raise FileNotFoundError(
            f"PROJECT_ROOT does not exist: {project_root}. Update PROJECT_ROOT near the top of the script."
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    CLIP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CONTACT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    armature = find_target_armature()
    bones = get_pose_bones(armature)
    # The batch master is saved with no active Action and the armature object
    # restored to its base transform. Capture that transform before assigning
    # any clip Action; otherwise the first sampled frame could contaminate the
    # root-motion reference transform.
    armature.animation_data_create()
    armature.animation_data.action = None
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()
    base_world = armature.matrix_world.copy()
    log(f"Opened project: {current_file}")
    log(f"Target armature: {armature.name}")
    log(f"Deform bones sampled: {len(bones)}")
    log(f"Scene unit scale to metres: {scene.unit_settings.scale_length}")
    log(f"Armature object scale: {tuple(round(v, 6) for v in base_world.to_scale())}")

    actions = [a for a in bpy.data.actions if a.name.startswith(ACTION_PREFIX)]
    actions.sort(key=lambda a: extract_clip_id(a).lower())
    if not actions:
        raise RuntimeError(
            f"No Actions beginning with {ACTION_PREFIX!r} found. "
            "Make sure you opened the batch-retarget master .blend, not the static character FBX."
        )

    if GROUND_PLANE_Z_WORLD_M is not None:
        floor_z_world_m = float(GROUND_PLANE_Z_WORLD_M)
        if not math.isfinite(floor_z_world_m):
            raise ValueError("GROUND_PLANE_Z_WORLD_M must be a finite value in metres.")
        floor_calibration = {
            "method": "explicit user override",
            "clip_id": None,
            "percentile": None,
        }
    else:
        calibration_action = next(
            (a for a in actions if extract_clip_id(a) == GROUND_CALIBRATION_CLIP_ID),
            None,
        )
        if calibration_action is None:
            raise RuntimeError(
                f"Ground calibration Action {GROUND_CALIBRATION_CLIP_ID!r} was not found. "
                "Set GROUND_PLANE_Z_WORLD_M explicitly or restore the neutral-idle Action."
            )
        if not action_has_animation(calibration_action):
            raise RuntimeError(f"Ground calibration Action {calibration_action.name} has no animation data.")
        cal_fps = int(round(float(action_custom(calibration_action, "hmf_fps", 30))))
        cal_start = int(round(float(action_custom(calibration_action, "hmf_frame_start", calibration_action.frame_range[0]))))
        cal_end = int(round(float(action_custom(calibration_action, "hmf_frame_end", calibration_action.frame_range[1]))))
        log(f"Calibrating shared ground plane from {GROUND_CALIBRATION_CLIP_ID}")
        calibration_sample = sample_action(armature, calibration_action, bones, cal_fps, cal_start, cal_end, base_world)
        floor_z_world_m = estimate_ground_plane_z_world(calibration_sample, bones)
        floor_calibration = {
            "method": "neutral-idle RigProfile heel/ball marker positions",
            "clip_id": GROUND_CALIBRATION_CLIP_ID,
            "percentile": GROUND_CALIBRATION_PERCENTILE,
        }
        log(f"Shared ground plane Z: {floor_z_world_m:.5f} m")

    armature.animation_data.action = None
    armature.matrix_world = base_world.copy()
    scene.frame_set(1)
    bpy.context.view_layer.update()

    report = {
        "tool": "Human Motion Foundry Feature Extractor",
        "extractor_release": "5.2.1",
        "feature_version": 5,
        "source_blend": current_file,
        "target_armature": armature.name,
        "bone_count": len(bones),
        "coordinate_convention": "Blender world Z up with XY ground plane; target armature local Y up with XZ ground plane; local +Z forward and -X anatomical right; positions and linear velocities in metres and metres/second; quaternions WXYZ",
        "unit_policy": "Scene unit_settings.scale_length converts Blender world units to metres; armature-space channels additionally account for armature object scale. Root-relative trajectories use armature_space_scale_to_m exactly once.",
        "forward_axis_local": list(FORWARD_AXIS_LOCAL),
        "right_axis_local": list(RIGHT_AXIS_LOCAL),
        "local_up_axis": list(LOCAL_UP_AXIS),
        "world_up_axis": [0.0, 0.0, 1.0],
        "ground_plane_z_world_m": floor_z_world_m,
        "ground_plane_calibration": floor_calibration,
        "trajectory_horizons_seconds": list(TRAJECTORY_HORIZONS_SECONDS),
        "past_horizons_seconds": list(PAST_HORIZONS_SECONDS),
        "contact_detection_version": 8,
        "rig_contact_profile": {
            "profile_id": RIG_CONTACT_PROFILE_ID,
            "coordinate_space": "foot pose-bone local coordinates in Blender armature units",
            "markers": RIG_CONTACT_MARKERS_LOCAL,
            "mesh_dependency": False,
        },
        "contact_detection_config": {
            "marker_names": ["left_heel", "left_ball", "right_heel", "right_ball"],
            "touch_enter_height_m": CONTACT_TOUCH_ENTER_HEIGHT_M,
            "touch_exit_height_m": CONTACT_TOUCH_EXIT_HEIGHT_M,
            "height_smoothing": "none; raw sampled marker heights preserve brief touches",
            "diagnostic_speed_smoothing_radius_frames": CONTACT_SMOOTHING_RADIUS_FRAMES,
            "marker_gap_bridge_frames": CONTACT_GAP_BRIDGE_FRAMES,
            "side_union_gap_bridge_frames": FOOT_TOUCH_GAP_BRIDGE_FRAMES,
            "contact_semantics": "Per-marker hysteretic ground-proximity touch. Brief touches are retained. No minimum duration, stationary-anchor, sliding rejection or foot-plant classification is performed.",
        },
        "clips": [],
        "failures": [],
        "status": "running",
    }
    successful = []
    seen_ids = set()
    for clip_index, action in enumerate(actions):
        clip_id = extract_clip_id(action)
        if clip_id in seen_ids:
            report["failures"].append({"action": action.name, "clip_id": clip_id, "error": "Duplicate clip ID"})
            continue
        seen_ids.add(clip_id)
        try:
            result = process_action(armature, action, bones, len(successful), base_world, floor_z_world_m)
            successful.append(result)
            report["clips"].append({k: v for k, v in result.items() if not isinstance(v, np.ndarray)})
            log(f"Finished {clip_id}: {result['searchable_count']}/{result['frame_count']} searchable frames")
        except Exception as exc:
            report["failures"].append({
                "action": action.name,
                "clip_id": clip_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            log(f"FAILED {clip_id}: {type(exc).__name__}: {exc}")
            log(traceback.format_exc())

    if not successful:
        report["success_count"] = 0
        report["failure_count"] = len(report["failures"])
        report["searchable_frame_count"] = 0
        report["status"] = "failed"
        (OUTPUT_ROOT / "extraction_report.json").write_text(
            json.dumps(report, indent=2, default=json_safe), encoding="utf-8"
        )
        raise RuntimeError("No clips were successfully extracted. See extraction_report.json.")

    if REQUIRE_ALL_ACTIONS_SUCCESS and len(successful) != len(actions):
        report["success_count"] = len(successful)
        report["failure_count"] = len(report["failures"])
        report["searchable_frame_count"] = int(sum(len(item["search_valid_indices"]) for item in successful))
        report["status"] = "incomplete"
        report["database_build_aborted"] = True
        (OUTPUT_ROOT / "extraction_report.json").write_text(
            json.dumps(report, indent=2, default=json_safe), encoding="utf-8"
        )
        raise RuntimeError(
            f"Database build aborted: only {len(successful)}/{len(actions)} Actions succeeded. "
            "Inspect extraction_report.json, fix the failures, and rerun."
        )

    # One global normalization model for all searchable rows. It must be reused
    # for runtime query features; do not normalize each clip independently.
    feature_names = successful[0]["search_feature_names"]
    feature_groups = successful[0]["search_feature_groups"]
    feature_weights = successful[0]["search_feature_weights"]
    for item in successful[1:]:
        if item["search_feature_names"] != feature_names:
            raise RuntimeError("Search feature schemas differ between clips; cannot concatenate database.")

    raw_rows = np.concatenate([item["search_features_raw"] for item in successful], axis=0)
    normalized_rows, norm_median, norm_scale, norm_iqr = robust_normalize(raw_rows)
    weighted_rows = normalized_rows * np.sqrt(feature_weights.reshape(1, -1))
    if not np.all(np.isfinite(raw_rows)):
        bad = np.argwhere(~np.isfinite(raw_rows))[:10].tolist()
        raise RuntimeError(f"Non-finite values remain in searchable features; first indices: {bad}")
    if not np.all(np.isfinite(normalized_rows)) or not np.all(np.isfinite(weighted_rows)):
        raise RuntimeError("Normalization produced non-finite values.")

    clip_indices = []
    frame_indices = []
    frame_numbers = []
    time_seconds = []
    for item in successful:
        valid = item["search_valid_indices"]
        clip_indices.append(np.full(len(valid), item["clip_index"], np.int32))
        frame_indices.append(valid.astype(np.int32))
        frame_numbers.append((valid + item["frame_start"]).astype(np.int32))
        time_seconds.append((valid / float(item["fps"])).astype(np.float32))

    database_path = OUTPUT_ROOT / "MotionDatabase.npz"
    save_npz(database_path, {
        "features_raw": raw_rows,
        "features_normalized": normalized_rows,
        "features_weighted": weighted_rows,
        "feature_names": np.asarray(feature_names, dtype="U128"),
        "feature_groups": feature_groups,
        "feature_weights": feature_weights,
        "normalization_median": norm_median,
        "normalization_iqr": norm_iqr,
        "normalization_scale": norm_scale,
        "normalization_clip_abs": np.asarray([NORMALIZATION_CLIP], np.float32),
        "clip_indices": np.concatenate(clip_indices),
        "frame_indices": np.concatenate(frame_indices),
        "frame_numbers": np.concatenate(frame_numbers),
        "time_seconds": np.concatenate(time_seconds),
        "clip_ids": np.asarray([item["clip_id"] for item in successful], dtype="U128"),
        "clip_fps": np.asarray([item["fps"] for item in successful], np.int32),
        "clip_frame_starts": np.asarray([item["frame_start"] for item in successful], np.int32),
        "clip_frame_ends": np.asarray([item["frame_end"] for item in successful], np.int32),
    })

    clipped_fraction = float(np.mean(np.abs((raw_rows - norm_median) / norm_scale) >= NORMALIZATION_CLIP))
    schema = {
        "extractor_release": "5.2.1",
        "feature_version": 5,
        "coordinate_convention": report["coordinate_convention"],
        "forward_axis_local": list(FORWARD_AXIS_LOCAL),
        "right_axis_local": list(RIGHT_AXIS_LOCAL),
        "local_up_axis": list(LOCAL_UP_AXIS),
        "world_up_axis": [0.0, 0.0, 1.0],
        "ground_plane_z_world_m": floor_z_world_m,
        "ground_plane_calibration": floor_calibration,
        "trajectory_horizons_seconds": list(TRAJECTORY_HORIZONS_SECONDS),
        "past_horizons_seconds": list(PAST_HORIZONS_SECONDS),
        "quaternion_order": "wxyz",
        "search_feature_names": feature_names,
        "search_feature_groups": feature_groups.tolist(),
        "search_feature_weights": feature_weights.tolist(),
        "search_group_weights": SEARCH_GROUP_WEIGHTS,
        "search_group_weighting": "Each feature dimension receives group_weight / dimensions_in_group; squared Euclidean distance therefore approximates a weighted mean squared error per group.",
        "search_group_dimension_counts": {g: int(np.count_nonzero(feature_groups == g)) for g in SEARCH_GROUP_WEIGHTS},
        "normalization": {
            "method": "global robust median scaling; runtime denominator is scale, distinct from raw IQR where fallbacks apply",
            "clip_abs": NORMALIZATION_CLIP,
            "fraction_of_raw_normalized_values_clipped": clipped_fraction,
            "median": norm_median.tolist(),
            "iqr": norm_iqr.tolist(),
            "scale": norm_scale.tolist(),
            "epsilon": NORMALIZATION_EPSILON,
            "runtime_rule": "normalized = clip((query_raw - median) / scale, -clip_abs, +clip_abs); weighted = normalized * sqrt(feature_weights)",
        },
        "raw_clip_npz_fields": [
            "root positions/rotations/velocities/accelerations",
            "joint armature-space/world-space positions, pose-bone tail positions, and rotations",
            "joint local transforms and first/second derivatives",
            "future and past root trajectories",
            "per-marker heel/ball positions, velocities, touch masks, proximity confidence and touch-event diagnostics",
            "estimated COM/support features",
            "raw compact search descriptor",
        ],
        "contact_heuristic": {
            "contact_detection_version": 8,
            "markers": ["left_heel", "left_ball", "right_heel", "right_ball"],
            "marker_geometry": {
                "method": "fixed skeleton-dependent virtual markers transformed by evaluated foot pose-bone matrices",
                "rig_profile_id": RIG_CONTACT_PROFILE_ID,
                "rig_profile": RIG_CONTACT_MARKERS_LOCAL,
                "mesh_dependency": False,
            },
            "touch_enter_height_m": CONTACT_TOUCH_ENTER_HEIGHT_M,
            "touch_exit_height_m": CONTACT_TOUCH_EXIT_HEIGHT_M,
            "height_smoothing": "none; raw sampled marker heights preserve brief touches",
            "diagnostic_speed_smoothing_radius_frames": CONTACT_SMOOTHING_RADIUS_FRAMES,
            "marker_gap_bridge_frames": CONTACT_GAP_BRIDGE_FRAMES,
            "side_union_gap_bridge_frames": FOOT_TOUCH_GAP_BRIDGE_FRAMES,
            "footfall_marker_union_gap_frames": FOOTFALL_CLUSTER_GAP_FRAMES,
            "footfall_single_frame_graze_suppression_gap_frames": FOOTFALL_GRAZE_SUPPRESS_GAP_FRAMES,
            "footfall_aggregation": "independent per-foot union of heel/ball marker-touch intervals; isolated single-frame episodes remain candidates, but are not separate footfalls when adjacent to a multi-frame same-foot episode",
            "contact_semantics": "foot_contact_marker_contact stores four hysteretic heel/ball ground-proximity touch channels. Brief touches are retained; no foot-plant or stationary-anchor classification is performed.",
            "floor_estimate": "one shared world-Z floor calibrated from neutral-idle RigProfile heel/ball markers; can be overridden with GROUND_PLANE_Z_WORLD_M",
            "touch_diagnostics": ["minimum_clearance_m", "median_clearance_m", "p95_clearance_m", "maximum_ground_penetration_m", "mean_horizontal_speed_mps", "p95_horizontal_speed_mps", "max_horizontal_speed_mps", "horizontal_path_length_m", "net_horizontal_displacement_m"],
            "support_validity": "Balance offsets are approximate kinematic offsets to currently touched heel/ball marker positions, not physical center-of-pressure estimates.",
            "gait_phase_convention": "PFNN-style alternating foot-touch onsets: right onset=0, left onset=0.5; linearly interpolated and stored as normalized cycle [0,1).",
            "gait_phase_validity": "Gait phase is valid only between observed consecutive alternating foot-touch onsets; samples before the first and after the last onset remain invalid.",
            "warning": "Kinematic ground-proximity touches are not ground-truth pressure measurements. RigProfile marker coordinates and touch-height thresholds require Blender visual validation.",
        },
        "clips": [{
            "clip_id": item["clip_id"],
            "clip_index": item["clip_index"],
            "fps": item["fps"],
            "frame_start": item["frame_start"],
            "frame_end": item["frame_end"],
            "frame_count": item["frame_count"],
            "searchable_count": item["searchable_count"],
            "clip_npz": item["clip_npz"],
        } for item in successful],
    }
    (OUTPUT_ROOT / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    # Leave the open Blender scene in its neutral reference state.
    armature.animation_data.action = None
    armature.matrix_world = base_world.copy()
    for pose_bone in armature.pose.bones:
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    report["success_count"] = len(successful)
    report["failure_count"] = len(report["failures"])
    report["searchable_frame_count"] = int(len(raw_rows))
    report["status"] = "complete"
    report["database_path"] = str(database_path)
    report["feature_schema_path"] = str(OUTPUT_ROOT / "feature_schema.json")
    (OUTPUT_ROOT / "extraction_report.json").write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    log("=" * 72)
    log(f"EXTRACTION COMPLETE: {len(successful)}/{len(actions)} clips")
    log(f"Searchable frames: {len(raw_rows)}")
    log(f"Database: {database_path}")
    log(f"Schema: {OUTPUT_ROOT / 'feature_schema.json'}")
    log(f"Failures: {len(report['failures'])}")
    if report["failures"]:
        log("Some clips failed. Check extraction_report.json and Blender console.")


if __name__ == "__main__":
    main()

# Expected location:
# HumanMotionFoundry/Extractor/hmf_feature_extractor.py
#
# Background usage (run from a Windows command prompt / PowerShell):
# blender --background "<project>\Retargeted\Blender\HMF_Batch_Retargeted.blend" --python "<project>\Extractor\hmf_feature_extractor.py"
#
# The project root is discovered from this script's location. Outputs are
# written to <project>/Retargeted/Features/.
