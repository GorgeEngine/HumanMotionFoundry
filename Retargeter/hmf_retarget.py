#!/usr/bin/env python3

"""Human Motion Foundry: first-pass SOMA BVH -> Retarget Skeleton.

Place this script beside:
  - Target.fbx
  - 35_jog_to_strafe_right_rootfixed.bvh

Run from Blender (3.6+ recommended):
  blender --python hmf_retarget_ybot.py

This is a ONE-CLIP calibration pass. It creates a .blend with the Y Bot,
source BVH armature (hidden), and a baked action on the Y Bot. Review the
result before batch-retargeting the collection.

Assumptions:
  - Kimodo's corrected BVH positional values are centimetres.
  - Both FBX and BVH are imported using Blender's default Y-up conversion.
  - Source outer bone `Root` contains root translation/rotation; Hips is
    the first deform joint. Root motion is transferred to the target
    armature object, not duplicated onto Y Bot's Hips bone.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def get_current_script_path():
    """Return the saved path of this script in Blender's Text Editor or Python."""
    # Imported modules (for example hmf_retarget imported by the batch runner)
    # must use their own __file__, not the currently visible Text Editor block.
    if globals().get("__name__") != "__main__" and "__file__" in globals():
        return os.path.abspath(__file__)

    # Running directly from Blender's Text Editor.
    if bpy.context.space_data and bpy.context.space_data.type == "TEXT_EDITOR":
        text_block = bpy.context.space_data.text
        if text_block and text_block.filepath:
            return bpy.path.abspath(text_block.filepath)
        print("[HMF] Script is internal to the .blend file or has not been saved to disk.")
        return None

    # External script / CLI / add-on fallback.
    if "__file__" in globals():
        return os.path.abspath(__file__)
    return None


def find_project_root(script_path):
    """Find the HumanMotionFoundry root by locating its project directories."""
    if not script_path:
        raise RuntimeError(
            "Cannot determine the script location. Save this Python script to disk "
            "inside the HumanMotionFoundry project before running it."
        )
    script_dir = Path(script_path).resolve().parent
    for candidate in (script_dir, *script_dir.parents):
        if (candidate / "Corrected").is_dir() and (candidate / "Retargeter").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not locate the HumanMotionFoundry project root from {script_path}. "
        "Expected an ancestor containing both Corrected/ and Retargeter/."
    )


# ---------------------------------------------------------------------------
# User paths / settings
# ---------------------------------------------------------------------------

# Resolve paths from this saved script. Keep the script beside Target.fbx
# in HumanMotionFoundry/Retargeter/.
SCRIPT_PATH = get_current_script_path()
if not SCRIPT_PATH:
    raise RuntimeError(
        "Save hmf_retarget.py to disk inside HumanMotionFoundry/Retargeter/ "
        "before running it from Blender's Text Editor."
    )
HERE = Path(SCRIPT_PATH).resolve().parent
PROJECT_ROOT = find_project_root(SCRIPT_PATH)
TARGET_FBX = HERE / "Target.fbx"
SOURCE_BVH = PROJECT_ROOT / "Corrected" / "35_jog_to_strafe_right_rootfixed.bvh"
OUTPUT_BLEND = PROJECT_ROOT / "Retargeted" / "Blender" / "HMF_35_JogToStrafeRight_Retargeted.blend"
OUTPUT_FBX = PROJECT_ROOT / "Retargeted" / "Animations" / "35_jog_to_strafe_right.fbx"

# BVH stores spatial values in cm; FBX Mixamo characters are normally metres
# after Blender FBX import, so convert BVH import coordinates by 0.01.
BVH_GLOBAL_SCALE = 0.01

# Keep False for the first validation. The .blend is the main deliverable.
EXPORT_FBX = False

# Source bone -> Mixamo Y Bot bone.
# The source SOMA rig has an extra spine segment and two neck segments. The
# mapping samples the lower/upper ends of those chains onto Mixamo's chain.
CORE_MAP = [
    ("Hips", "mixamorig:Hips"),
    ("Spine1", "mixamorig:Spine"),
    ("Spine2", "mixamorig:Spine1"),
    ("Chest", "mixamorig:Spine2"),
    ("Neck2", "mixamorig:Neck"),
    ("Head", "mixamorig:Head"),
    ("LeftShoulder", "mixamorig:LeftShoulder"),
    ("LeftArm", "mixamorig:LeftArm"),
    ("LeftForeArm", "mixamorig:LeftForeArm"),
    ("LeftHand", "mixamorig:LeftHand"),
    ("RightShoulder", "mixamorig:RightShoulder"),
    ("RightArm", "mixamorig:RightArm"),
    ("RightForeArm", "mixamorig:RightForeArm"),
    ("RightHand", "mixamorig:RightHand"),
    ("LeftLeg", "mixamorig:LeftUpLeg"),
    ("LeftShin", "mixamorig:LeftLeg"),
    ("LeftFoot", "mixamorig:LeftFoot"),
    ("LeftToeBase", "mixamorig:LeftToeBase"),
    ("RightLeg", "mixamorig:RightUpLeg"),
    ("RightShin", "mixamorig:RightLeg"),
    ("RightFoot", "mixamorig:RightFoot"),
    ("RightToeBase", "mixamorig:RightToeBase"),
]

# Finger mapping is optional. These bones are only included when both rigs
# contain the corresponding segment.
for side in ("Left", "Right"):
    for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        for segment in (1, 2, 3):
            CORE_MAP.append((
                f"{side}Hand{finger}{segment}",
                f"mixamorig:{side}Hand{finger}{segment}",
            ))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def log(message: str) -> None:
    print(f"[HMF YBOT] {message}")


def bone_key(name: str) -> str:
    # Mixamo FBX names commonly have the `mixamorig:` prefix.
    return name.split(":")[-1].replace(" ", "").lower()


def armature_objects(objects):
    return [obj for obj in objects if obj.type == "ARMATURE"]


def find_armature(objects, required_names):
    required = {bone_key(n) for n in required_names}
    for obj in armature_objects(objects):
        found = {bone_key(b.name) for b in obj.data.bones}
        if required.issubset(found):
            return obj
    return None


def bone_lookup(armature):
    return {bone_key(b.name): b.name for b in armature.data.bones}


def world_height(armature):
    points = []
    for bone in armature.data.bones:
        points.append(armature.matrix_world @ bone.head_local)
        points.append(armature.matrix_world @ bone.tail_local)
    if not points:
        raise RuntimeError(f"No bones found in {armature.name}")
    return max(p.z for p in points) - min(p.z for p in points)


def parse_bvh_fps(path: Path) -> int:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    match = re.search(r"Frame\s+Time:\s*([0-9.eE+-]+)", text)
    if not match:
        return 30
    frame_time = float(match.group(1))
    return max(1, round(1.0 / frame_time))


def enable_bvh_importer():
    if hasattr(bpy.ops.import_anim, "bvh"):
        return
    # Blender versions that package the importer as an add-on/extension.
    for module in ("io_anim_bvh", "bl_ext.blender_org.io_anim_bvh"):
        try:
            bpy.ops.preferences.addon_enable(module=module)
            if hasattr(bpy.ops.import_anim, "bvh"):
                return
        except Exception:
            pass
    raise RuntimeError(
        "BVH import operator is unavailable. Enable/install Blender's "
        "BVH animation importer (io_anim_bvh), then rerun this script."
    )


def set_active_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def retarget_frame(source_arm, target_arm, mapping, frame, source_root_rest,
                   target_base_world, source_height, target_height):
    scene = bpy.context.scene
    scene.frame_set(frame)
    bpy.context.view_layer.update()

    src_root = source_arm.pose.bones.get("Root")
    if src_root is None:
        raise RuntimeError("Source BVH has no pose bone named 'Root'.")

    # Remove Root's animated transform from the source pose. That transform
    # will be applied once to the Y Bot armature object as in-place root motion.
    root_delta_arm = src_root.matrix @ source_root_rest.inverted()
    root_delta_world = (
        source_arm.matrix_world
        @ root_delta_arm
        @ source_arm.matrix_world.inverted()
    )

    # Transfer root displacement with the target/source character-height ratio.
    scale_ratio = target_height / source_height
    root_delta_world.translation *= scale_ratio
    target_arm.matrix_world = root_delta_world @ target_base_world
    target_arm.rotation_mode = "QUATERNION"
    target_arm.keyframe_insert(data_path="location", frame=frame)
    target_arm.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    target_arm.keyframe_insert(data_path="scale", frame=frame)

    source_world_basis = source_arm.matrix_world.to_3x3()
    target_world_basis = target_base_world.to_3x3()
    source_world_basis_inv = source_world_basis.inverted()
    target_world_basis_inv = target_world_basis.inverted()

    root_delta_inv = root_delta_arm.inverted()

    # CORE_MAP is ordered parent-first, so setting each matrix updates the
    # parent space before its descendants are processed.
    for source_name, target_name in mapping:
        source_pb = source_arm.pose.bones.get(source_name)
        target_pb = target_arm.pose.bones.get(target_name)
        if source_pb is None or target_pb is None:
            continue

        source_rest = source_pb.bone.matrix_local
        source_pose_without_root = root_delta_inv @ source_pb.matrix

        # Global rotation delta relative to the source rest pose.
        source_delta = (
            source_pose_without_root.to_3x3()
            @ source_rest.to_3x3().inverted()
        )

        # Express that delta in world space, then in target armature space.
        delta_world = source_world_basis @ source_delta @ source_world_basis_inv
        delta_target = target_world_basis_inv @ delta_world @ target_world_basis

        target_rest = target_pb.bone.matrix_local
        desired_rotation = delta_target @ target_rest.to_3x3()

        # IMPORTANT: preserve the evaluated head position after the parent
        # has already been retargeted for this frame. Using target_rest.translation
        # here resets every child bone to its unanimated armature-space position,
        # cancelling parent motion and visibly disconnecting limbs/hands/feet.
        current_pose_matrix = target_pb.matrix.copy()
        desired_matrix = Matrix.LocRotScale(
            current_pose_matrix.translation,
            desired_rotation.to_quaternion(),
            current_pose_matrix.to_scale(),
        )

        target_pb.rotation_mode = "QUATERNION"
        target_pb.matrix = desired_matrix
        bpy.context.view_layer.update()

        target_pb.keyframe_insert(data_path="location", frame=frame, group=target_name)
        target_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=target_name)
        target_pb.keyframe_insert(data_path="scale", frame=frame, group=target_name)


def main():
    log(f"Asset directory: {HERE}")
    log(f"Target FBX: {TARGET_FBX}")
    log(f"Source BVH: {SOURCE_BVH}")

    if not TARGET_FBX.is_file():
        raise FileNotFoundError(f"Missing target FBX: {TARGET_FBX}")
    if not SOURCE_BVH.is_file():
        raise FileNotFoundError(f"Missing source BVH: {SOURCE_BVH}")

    # Import target skeleton.
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(
        filepath=str(TARGET_FBX),
        use_anim=False,
        automatic_bone_orientation=False,
        global_scale=1.0,
        axis_forward="-Z",
        axis_up="Y",
    )
    target_objects = list(set(bpy.data.objects) - before)
    target_arm = find_armature(target_objects, ["mixamorig:Hips", "mixamorig:Head"])
    if target_arm is None:
        raise RuntimeError(
            "Could not identify Y Bot armature with Mixamo Hips and Head bones. "
            "Imported armatures: " + ", ".join(o.name for o in armature_objects(target_objects))
        )
    target_arm.name = "HMF_YBot_Armature"
    target_base_world = target_arm.matrix_world.copy()

    log(f"Target armature: {target_arm.name}")
    log(f"Target bones: {len(target_arm.data.bones)}")

    # Import source BVH. Scale cm -> metres and convert into Blender's scene axes.
    enable_bvh_importer()
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(
        filepath=str(SOURCE_BVH),
        global_scale=BVH_GLOBAL_SCALE,
        frame_start=1,
        use_fps_scale=False,
        update_scene_fps=False,
        update_scene_duration=True,
        use_cyclic=False,
        rotate_mode="NATIVE",
    )
    source_objects = list(set(bpy.data.objects) - before)
    source_arm = find_armature(source_objects, ["Root", "Hips", "Spine1"])
    if source_arm is None:
        raise RuntimeError(
            "Could not identify imported SOMA BVH armature with Root/Hips/Spine1. "
            "Imported armatures: " + ", ".join(o.name for o in armature_objects(source_objects))
        )
    source_arm.name = "HMF_SOMA_Source_35"
    source_arm.animation_data.action.name = "SOURCE_35_JogToStrafeRight"

    log(f"Source armature: {source_arm.name}")
    log(f"Source bones: {len(source_arm.data.bones)}")

    source_root_data = source_arm.data.bones.get("Root")
    if source_root_data is None:
        raise RuntimeError("Source Root rest bone not found.")
    source_root_rest = source_root_data.matrix_local.copy()

    source_height = world_height(source_arm)
    target_height = world_height(target_arm)
    if source_height <= 1e-6 or target_height <= 1e-6:
        raise RuntimeError(
            f"Invalid rig height: source={source_height}, target={target_height}"
        )
    log(f"Source rig height: {source_height:.4f} Blender units")
    log(f"Target rig height: {target_height:.4f} Blender units")
    log(f"Root translation scale ratio: {target_height / source_height:.5f}")

    src_lookup = bone_lookup(source_arm)
    tgt_lookup = bone_lookup(target_arm)
    mapping = []
    missing = []
    optional_missing = []

    optional_sources = {
        f"{side}Hand{finger}{segment}"
        for side in ("Left", "Right")
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")
        for segment in (1, 2, 3)
    }

    for source_name, target_name in CORE_MAP:
        source_actual = src_lookup.get(bone_key(source_name))
        target_actual = tgt_lookup.get(bone_key(target_name))
        if source_actual and target_actual:
            mapping.append((source_actual, target_actual))
        elif source_name in optional_sources:
            optional_missing.append((source_name, target_name))
        else:
            missing.append((source_name, target_name))

    if missing:
        raise RuntimeError(
            "Required bone mappings are missing:\n" +
            "\n".join(f"  {s} -> {t}" for s, t in missing)
        )

    log(f"Mapped {len(mapping)} bones.")
    if optional_missing:
        log(f"Optional finger mappings unavailable: {len(optional_missing)}")

    # Create a fresh action on the target rig.
    target_arm.animation_data_clear()
    target_arm.animation_data_create()
    action = bpy.data.actions.new("HMF_35_JogToStrafeRight")
    target_arm.animation_data.action = action

    scene = bpy.context.scene
    fps = parse_bvh_fps(SOURCE_BVH)
    scene.render.fps = fps
    scene.render.fps_base = 1.0

    source_action = source_arm.animation_data.action
    if source_action is None:
        raise RuntimeError("Imported BVH has no animation action.")
    frame_start = int(round(source_action.frame_range[0]))
    frame_end = int(round(source_action.frame_range[1]))
    if frame_end <= frame_start:
        raise RuntimeError(f"Invalid source action range: {source_action.frame_range}")

    scene.frame_start = frame_start
    scene.frame_end = frame_end

    log(f"Baking frames {frame_start}..{frame_end} at {fps} FPS")
    for frame in range(frame_start, frame_end + 1):
        retarget_frame(
            source_arm,
            target_arm,
            mapping,
            frame,
            source_root_rest,
            target_base_world,
            source_height,
            target_height,
        )
        if (frame - frame_start) % 25 == 0:
            log(f"Processed frame {frame}/{frame_end}")

    # Use linear interpolation for faithful source timing; motion smoothing can
    # be added later after checking the first retargeted result.
    if target_arm.animation_data and target_arm.animation_data.action:
        # Legacy Action API (Blender 3.x / early 4.x). Newer layered Actions
        # may not expose .fcurves directly; keyframes remain valid in that case.
        try:
            for fcurve in target_arm.animation_data.action.fcurves:
                for key in fcurve.keyframe_points:
                    key.interpolation = "LINEAR"
        except (AttributeError, RuntimeError):
            log("Could not set interpolation through legacy FCurve API; kept Blender defaults.")

    # Keep source rig in the scene for debugging but hide it from viewport/render.
    source_arm.hide_set(True)
    source_arm.hide_render = True

    scene.frame_set(frame_start)
    bpy.context.view_layer.update()

    # Select target Y Bot objects for easy inspection/export.
    bpy.ops.object.select_all(action="DESELECT")
    for obj in target_objects:
        if obj.name in bpy.data.objects:
            obj.select_set(True)
    bpy.context.view_layer.objects.active = target_arm

    OUTPUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FBX.parent.mkdir(parents=True, exist_ok=True)
    log(f"Saving Blender project: {OUTPUT_BLEND}")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUTPUT_BLEND))

    if EXPORT_FBX:
        log(f"Exporting FBX: {OUTPUT_FBX}")
        bpy.ops.export_scene.fbx(
            filepath=str(OUTPUT_FBX),
            use_selection=True,
            object_types={"ARMATURE", "MESH", "EMPTY"},
            add_leaf_bones=False,
            bake_anim=True,
            bake_anim_use_all_actions=False,
            bake_anim_force_startend_keying=True,
            axis_forward="-Z",
            axis_up="Y",
        )

    log("Retarget complete. Open the saved .blend and play the timeline.")
    log("Inspect root travel, forward-facing orientation, shoulders, hips and foot contacts.")


if __name__ == "__main__":
    main()
