#!/usr/bin/env python3
"""Human Motion Foundry: batch retarget SOMA BVHs to Mixamo Y Bot.

Run from Blender's Scripting workspace (Blender 3.6+ recommended).
Requires this script beside hmf_retarget.py and the Target FBX,
with the project-root folder structure configured below.

Outputs:
  Retargeted/Character/YBot_Skeleton.fbx
  Retargeted/Animations/<clip>.fbx       one animation per FBX
  Retargeted/RootMotion/<clip>.csv       armature-object root track, per frame
  Retargeted/Metadata/<clip>.json        clip import/export metadata
  Blender/HMF_YBot_Batch_Retargeted.blend
  Reports/retarget_report.json

The script reuses the validated v2 retargeting functions. The root transform
is animated on the armature object, as in the successfully validated v2 setup.
The FBX exporter bakes this object transform along with the armature animation.
Round-trip this first in the target engine before treating the FBX root track
as production-ready; the CSV is retained as an independent root-motion source.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import traceback
from datetime import datetime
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


# ===========================================================================
# USER CONFIGURATION: EDIT THESE PATHS
# ===========================================================================

# Derive the project root from this saved script location.
# Keep this script inside HumanMotionFoundry/Retargeter/.
SCRIPT_PATH = get_current_script_path()
PROJECT_ROOT = find_project_root(SCRIPT_PATH)

# Tools and target character live in the Retargeter subfolder.
RETARGETER_DIR = PROJECT_ROOT / "Retargeter"
TARGET_FBX = RETARGETER_DIR / "Target.fbx"
RETARGET_CORE = RETARGETER_DIR / "hmf_retarget.py"

# Source animation files stay in the main project's Corrected folder.
CORRECTED_BVH_DIR = PROJECT_ROOT / "Corrected"

# Smoke-test output stays inside Retargeter. Final batch output goes to
# PROJECT_ROOT / "Retargeted" after the single-clip round-trip is approved.
RUN_MODE = "full"  # Change to "full" after validating sequence 35.
OUTPUT_ROOT = (
    RETARGETER_DIR / "_smoke_test_output"
    if RUN_MODE == "smoke"
    else PROJECT_ROOT / "Retargeted"
)

# The manual review identified 38 as unsuitable. Keep it out of the first
# approved batch. Sequence 33 is retained but exported with corrected naming:
# it is a left strafe, not a left-to-right reversal.
EXCLUDED_SOURCE_STEMS = {
    "38_recover_lateral_stumble",
}

OUTPUT_NAME_OVERRIDES = {
    "33_strafe_left_to_right": "33_strafe_left_reclassified",
}

# Optional smoke test. Leave as None for the complete batch. For a first
# export validation, set to {"35_jog_to_strafe_right"} and use a separate
# OUTPUT_ROOT, then set back to None for the full batch.
ONLY_SOURCE_STEMS = {"35_jog_to_strafe_right"} if RUN_MODE == "smoke" else None

# Export one clip per FBX. Export skeleton/mesh separately once.
EXPORT_CHARACTER_FBX = True
EXPORT_ANIMATION_FBXS = True
SAVE_MASTER_BLEND = True
EXPORT_ROOT_MOTION_CSV = True

# Safety: stop if a previous test file is already in the output location.
# Change to True only when you deliberately want to overwrite the batch output.
OVERWRITE_OUTPUTS = False

# ===========================================================================
# COMMON HELPERS
# ===========================================================================


def log(message: str) -> None:
    print(f"[HMF BATCH] {message}")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def import_retarget_core(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing validated retarget core: {path}")
    spec = importlib.util.spec_from_file_location("hmf_retarget_core", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load retarget helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_bvh_importer(core) -> None:
    core.enable_bvh_importer()


def set_selection(objects, active=None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        if obj is not None and obj.name in bpy.data.objects:
            obj.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active


def fbx_export(filepath: Path, options: dict) -> None:
    """Call FBX exporter using only properties supported by this Blender."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    try:
        properties = {
            prop.identifier
            for prop in bpy.ops.export_scene.fbx.get_rna_type().properties
        }
        filtered = {key: value for key, value in options.items() if key in properties}
        ignored = sorted(set(options) - set(filtered))
        if ignored:
            log(f"FBX options unavailable in this Blender version (ignored): {ignored}")
        result = bpy.ops.export_scene.fbx(filepath=str(filepath), **filtered)
        if "FINISHED" not in result:
            raise RuntimeError(f"FBX export did not finish: {filepath} ({result})")
    except Exception:
        log(f"FBX export failed: {filepath}")
        raise
    if not filepath.is_file() or filepath.stat().st_size == 0:
        raise RuntimeError(f"FBX export file missing or empty: {filepath}")


def base_fbx_options() -> dict:
    return {
        "use_selection": True,
        "use_visible": False,
        "global_scale": 1.0,
        "apply_unit_scale": True,
        "apply_scale_options": "FBX_SCALE_ALL",
        "use_space_transform": True,
        "bake_space_transform": False,
        "object_types": {"ARMATURE", "MESH"},
        "use_mesh_modifiers": True,
        "use_custom_props": False,
        "add_leaf_bones": False,
        "use_armature_deform_only": False,
        "armature_nodetype": "NULL",
        "primary_bone_axis": "Y",
        "secondary_bone_axis": "X",
        "path_mode": "AUTO",
        "axis_forward": "-Z",
        "axis_up": "Y",
    }


def export_character(target_arm, target_objects, path: Path) -> None:
    # Static reference FBX: mesh and skeleton, no animation.
    if target_arm.animation_data:
        target_arm.animation_data.action = None
    set_selection(target_objects, target_arm)
    options = base_fbx_options()
    options.update({
        "object_types": {"ARMATURE", "MESH"},
        "bake_anim": False,
    })
    log(f"Exporting static Y Bot skeleton: {path}")
    fbx_export(path, options)


def reset_target_for_action(target_arm, target_base_world, action) -> None:
    target_arm.animation_data_create()
    target_arm.animation_data.action = action
    target_arm.matrix_world = target_base_world.copy()

    # Avoid carrying the final pose of the previous clip into the next clip.
    for pose_bone in target_arm.pose.bones:
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def build_mapping(core, source_arm, target_arm):
    src_lookup = core.bone_lookup(source_arm)
    tgt_lookup = core.bone_lookup(target_arm)
    mapping = []
    missing = []
    optional_missing = []

    optional_sources = {
        f"{side}Hand{finger}{segment}"
        for side in ("Left", "Right")
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")
        for segment in (1, 2, 3)
    }

    for source_name, target_name in core.CORE_MAP:
        source_actual = src_lookup.get(core.bone_key(source_name))
        target_actual = tgt_lookup.get(core.bone_key(target_name))
        if source_actual and target_actual:
            mapping.append((source_actual, target_actual))
        elif source_name in optional_sources:
            optional_missing.append((source_name, target_name))
        else:
            missing.append((source_name, target_name))

    if missing:
        raise RuntimeError(
            "Required bone mappings are missing:\n" +
            "\n".join(f"  {source} -> {target}" for source, target in missing)
        )
    return mapping, optional_missing


def read_bvh_root_positions(path: Path):
    """Read the first ROOT channel block to check the special mirrored clip."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    try:
        motion_index = next(i for i, line in enumerate(lines) if line.strip().upper() == "MOTION")
    except StopIteration as exc:
        raise ValueError(f"No MOTION section in {path}") from exc

    channel_names = None
    for line in lines[:motion_index]:
        stripped = line.strip()
        if stripped.upper().startswith("CHANNELS "):
            parts = stripped.split()
            count = int(parts[1])
            channel_names = parts[2:]
            if len(channel_names) != count:
                raise ValueError(f"Malformed root channels in {path}")
            break
    if channel_names is None:
        raise ValueError(f"No root CHANNELS block in {path}")

    start = motion_index + 3
    frame_rows = [line.split() for line in lines[start:] if line.strip()]
    if not frame_rows:
        raise ValueError(f"No motion frames in {path}")
    indices = {name.lower(): i for i, name in enumerate(channel_names)}
    required = ("xposition", "yposition", "zposition")
    if not all(name in indices for name in required):
        raise ValueError(f"Root position channels missing in {path}")

    positions = []
    for row in frame_rows:
        if len(row) < len(channel_names):
            raise ValueError(f"Malformed frame row in {path}")
        positions.append(tuple(float(row[indices[name]]) for name in required))
    return positions


def verify_mirrored_34(corrected_dir: Path) -> None:
    """Fail early if sequence 34 is still the old generated version."""
    path34 = corrected_dir / "34_jog_to_strafe_left_rootfixed.bvh"
    path35 = corrected_dir / "35_jog_to_strafe_right_rootfixed.bvh"
    if not path34.is_file() or not path35.is_file():
        raise FileNotFoundError("Sequence 34 or 35 corrected BVH is missing.")

    p34 = read_bvh_root_positions(path34)
    p35 = read_bvh_root_positions(path35)
    if len(p34) != len(p35):
        raise RuntimeError("Mirrored 34 and reference 35 have different frame counts.")

    # This project mirror is a reflection across X: X changes sign; Y and Z
    # remain unchanged. Compare frame-by-frame, not just end displacement.
    max_error = 0.0
    for left, right in zip(p34, p35):
        expected = (-right[0], right[1], right[2])
        max_error = max(max_error, *(abs(left[i] - expected[i]) for i in range(3)))

    if max_error > 2e-3:  # BVH values are in cm; allow 0.002 cm rounding tolerance.
        raise RuntimeError(
            "Sequence 34 does not appear to be the mirrored-from-35 file. "
            f"Maximum frame-wise root reflection error is {max_error:.6f} BVH units. "
            "Merge 34_jog_to_strafe_left_mirrored_bundle.zip into the parent folder "
            "of HumanMotionFoundry so it overwrites Corrected/34_jog_to_strafe_left_rootfixed.bvh, "
            "then rerun. No batch outputs have been generated yet."
        )
    log(f"Verified mirrored sequence 34 against 35 (max root reflection error {max_error:.6g}).")


def import_source_bvh(core, path: Path, clip_id: str):
    ensure_bvh_importer(core)
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(
        filepath=str(path),
        global_scale=core.BVH_GLOBAL_SCALE,
        frame_start=1,
        use_fps_scale=False,
        update_scene_fps=False,
        update_scene_duration=True,
        use_cyclic=False,
        rotate_mode="NATIVE",
    )
    source_objects = list(set(bpy.data.objects) - before)
    source_arm = core.find_armature(source_objects, ["Root", "Hips", "Spine1"])
    if source_arm is None:
        raise RuntimeError(
            f"Could not identify SOMA armature in {path.name}. Imported armatures: "
            + ", ".join(obj.name for obj in source_objects if obj.type == "ARMATURE")
        )
    source_arm.name = f"HMF_SOMA_Source_{clip_id}"
    if source_arm.animation_data and source_arm.animation_data.action:
        source_arm.animation_data.action.name = f"SOURCE_{clip_id}"
    return source_arm, source_objects


def remove_source_objects(source_objects) -> None:
    actions = []
    armature_data = []
    for obj in source_objects:
        if obj.type == "ARMATURE":
            if obj.animation_data and obj.animation_data.action:
                actions.append(obj.animation_data.action)
            armature_data.append(obj.data)
    for obj in source_objects:
        if obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    for action in actions:
        if action.users == 0:
            bpy.data.actions.remove(action)
    for data in armature_data:
        if data.users == 0:
            bpy.data.armatures.remove(data)


def export_animation(target_arm, action, frame_start: int, frame_end: int,
                     fps: int, path: Path) -> None:
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = frame_start
    scene.frame_end = frame_end
    scene.frame_set(frame_start)
    bpy.context.view_layer.update()

    target_arm.animation_data.action = action
    set_selection([target_arm], target_arm)

    options = base_fbx_options()
    options.update({
        "object_types": {"ARMATURE"},
        "bake_anim": True,
        "bake_anim_use_all_bones": True,
        "bake_anim_use_nla_strips": False,
        "bake_anim_use_all_actions": False,
        "bake_anim_force_startend_keying": True,
        "bake_anim_step": 1.0,
        "bake_anim_simplify_factor": 0.0,
    })
    log(f"Exporting animation FBX: {path.name} ({frame_start}-{frame_end}, {fps} FPS)")
    fbx_export(path, options)


def export_root_motion_csv(target_arm, target_base_world, action,
                           frame_start: int, frame_end: int, fps: int,
                           path: Path) -> None:
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    target_arm.animation_data.action = action
    path.parent.mkdir(parents=True, exist_ok=True)

    base_inverse = target_base_world.inverted()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame", "time_seconds",
            "root_x", "root_y", "root_z",
            "root_qw", "root_qx", "root_qy", "root_qz",
        ])
        for frame in range(frame_start, frame_end + 1):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            evaluated = target_arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
            # v2 stores root motion on the armature object: M = D * base.
            root_delta = evaluated.matrix_world @ base_inverse
            location = root_delta.to_translation()
            rotation = root_delta.to_quaternion().normalized()
            writer.writerow([
                frame,
                f"{(frame - frame_start) / fps:.9f}",
                f"{location.x:.9f}", f"{location.y:.9f}", f"{location.z:.9f}",
                f"{rotation.w:.9f}", f"{rotation.x:.9f}",
                f"{rotation.y:.9f}", f"{rotation.z:.9f}",
            ])


def save_clip_metadata(path: Path, source_path: Path, output_name: str,
                       frame_start: int, frame_end: int, fps: int,
                       mapping_count: int) -> None:
    data = {
        "clip_id": output_name,
        "source_bvh": source_path.name,
        "target_skeleton": "Mixamo Y Bot",
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frame_count": frame_end - frame_start + 1,
        "fps": fps,
        "duration_seconds": (frame_end - frame_start) / fps,
        "mapped_bone_count": mapping_count,
        "root_motion_source": "Y Bot armature object transform",
        "root_motion_csv": f"../RootMotion/{output_name}.csv",
        "animation_fbx": f"../Animations/{output_name}.fbx",
        "export_settings": {
            "one_animation_per_fbx": True,
            "sampling_step_frames": 1.0,
            "simplify_factor": 0.0,
            "add_leaf_bones": False,
            "mesh_in_animation_fbx": False,
        },
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ===========================================================================
# MAIN
# ===========================================================================


def main() -> None:
    # Validate path configuration and keep all project data under one root.
    if not PROJECT_ROOT.is_dir():
        raise FileNotFoundError(f"HumanMotionFoundry project root not found: {PROJECT_ROOT}")
    if RETARGETER_DIR.parent.resolve() != PROJECT_ROOT.resolve():
        raise RuntimeError("Retargeter must be a direct subfolder of PROJECT_ROOT.")
    for required in (TARGET_FBX, RETARGET_CORE):
        if not required.is_file():
            raise FileNotFoundError(f"Required file missing: {required}")
    if not CORRECTED_BVH_DIR.is_dir():
        raise FileNotFoundError(f"Corrected BVH directory not found: {CORRECTED_BVH_DIR}")

    # Blender CLI normally starts with the default Cube, Camera and Light.
    # Remove only those known startup objects. Refuse to clear any other scene
    # contents so an existing character or user scene is never silently lost.
    startup_objects = {
        "Cube": "MESH",
        "Camera": "CAMERA",
        "Light": "LIGHT",
    }
    scene_objects = list(bpy.context.scene.objects)
    unexpected_objects = [
        obj for obj in scene_objects
        if startup_objects.get(obj.name) != obj.type
    ]

    if unexpected_objects:
        names = ", ".join(
            f"{obj.name} ({obj.type})" for obj in unexpected_objects
        )
        raise RuntimeError(
            "Existing scene assets detected. Run Blender with a clean startup "
            "scene (for example, blender --background --factory-startup). "
            "Refusing to remove: " + names
        )

    for obj in scene_objects:
        bpy.data.objects.remove(obj, do_unlink=True)

    log("Clean startup scene confirmed; default Cube, Camera and Light removed.")

    core = import_retarget_core(RETARGET_CORE)

    # Find all root-corrected BVHs, excluding the manually rejected clip(s).
    candidates = sorted(CORRECTED_BVH_DIR.glob("*_rootfixed.bvh"))
    if not candidates:
        raise RuntimeError(f"No *_rootfixed.bvh files found in {CORRECTED_BVH_DIR}")

    clips = []
    excluded = []
    for source_path in candidates:
        source_stem = source_path.name[:-len("_rootfixed.bvh")]
        if source_stem in EXCLUDED_SOURCE_STEMS:
            excluded.append(source_stem)
            continue
        output_name = OUTPUT_NAME_OVERRIDES.get(source_stem, source_stem)
        clips.append((source_stem, output_name, source_path))

    if ONLY_SOURCE_STEMS is not None:
        requested = set(ONLY_SOURCE_STEMS)
        clips = [item for item in clips if item[0] in requested]
        found = {item[0] for item in clips}
        missing_requested = requested - found
        if missing_requested:
            raise FileNotFoundError(
                "Requested clip(s) not found or excluded: " + ", ".join(sorted(missing_requested))
            )

    if not clips:
        raise RuntimeError("No clips remain after applying exclusions.")

    # Verify sequence 34 really is the mirrored version of successful sequence 35.
    # This catches an unmerged old 34 file before any retargeting/export begins.
    verify_mirrored_34(CORRECTED_BVH_DIR)

    output_dirs = {
        "character": OUTPUT_ROOT / "Character",
        "animations": OUTPUT_ROOT / "Animations",
        "root_motion": OUTPUT_ROOT / "RootMotion",
        "metadata": OUTPUT_ROOT / "Metadata",
        "blender": OUTPUT_ROOT / "Blender",
        "reports": OUTPUT_ROOT / "Reports",
    }
    for directory in output_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    existing_outputs = list(OUTPUT_ROOT.rglob("*.fbx"))
    if existing_outputs and not OVERWRITE_OUTPUTS:
        raise FileExistsError(
            f"Output FBXs already exist under {OUTPUT_ROOT}. Set OVERWRITE_OUTPUTS=True "
            "after backing up, or choose a new OUTPUT_ROOT."
        )

    log(f"Project root: {PROJECT_ROOT}")
    log(f"Run mode: {RUN_MODE}")
    log(f"Blender version: {bpy.app.version_string}")
    log(f"Y Bot FBX: {TARGET_FBX}")
    log(f"Corrected BVHs: {CORRECTED_BVH_DIR}")
    log(f"Clips selected: {len(clips)}; excluded: {excluded}")
    for _, name, path in clips:
        log(f"  {name} <- {path.name}")

    # Import Y Bot exactly once.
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
    target_arm = core.find_armature(target_objects, ["mixamorig:Hips", "mixamorig:Head"])
    if target_arm is None:
        raise RuntimeError(
            "Could not identify Y Bot armature. Imported armatures: "
            + ", ".join(obj.name for obj in target_objects if obj.type == "ARMATURE")
        )
    mesh_objects = [obj for obj in target_objects if obj.type == "MESH"]
    if not mesh_objects:
        raise RuntimeError("Y Bot FBX imported without any mesh objects.")
    target_arm.name = "HMF_YBot_Armature"
    target_base_world = target_arm.matrix_world.copy()
    target_height = core.world_height(target_arm)
    if target_height <= 1e-6:
        raise RuntimeError("Invalid Y Bot height.")

    log(f"Y Bot target height: {target_height:.4f} Blender units")
    log(f"Y Bot bones: {len(target_arm.data.bones)}")

    # Prepare a clean, named target action container and export reference rig.
    target_arm.animation_data_clear()
    target_arm.animation_data_create()
    if EXPORT_CHARACTER_FBX:
        export_character(target_arm, target_objects, output_dirs["character"] / "YBot_Skeleton.fbx")

    manifest = {
        "created_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "blender_version": bpy.app.version_string,
        "target_character": "Mixamo Y Bot",
        "source_skeleton": "Kimodo SOMA 77",
        "retarget_core": RETARGET_CORE.name,
        "root_motion": "Armature object transform; additionally exported per frame to CSV",
        "excluded_source_stems": excluded,
        "clip_count": len(clips),
        "clips": [],
        "warnings": [
            "The FBX animation file carries root motion on the armature object transform, not a dedicated root bone.",
            "Validate one exported animation in the target engine before treating root-motion FBX import as final.",
        ],
    }

    failures = []

    # Batch each corrected BVH independently. The Y Bot armature is reused.
    for index, (source_stem, output_name, source_path) in enumerate(clips, start=1):
        clip_tag = safe_name(output_name)
        log("=" * 72)
        log(f"[{index}/{len(clips)}] Retargeting {source_path.name}")

        source_objects = []
        try:
            source_arm, source_objects = import_source_bvh(core, source_path, clip_tag)
            source_action = source_arm.animation_data.action if source_arm.animation_data else None
            if source_action is None:
                raise RuntimeError(f"No animation action imported from {source_path.name}")

            source_root_data = source_arm.data.bones.get("Root")
            if source_root_data is None:
                raise RuntimeError(f"No outer Root bone in {source_path.name}")
            source_root_rest = source_root_data.matrix_local.copy()

            source_height = core.world_height(source_arm)
            if source_height <= 1e-6:
                raise RuntimeError(f"Invalid source rig height in {source_path.name}")

            mapping, optional_missing = build_mapping(core, source_arm, target_arm)
            fps = core.parse_bvh_fps(source_path)
            frame_start = int(round(source_action.frame_range[0]))
            frame_end = int(round(source_action.frame_range[1]))
            if frame_end <= frame_start:
                raise RuntimeError(f"Invalid source action range: {source_action.frame_range}")

            action = bpy.data.actions.new(f"HMF_{clip_tag}")
            action.use_fake_user = True
            action["hmf_source_bvh"] = source_path.name
            action["hmf_fps"] = fps
            action["hmf_frame_start"] = frame_start
            action["hmf_frame_end"] = frame_end
            action["hmf_mapped_bones"] = len(mapping)

            reset_target_for_action(target_arm, target_base_world, action)

            scene = bpy.context.scene
            scene.render.fps = fps
            scene.render.fps_base = 1.0
            scene.frame_start = frame_start
            scene.frame_end = frame_end

            log(
                f"Frames {frame_start}-{frame_end} | {fps} FPS | "
                f"{frame_end - frame_start + 1} samples | mapped bones {len(mapping)}"
            )
            if optional_missing:
                log(f"Optional source finger mappings unavailable: {len(optional_missing)}")

            for frame in range(frame_start, frame_end + 1):
                core.retarget_frame(
                    source_arm,
                    target_arm,
                    mapping,
                    frame,
                    source_root_rest,
                    target_base_world,
                    source_height,
                    target_height,
                )
                if (frame - frame_start) % 30 == 0:
                    log(f"  Baked frame {frame}/{frame_end}")

            # Preserve the successfully validated v2 interpolation behaviour.
            # Mark this Action as persistent so it remains in the master .blend.
            action.use_fake_user = True

            if EXPORT_ROOT_MOTION_CSV:
                csv_path = output_dirs["root_motion"] / f"{clip_tag}.csv"
                export_root_motion_csv(
                    target_arm, target_base_world, action,
                    frame_start, frame_end, fps, csv_path
                )

            if EXPORT_ANIMATION_FBXS:
                fbx_path = output_dirs["animations"] / f"{clip_tag}.fbx"
                export_animation(
                    target_arm, action, frame_start, frame_end, fps, fbx_path
                )

            metadata_path = output_dirs["metadata"] / f"{clip_tag}.json"
            save_clip_metadata(
                metadata_path, source_path, clip_tag,
                frame_start, frame_end, fps, len(mapping)
            )

            manifest["clips"].append({
                "source_stem": source_stem,
                "clip_id": clip_tag,
                "status": "success",
                "frames": frame_end - frame_start + 1,
                "fps": fps,
                "mapped_bones": len(mapping),
                "optional_missing_finger_mappings": len(optional_missing),
                "fbx": f"Animations/{clip_tag}.fbx" if EXPORT_ANIMATION_FBXS else None,
                "root_motion_csv": f"RootMotion/{clip_tag}.csv" if EXPORT_ROOT_MOTION_CSV else None,
                "metadata": f"Metadata/{clip_tag}.json",
            })
            log(f"Completed {clip_tag}")

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            failures.append({"source": source_path.name, "error": error, "traceback": traceback.format_exc()})
            log(f"[FAILED] {source_path.name}: {error}")
            log(traceback.format_exc())

        finally:
            if source_objects:
                remove_source_objects(source_objects)
            bpy.context.view_layer.update()

    # Keep every generated action in the master .blend, with Y Bot visible.
    target_arm.animation_data.action = None
    target_arm.matrix_world = target_base_world
    for pose_bone in target_arm.pose.bones:
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)

    set_selection(target_objects, target_arm)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 150
    scene.frame_set(1)
    bpy.context.view_layer.update()

    manifest["success_count"] = sum(1 for item in manifest["clips"] if item["status"] == "success")
    manifest["failure_count"] = len(failures)
    manifest["failures"] = failures

    report_path = output_dirs["reports"] / "retarget_report.json"
    report_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if SAVE_MASTER_BLEND:
        blend_path = output_dirs["blender"] / "HMF_YBot_Batch_Retargeted.blend"
        log(f"Saving master Blender project: {blend_path}")
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    log("=" * 72)
    log(f"BATCH FINISHED: {manifest['success_count']}/{len(clips)} successful")
    log(f"Failed clips: {len(failures)}")
    log(f"Output root: {OUTPUT_ROOT}")
    log(f"Report: {report_path}")

    if failures:
        raise RuntimeError(
            f"Batch completed with {len(failures)} failed clip(s). "
            f"See {report_path} for the per-clip traceback. Successful outputs were retained."
        )


if __name__ == "__main__":
    main()
