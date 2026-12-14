"""Regression tests for HMF v5.2.1 marker-touch / footfall separation.

Run with system Python and NumPy; Blender is not required:
    python test_v5_2_1_contacts.py
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "hmf_feature_extractor.py"
if not SOURCE.is_file():
    raise FileNotFoundError(f"Extractor must be beside this test: {SOURCE}")

TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))
NEEDED = {
    "finite_difference",
    "smooth_1d",
    "_boolean_runs",
    "_bridge_short_contact_gaps",
    "_touch_contact_mask",
    "_marker_touch_events",
    "_contact_transition_events",
    "_footfall_events_from_marker_touches",
    "_gait_phase_from_footfall_events",
    "compute_contacts",
}

namespace = {
    "np": np,
    "math": __import__("math"),
    "CONTACT_TOUCH_ENTER_HEIGHT_M": 0.040,
    "CONTACT_TOUCH_EXIT_HEIGHT_M": 0.060,
    "CONTACT_SMOOTHING_RADIUS_FRAMES": 1,
    "CONTACT_GAP_BRIDGE_FRAMES": 1,
    "FOOT_TOUCH_GAP_BRIDGE_FRAMES": 2,
    "FOOTFALL_CLUSTER_GAP_FRAMES": 2,
    "FOOTFALL_GRAZE_SUPPRESS_GAP_FRAMES": 5,
    "resolve_foot_indices": lambda bones: {
        "left": {"foot": 0, "toe": 1},
        "right": {"foot": 2, "toe": 3},
    },
}
for node in TREE.body:
    if isinstance(node, ast.FunctionDef) and node.name in NEEDED:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)


def _event(side, marker, start, end, clearance=0.005, speed=0.25):
    return {
        "side": side,
        "marker": marker,
        "start_frame_index": start,
        "end_frame_index": end,
        "duration_frames": end - start + 1,
        "p95_clearance_m": clearance,
        "mean_horizontal_speed_mps": speed,
    }


def test_single_frame_touch_is_preserved():
    heights = np.full(20, 0.12, np.float32)
    heights[9] = 0.005
    mask, confidence = namespace["_touch_contact_mask"](heights)
    assert mask.sum() == 1, mask
    assert mask[9] == 1
    assert confidence[9] > 0.99


def test_hysteresis_stays_active_until_exit_threshold():
    heights = np.asarray([0.09, 0.039, 0.045, 0.058, 0.060, 0.061, 0.09], np.float32)
    mask, _ = namespace["_touch_contact_mask"](heights)
    assert mask.tolist() == [0, 1, 1, 1, 1, 0, 0], mask.tolist()


def test_short_touch_is_not_rejected_by_duration_or_anchor_checks():
    heights = np.full(18, 0.12, np.float32)
    heights[7:9] = 0.005
    positions = np.zeros((18, 3), np.float32)
    positions[:, 2] = heights
    speeds = np.zeros(18, np.float32)
    mask, confidence = namespace["_touch_contact_mask"](heights)
    events = namespace["_marker_touch_events"](
        positions, heights, speeds, mask, 30, "left", "heel"
    )
    assert mask.sum() == 2
    assert len(events) == 1
    assert events[0]["classification"] == "ground_touch"
    assert events[0]["duration_frames"] == 2
    assert "anchor_world_m" not in events[0]
    assert confidence[7:9].min() > 0.99


def test_sliding_touch_is_retained_as_touch():
    n = 24
    heights = np.full(n, 0.12, np.float32)
    heights[5:19] = 0.01
    positions = np.zeros((n, 3), np.float32)
    positions[:, 2] = heights
    positions[5:19, 0] = np.linspace(0.0, 0.35, 14, dtype=np.float32)
    speeds = np.full(n, 1.0, np.float32)
    mask, _ = namespace["_touch_contact_mask"](heights)
    events = namespace["_marker_touch_events"](
        positions, heights, speeds, mask, 30, "right", "ball"
    )
    assert mask.sum() >= 14
    assert len(events) == 1
    assert events[0]["classification"] == "ground_touch"
    assert events[0]["net_horizontal_displacement_m"] > 0.30


def test_marker_gap_bridge_merges_single_frame_dropout():
    heights = np.full(20, 0.12, np.float32)
    heights[5:13] = 0.01
    heights[9] = 0.09
    mask, _ = namespace["_touch_contact_mask"](heights)
    assert mask[5:13].all(), mask.tolist()
    assert len(namespace["_boolean_runs"](mask)) == 1


def test_leading_one_frame_graze_does_not_create_second_footfall():
    marker_events = {
        "left_heel": [],
        "left_ball": [
            _event("left", "ball", 110, 110, clearance=0.038, speed=10.65),
            _event("left", "ball", 114, 124, clearance=0.004, speed=0.55),
        ],
        "right_heel": [],
        "right_ball": [],
    }
    original = [dict(e) for e in marker_events["left_ball"]]
    footfalls, boundaries = namespace["_footfall_events_from_marker_touches"](
        marker_events, 30, 150
    )
    assert len(footfalls) == 1, footfalls
    assert footfalls[0]["side"] == "left"
    assert footfalls[0]["frame_index"] == 114
    assert footfalls[0]["merged_grazing_touches"] == [
        {
            "side": "left",
            "start_frame_index": 110,
            "end_frame_index": 110,
            "markers": ["ball"],
            "reason": "single_frame_touch_near_multi_frame_same_foot_episode",
        }
    ]
    assert marker_events["left_ball"] == original  # raw touch data is unchanged
    assert boundaries == []


def test_overlapping_heel_ball_touches_form_one_footfall():
    marker_events = {
        "left_heel": [_event("left", "heel", 20, 23)],
        "left_ball": [_event("left", "ball", 22, 29)],
        "right_heel": [],
        "right_ball": [],
    }
    footfalls, _ = namespace["_footfall_events_from_marker_touches"](marker_events, 30, 60)
    assert len(footfalls) == 1
    assert footfalls[0]["frame_index"] == 20
    assert footfalls[0]["markers"] == ["ball", "heel"]
    assert footfalls[0]["marker_interval_count"] == 2


def test_single_frame_touch_without_following_same_foot_contact_remains_candidate():
    marker_events = {
        "left_heel": [],
        "left_ball": [_event("left", "ball", 31, 31, clearance=0.006)],
        "right_heel": [],
        "right_ball": [],
    }
    footfalls, _ = namespace["_footfall_events_from_marker_touches"](marker_events, 30, 60)
    assert len(footfalls) == 1
    assert footfalls[0]["frame_index"] == 31
    assert footfalls[0]["duration_frames"] == 1


def test_clip_start_contact_is_reported_as_boundary_not_invented_footfall():
    marker_events = {
        "left_heel": [_event("left", "heel", 0, 12)],
        "left_ball": [_event("left", "ball", 2, 15)],
        "right_heel": [],
        "right_ball": [],
    }
    footfalls, boundaries = namespace["_footfall_events_from_marker_touches"](marker_events, 30, 60)
    assert footfalls == []
    assert len(boundaries) == 1
    assert boundaries[0]["start_frame_index"] == 0
    assert boundaries[0]["end_frame_index"] == 15


def test_nearby_multi_frame_same_foot_episodes_remain_separate():
    marker_events = {
        "left_heel": [_event("left", "heel", 40, 43), _event("left", "heel", 47, 51)],
        "left_ball": [],
        "right_heel": [],
        "right_ball": [],
    }
    footfalls, _ = namespace["_footfall_events_from_marker_touches"](marker_events, 30, 80)
    assert [e["frame_index"] for e in footfalls] == [40, 47]


def test_same_foot_intervals_outside_merge_window_remain_separate():
    marker_events = {
        "left_heel": [_event("left", "heel", 10, 12), _event("left", "heel", 25, 28)],
        "left_ball": [],
        "right_heel": [],
        "right_ball": [],
    }
    footfalls, _ = namespace["_footfall_events_from_marker_touches"](marker_events, 30, 60)
    assert [e["frame_index"] for e in footfalls] == [10, 25]


def test_gait_phase_uses_aggregated_footfall_events():
    footfalls = [
        {"frame_index": 5, "time_seconds": 5 / 30, "side": "right"},
        {"frame_index": 12, "time_seconds": 12 / 30, "side": "left"},
        {"frame_index": 19, "time_seconds": 19 / 30, "side": "right"},
    ]
    phase, strikes, non_alternating = namespace["_gait_phase_from_footfall_events"](footfalls, 40)
    assert len(strikes) == 3
    assert non_alternating == []
    assert np.count_nonzero(phase >= 0.0) > 0
    assert phase[5] == 0.0


def test_full_pipeline_preserves_touch_channels_and_derives_footfalls_separately():
    n = 80
    marker_positions = np.zeros((n, 2, 2, 3), np.float32)
    marker_positions[..., 2] = 0.12
    starts = [5, 12, 19, 26, 33, 40, 47, 54, 61]
    for i, start in enumerate(starts):
        side = i % 2
        marker = (i // 2) % 2
        marker_positions[start:start + 3, side, marker, 2] = 0.005
    # An isolated one-frame touch is kept in marker data and footfall candidates.
    marker_positions[74, 0, 0, 2] = 0.005

    heads = np.zeros((n, 4, 3), np.float32)
    tails = np.zeros((n, 4, 3), np.float32)
    sampled = {
        "root_positions_world": np.zeros((n, 3), np.float32),
        "joint_positions_world": heads,
        "joint_tail_positions_world": tails,
        "foot_contact_marker_positions_world": marker_positions,
    }
    bones = [SimpleNamespace(name=name) for name in (
        "LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"
    )]
    result = namespace["compute_contacts"](sampled, bones, 30, 0.0)

    marker_contact = result["foot_contact_marker_contact"]
    assert marker_contact.shape == (n, 2, 2)
    assert marker_contact.sum() >= 28
    assert np.array_equal(result["foot_contact_marker_candidate"], marker_contact)
    assert len(result["foot_strike_events"]) == 10, result["foot_strike_events"]
    assert result["contact_summary"]["footfall_count_detected"] == 10
    assert result["footfall_onsets"].shape == (n, 2)
    assert int(result["footfall_onsets"].sum()) == 10
    assert result["contact_events_json"]["schema_version"] == "5.2.1"
    assert result["contact_events_json"]["footfall_events"] == result["foot_strike_events"]
    assert "foot plant" in result["contact_events_json"]["contact_semantics"].lower()
    assert np.isnan(result["foot_contact_marker_anchor_world"]).all()
    assert np.isnan(result["foot_contact_anchor_world"]).all()
    assert any(
        e["start_frame_index"] <= 74 <= e["end_frame_index"]
        for e in result["contact_events_json"]["markers"]["left_heel"]
    )


def main():
    tests = [
        test_single_frame_touch_is_preserved,
        test_hysteresis_stays_active_until_exit_threshold,
        test_short_touch_is_not_rejected_by_duration_or_anchor_checks,
        test_sliding_touch_is_retained_as_touch,
        test_marker_gap_bridge_merges_single_frame_dropout,
        test_leading_one_frame_graze_does_not_create_second_footfall,
        test_overlapping_heel_ball_touches_form_one_footfall,
        test_single_frame_touch_without_following_same_foot_contact_remains_candidate,
        test_clip_start_contact_is_reported_as_boundary_not_invented_footfall,
        test_nearby_multi_frame_same_foot_episodes_remain_separate,
        test_same_foot_intervals_outside_merge_window_remain_separate,
        test_gait_phase_uses_aggregated_footfall_events,
        test_full_pipeline_preserves_touch_channels_and_derives_footfalls_separately,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\nAll {len(tests)} HMF v5.2.1 contact/footfall tests passed.")


if __name__ == "__main__":
    main()
