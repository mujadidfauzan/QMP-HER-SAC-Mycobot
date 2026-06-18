from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QMP_HER_DIR = PROJECT_ROOT / "qmp-her"
for path in (PROJECT_ROOT, QMP_HER_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_qswitch as qswitch_eval  # noqa: E402
from qmpher.utils import unwrap_env  # noqa: E402

DEFAULT_MODEL = QMP_HER_DIR / "runs" / "bismillah" / "models" / "target-policy.zip"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "logs" / "sim2real_qmpher"
DEFAULT_OBJECT_NAME = "box"
DEFAULT_BASE_TAG_ID = 10
DEFAULT_OBJECT_TAG_ID = 4
DEFAULT_PLACE_TAG_ID = 3
DEFAULT_CAM_INDEX = 2
DEFAULT_PLACE_SITE_X_OFFSET = 0.015

ARM_JOINT_COLUMNS = [
    "robot_joint_pos_link2_to_link1",
    "robot_joint_pos_link3_to_link2",
    "robot_joint_pos_link4_to_link3",
    "robot_joint_pos_link5_to_link4",
    "robot_joint_pos_link6_to_link5",
    "robot_joint_pos_link6output_to_link6",
]

REPLAY_FIELDS = [
    "episode",
    "step",
    "phase",
    *ARM_JOINT_COLUMNS,
    "gripper_state",
    "policy_phase",
    "selected_label",
    "ee_x",
    "ee_y",
    "ee_z",
    "obj_x",
    "obj_y",
    "obj_z",
    "place_x",
    "place_y",
    "place_z",
    "obj_yaw",
    "place_yaw",
    "reward",
    "done",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Capture object/place poses from AprilTags, run QMP-HER target policy "
            "in simulation, then save an open-loop joint trajectory for MyCobot."
        )
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument(
        "--object-name",
        choices=sorted(qswitch_eval.TASK_CONFIGS),
        default=DEFAULT_OBJECT_NAME,
    )
    parser.add_argument("--mode", choices=["target", "qswitch"], default="target")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument(
        "--post-release-wait-steps",
        type=int,
        default=30,
        help=(
            "After the policy reaches the release phase, hold the arm, open the "
            "gripper, and keep simulating for up to this many env-step-sized waits."
        ),
    )
    parser.add_argument(
        "--post-release-success-steps",
        type=int,
        default=5,
        help="Stop post-release waiting after this many consecutive aligned target steps.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--render", choices=["none", "human", "rgb_array"], default="none"
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))

    parser.add_argument("--cam-index", type=int, default=DEFAULT_CAM_INDEX)
    parser.add_argument("--base-tag-id", type=int, default=DEFAULT_BASE_TAG_ID)
    parser.add_argument("--object-tag-id", type=int, default=DEFAULT_OBJECT_TAG_ID)
    parser.add_argument("--place-tag-id", type=int, default=DEFAULT_PLACE_TAG_ID)
    parser.add_argument("--tag-size", type=float, default=0.022)
    parser.add_argument("--capture-frames", type=int, default=30)
    parser.add_argument("--capture-timeout", type=float, default=15.0)
    parser.add_argument("--hide-window", action="store_true")

    parser.add_argument("--object-z", type=float, default=0.025)
    parser.add_argument("--place-z", type=float, default=0.0)
    parser.add_argument("--use-detected-object-z", action="store_true")
    parser.add_argument("--use-detected-place-z", action="store_true")
    parser.add_argument("--object-z-offset", type=float, default=0.0)
    parser.add_argument("--place-z-offset", type=float, default=0.0)
    parser.add_argument(
        "--place-tag-x-offset",
        type=float,
        default=-0.03,
        help="Offset in meters from detected place AprilTag center to desired place body x.",
    )
    parser.add_argument(
        "--place-tag-y-offset",
        type=float,
        default=0.015,
        help="Offset in meters from detected place AprilTag center to desired place body y.",
    )
    parser.add_argument("--object-yaw-offset-deg", type=float, default=0.0)
    parser.add_argument("--place-yaw-offset-deg", type=float, default=0.0)
    parser.add_argument(
        "--no-invert-vision-yaw",
        action="store_true",
        help="Do not flip AprilTag yaw sign before sending it to the simulation.",
    )
    parser.add_argument(
        "--manual-pose",
        action="store_true",
        help="Use --obj-* and --place-* values instead of AprilTag capture.",
    )
    parser.add_argument("--obj-x", type=float, default=None)
    parser.add_argument("--obj-y", type=float, default=None)
    parser.add_argument("--obj-z", type=float, default=None)
    parser.add_argument(
        "--obj-yaw-deg",
        type=float,
        default=0.0,
        help="Manual object yaw in degrees.",
    )
    parser.add_argument("--place-x", type=float, default=None)
    parser.add_argument("--place-y", type=float, default=None)
    parser.add_argument("--place-z-manual", type=float, default=None)
    parser.add_argument(
        "--place-yaw-deg",
        type=float,
        default=0.0,
        help="Manual place yaw in degrees.",
    )

    parser.add_argument("--robot-ip", default="10.204.6.108")
    parser.add_argument("--robot-port", type=int, default=5005)
    parser.add_argument("--robot-speed", type=int, default=20)
    parser.add_argument("--robot-timeout", type=float, default=10.0)
    parser.add_argument(
        "--joint-offset-deg",
        nargs=6,
        type=float,
        default=[-0.61, 1.66, 1.49, 56.95, -1.93, -0.35],
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help=(
            "Real robot joint angles that correspond to simulation zero pose. "
            "Replay command is sim_deg + offset."
        ),
    )
    parser.add_argument(
        "--home-angles-deg",
        nargs=6,
        type=float,
        default=None,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help=(
            "Home target before replay. Defaults to --joint-offset-deg, so the "
            "robot homes to the physical pose matching simulation zero."
        ),
    )
    parser.add_argument("--ack-timeout", type=float, default=5.0)
    parser.add_argument("--settle-timeout", type=float, default=20.0)
    parser.add_argument("--tolerance-deg", type=float, default=3.0)
    parser.add_argument(
        "--state-poll-interval",
        type=float,
        default=0.5,
        help="Polling interval for wait/reach checks during real replay.",
    )
    parser.add_argument(
        "--real-replay-render",
        choices=["none", "human"],
        default="human",
        help="Render the selected replay rows while sending them to the real robot.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.05)
    parser.add_argument("--max-jump-deg", type=float, default=25.0)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument(
        "--replay-stride",
        type=int,
        default=1,
        help="Send every Nth trajectory row to the real robot.",
    )
    parser.add_argument(
        "--replay-max-points",
        type=int,
        default=None,
        help="Uniformly downsample real replay to at most this many rows.",
    )
    parser.add_argument(
        "--min-replay-delta-deg",
        type=float,
        default=0.0,
        help="Skip rows whose max joint change from the last sent row is smaller than this.",
    )
    parser.add_argument(
        "--phase-guard-window",
        type=int,
        default=1,
        help="Always keep N rows before/after gripper or policy phase transitions.",
    )
    parser.add_argument(
        "--no-home-before-replay",
        action="store_true",
        help="Skip sending all-zero joint angles before real replay.",
    )
    parser.add_argument(
        "--no-home-after-replay",
        action="store_true",
        help="Skip homing after real replay completes.",
    )
    parser.add_argument("--home-settle-seconds", type=float, default=5.0)
    parser.add_argument("--execute-real", action="store_true")
    parser.add_argument("--skip-capture", action="store_true")
    parser.add_argument(
        "--pose-json",
        default=None,
        help="Reuse a captured pose JSON instead of reading AprilTags.",
    )
    return parser.parse_args()


def make_run_dir(output_root: str | Path, object_name: str) -> Path:
    root = Path(output_root).expanduser()
    if not root.is_absolute():
        root = (PROJECT_ROOT / root).resolve()
    root = root / str(object_name)
    root.mkdir(parents=True, exist_ok=True)
    for episode_index in range(1, 10000):
        run_dir = root / f"episode_{episode_index:03d}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
    raise RuntimeError(f"Tidak bisa membuat folder episode baru di {root}.")


def circular_mean_rad(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.arctan2(np.mean(np.sin(arr)), np.mean(np.cos(arr))))


def wrap_angle_rad(value: float) -> float:
    return float((float(value) + np.pi) % (2.0 * np.pi) - np.pi)


def mean_pose(samples: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, float]:
    positions = np.asarray([sample["pos"] for sample in samples], dtype=np.float64)
    yaws = [float(np.deg2rad(sample["rpy"][2])) for sample in samples]
    return np.mean(positions, axis=0), circular_mean_rad(yaws)


def capture_apriltag_pose(args: argparse.Namespace) -> dict[str, Any]:
    from sim2real.vision import AprilTagPose

    vision = AprilTagPose(
        base_id=args.base_tag_id,
        tag_size=args.tag_size,
        cam_index=args.cam_index,
    )
    object_samples: list[dict[str, np.ndarray]] = []
    place_samples: list[dict[str, np.ndarray]] = []
    deadline = time.monotonic() + float(args.capture_timeout)

    try:
        while time.monotonic() < deadline and (
            len(object_samples) < args.capture_frames
            or len(place_samples) < args.capture_frames
        ):
            tags, _frame = vision.get_tag_poses(show_window=not args.hide_window)
            if args.object_tag_id in tags and len(object_samples) < args.capture_frames:
                object_samples.append(tags[args.object_tag_id])
            if args.place_tag_id in tags and len(place_samples) < args.capture_frames:
                place_samples.append(tags[args.place_tag_id])
            time.sleep(0.02)
    finally:
        vision.release()

    if not object_samples:
        raise RuntimeError(f"Object tag id {args.object_tag_id} tidak terdeteksi.")
    if not place_samples:
        raise RuntimeError(f"Place tag id {args.place_tag_id} tidak terdeteksi.")

    obj_pos_raw, obj_yaw = mean_pose(object_samples)
    place_pos_raw, place_yaw = mean_pose(place_samples)
    place_pos = place_pos_raw.copy()
    place_pos[0] += float(args.place_tag_x_offset)
    place_pos[1] += float(args.place_tag_y_offset)
    raw_obj_yaw = float(obj_yaw)
    raw_place_yaw = float(place_yaw)
    if not args.no_invert_vision_yaw:
        obj_yaw = -obj_yaw
        place_yaw = -place_yaw
    obj_yaw = wrap_angle_rad(obj_yaw + np.deg2rad(float(args.object_yaw_offset_deg)))
    place_yaw = wrap_angle_rad(place_yaw + np.deg2rad(float(args.place_yaw_offset_deg)))

    pose = {
        "pose_id": "apriltag",
        "obj_x": float(obj_pos_raw[0]),
        "obj_y": float(obj_pos_raw[1]),
        "obj_z": (
            float(obj_pos_raw[2] + args.object_z_offset)
            if args.use_detected_object_z
            else float(args.object_z)
        ),
        "place_x": float(place_pos[0]),
        "place_y": float(place_pos[1]),
        "place_z": (
            float(place_pos[2] + args.place_z_offset)
            if args.use_detected_place_z
            else float(args.place_z)
        ),
        "obj_yaw": float(obj_yaw),
        "place_yaw": float(place_yaw),
        "raw": {
            "object_pos": obj_pos_raw.tolist(),
            "place_pos": place_pos_raw.tolist(),
            "place_pos_with_tag_offset": place_pos.tolist(),
            "place_tag_x_offset": float(args.place_tag_x_offset),
            "place_tag_y_offset": float(args.place_tag_y_offset),
            "object_yaw_raw_deg": float(np.rad2deg(raw_obj_yaw)),
            "place_yaw_raw_deg": float(np.rad2deg(raw_place_yaw)),
            "object_yaw_sim_deg": float(np.rad2deg(obj_yaw)),
            "place_yaw_sim_deg": float(np.rad2deg(place_yaw)),
            "vision_yaw_inverted": not bool(args.no_invert_vision_yaw),
            "object_samples": len(object_samples),
            "place_samples": len(place_samples),
            "object_tag_id": int(args.object_tag_id),
            "place_tag_id": int(args.place_tag_id),
            "base_tag_id": int(args.base_tag_id),
        },
    }
    return pose


def load_pose_json(path_arg: str | Path) -> dict[str, Any]:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    with path.open("r", encoding="utf-8") as file:
        pose = json.load(file)
    for key in (
        "obj_x",
        "obj_y",
        "obj_z",
        "place_x",
        "place_y",
        "place_z",
        "obj_yaw",
        "place_yaw",
    ):
        if key not in pose:
            raise ValueError(f"Pose JSON missing key: {key}")
    return pose


def manual_pose_from_args(args: argparse.Namespace) -> dict[str, Any]:
    required = {
        "obj_x": args.obj_x,
        "obj_y": args.obj_y,
        "place_x": args.place_x,
        "place_y": args.place_y,
    }
    missing = [
        key.replace("_", "-") for key, value in required.items() if value is None
    ]
    if missing:
        raise ValueError(
            "--manual-pose membutuhkan argumen: "
            + ", ".join(f"--{key}" for key in missing)
        )

    obj_z = args.object_z if args.obj_z is None else args.obj_z
    place_z = args.place_z if args.place_z_manual is None else args.place_z_manual
    place_x_body = float(args.place_x) - DEFAULT_PLACE_SITE_X_OFFSET
    return {
        "pose_id": "manual",
        "obj_x": float(args.obj_x),
        "obj_y": float(args.obj_y),
        "obj_z": float(obj_z),
        "place_x": place_x_body,
        "place_y": float(args.place_y),
        "place_z": float(place_z),
        "obj_yaw": float(np.deg2rad(args.obj_yaw_deg)),
        "place_yaw": float(np.deg2rad(args.place_yaw_deg)),
        "raw": {
            "source": "manual",
            "place_x_arg": float(args.place_x),
            "place_x_body_offset": DEFAULT_PLACE_SITE_X_OFFSET,
            "obj_yaw_deg": float(args.obj_yaw_deg),
            "place_yaw_deg": float(args.place_yaw_deg),
        },
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=str)


def print_pose_summary(pose: dict[str, Any]) -> None:
    print("[POSE] Initial pose untuk simulasi:")
    print(
        "  Object: "
        f"x={float(pose['obj_x']):.4f} m, "
        f"y={float(pose['obj_y']):.4f} m, "
        f"z={float(pose['obj_z']):.4f} m, "
        f"yaw={np.rad2deg(float(pose['obj_yaw'])):.2f} deg"
    )
    print(
        "  Place : "
        f"x={float(pose['place_x']):.4f} m, "
        f"y={float(pose['place_y']):.4f} m, "
        f"z={float(pose['place_z']):.4f} m, "
        f"yaw={np.rad2deg(float(pose['place_yaw'])):.2f} deg"
    )
    raw = pose.get("raw")
    if isinstance(raw, dict) and "object_yaw_raw_deg" in raw:
        print(
            "  Vision yaw raw->sim: "
            f"object={float(raw['object_yaw_raw_deg']):.2f}->"
            f"{float(raw['object_yaw_sim_deg']):.2f} deg, "
            f"place={float(raw['place_yaw_raw_deg']):.2f}->"
            f"{float(raw['place_yaw_sim_deg']):.2f} deg, "
            f"inverted={raw.get('vision_yaw_inverted')}"
        )


def build_eval_args(args: argparse.Namespace) -> argparse.Namespace:
    task_config = qswitch_eval.TASK_CONFIGS[args.object_name]
    return argparse.Namespace(
        model=args.model,
        run_root=str(QMP_HER_DIR / "runs"),
        xml_file=str(task_config["xml_file"]),
        grasp_xml_file=str(qswitch_eval.DEFAULT_GRASP_XML),
        insert_xml_file=str(qswitch_eval.DEFAULT_INSERT_XML),
        grasp_model=str(qswitch_eval.DEFAULT_GRASP_MODEL),
        insert_model=str(qswitch_eval.DEFAULT_INSERT_MODEL),
        episodes=args.episodes,
        max_steps=args.max_steps,
        render=args.render,
        mode=args.mode,
        seed=args.seed,
        device=args.device,
        stochastic_target=False,
        stochastic_primitives=False,
        non_strict_primitives=False,
        print_every=0,
        sleep=0.0,
        show_env_prints=False,
        eval_suite=False,
        eval_pose_csv=str(qswitch_eval.DEFAULT_EVAL_POSE_CSV),
        pose_id=None,
        eval_log_root=str(DEFAULT_OUTPUT_ROOT),
        no_step_log=False,
        object_name=args.object_name,
        place_body_name=None,
        place_site_name=None,
        place_geom_name=None,
        place_success_distance=0.008,
        object_x_range=(0.20, 0.27),
        object_y_range=(-0.10, 0.10),
        object_z=float(args.object_z),
        object_yaw_range=(-np.pi / 4, np.pi / 4),
        min_initial_object_target_distance=0.0,
        target_resample_attempts=1,
        reset_settle_steps=20,
        manual_close_distance=0.01,
        manual_close_angle_deg=15.0,
        manual_release_distance=0.01,
        manual_release_angle_deg=10.0,
        pre_release_hold_steps=20,
        release_steps_required=15,
        success_distance=0.01,
        success_angle_deg=10.0,
        success_steps_required=5,
        target_min_lift_height=0.025,
        target_q_margin=1.0,
        selection_stickiness_steps=5,
        selection_switch_q_margin=0.25,
        disable_target_phase_gate=False,
        include_zero_action=False,
        q_aggregation="min",
        selection_critic="target",
        q_value_abs_limit=5000.0,
    )


def real_env_from_vec(env: Any) -> Any:
    return unwrap_env(env.envs[0])


def debug_state(env: Any) -> dict[str, Any]:
    return qswitch_eval.get_debug_state(env)


def gripper_state_from_env(real_env: Any) -> str:
    return (
        "closed"
        if str(getattr(real_env, "gripper_state", "open")) == "closed"
        else "open"
    )


def selected_label_from_debug(state: dict[str, Any]) -> str:
    qswitch = state.get("qswitch", {})
    if isinstance(qswitch, dict):
        return str(qswitch.get("selected_label", "target_policy"))
    return "target_policy"


def vec3_from_value(value: Any) -> tuple[float, float, float]:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except Exception:
        return (np.nan, np.nan, np.nan)
    if arr.size < 3:
        return (np.nan, np.nan, np.nan)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def vec3_from_debug(state: dict[str, Any], key: str) -> tuple[float, float, float]:
    return vec3_from_value(state.get(key))


def trajectory_row(
    *,
    real_env: Any,
    state: dict[str, Any],
    episode: int,
    step: int,
    reward: float,
    done: bool,
) -> dict[str, Any]:
    arm_qpos = np.asarray(
        real_env.data.qpos[real_env._arm_qpos_indices], dtype=np.float64
    )
    ee_x, ee_y, ee_z = vec3_from_debug(state, "ee_pos")
    obj_x, obj_y, obj_z = vec3_from_debug(state, "obj_pos")
    place_x, place_y, place_z = vec3_from_value(
        state.get("sampled_target_place_pos", state.get("place_pos"))
    )
    row = {
        "episode": int(episode),
        "step": int(step),
        "phase": "step",
        "gripper_state": gripper_state_from_env(real_env),
        "policy_phase": str(state.get("manual_gripper_phase", "n/a")),
        "selected_label": selected_label_from_debug(state),
        "ee_x": ee_x,
        "ee_y": ee_y,
        "ee_z": ee_z,
        "obj_x": obj_x,
        "obj_y": obj_y,
        "obj_z": obj_z,
        "place_x": place_x,
        "place_y": place_y,
        "place_z": place_z,
        "obj_yaw": float(state.get("applied_object_yaw", np.nan)),
        "place_yaw": float(state.get("applied_target_place_yaw", np.nan)),
        "reward": reward,
        "done": int(bool(done)),
    }
    for column, value in zip(ARM_JOINT_COLUMNS, arm_qpos):
        row[column] = float(value)
    return row


def write_replay_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=REPLAY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in REPLAY_FIELDS})


def force_open_gripper_for_release_wait(real_env: Any) -> None:
    import mujoco

    real_env.gripper_phase = "released"
    real_env.release_steps = 0
    real_env.release_event_count = max(1, int(real_env.release_event_count))
    real_env.last_manual_event = "sim2real_final_open"
    real_env._set_open_gripper_target(real_env.data.ctrl)
    mujoco.mj_forward(real_env.model, real_env.data)


def simulate_open_wait_step(real_env: Any) -> None:
    import mujoco

    target_ctrl = real_env.data.ctrl.copy()
    real_env._set_open_gripper_target(target_ctrl)
    target_ctrl = np.clip(target_ctrl, real_env._ctrl_low, real_env._ctrl_high)
    start_ctrl = real_env.data.ctrl.copy()
    for interp_idx in range(1, real_env._control_interpolation_steps + 1):
        alpha = interp_idx / real_env._control_interpolation_steps
        smooth_ctrl = (1.0 - alpha) * start_ctrl + alpha * target_ctrl
        real_env.do_simulation(
            np.clip(smooth_ctrl, real_env._ctrl_low, real_env._ctrl_high),
            real_env.frame_skip,
        )
    real_env._sync_target_site_to_active_place()
    mujoco.mj_forward(real_env.model, real_env.data)
    if real_env.render_mode == "human":
        real_env.render()


def append_post_release_wait_rows(
    *,
    args: argparse.Namespace,
    env: Any,
    real_env: Any,
    all_rows: list[dict[str, Any]],
    episode: int,
    start_step: int,
) -> None:
    wait_steps = max(0, int(args.post_release_wait_steps))
    if wait_steps <= 0:
        return

    force_open_gripper_for_release_wait(real_env)
    success_required = max(1, int(args.post_release_success_steps))
    success_streak = 0
    final_dist = np.nan

    for wait_idx in range(1, wait_steps + 1):
        simulate_open_wait_step(real_env)
        metrics = real_env._task_metrics()
        target_pose_aligned = bool(metrics.get("target_pose_aligned", False))
        if target_pose_aligned:
            success_streak += 1
        else:
            success_streak = 0
        real_env.success_counter = success_streak
        real_env.release_steps += 1
        final_dist = float(metrics.get("target_dist", np.nan))

        state = debug_state(env)
        all_rows.append(
            trajectory_row(
                real_env=real_env,
                state=state,
                episode=episode,
                step=start_step + wait_idx,
                reward=np.nan,
                done=success_streak >= success_required,
            )
        )
        if success_streak >= success_required:
            print(
                "Post-release wait selesai: objek aligned di target "
                f"selama {success_streak} step."
            )
            return

    print(
        "Post-release wait selesai: objek belum aligned penuh "
        f"setelah {wait_steps} step, target_dist terakhir={final_dist:.4f} m."
    )


def run_simulation(
    args: argparse.Namespace,
    pose: dict[str, Any],
    run_dir: Path | None,
    *,
    save_csv: bool,
) -> tuple[Path | None, list[dict[str, Any]]]:
    from qmpher.q_switch_sac import QSwitchSAC

    eval_args = build_eval_args(args)
    task_config = qswitch_eval.task_config_from_args(eval_args)
    model_path = qswitch_eval.require_file(args.model, "QMP-HER target policy")
    env = qswitch_eval.make_env(eval_args, task_config)
    primitive_ensemble = (
        qswitch_eval.build_primitives(eval_args) if args.mode == "qswitch" else None
    )
    qswitch_config = qswitch_eval.build_eval_qswitch_config(eval_args)
    deterministic_target = True
    model = QSwitchSAC.load(str(model_path), env=env, device=args.device)
    model.set_qswitch_ensemble(primitive_ensemble, qswitch_config)

    all_rows: list[dict[str, Any]] = []
    try:
        for episode in range(1, int(args.episodes) + 1):
            if args.seed is not None:
                env.seed(int(args.seed) + episode - 1)
            real_env = real_env_from_vec(env)
            real_env.set_next_reset_pose(pose)
            obs = env.reset()
            state = debug_state(env)
            all_rows.append(
                trajectory_row(
                    real_env=real_env,
                    state=state,
                    episode=episode,
                    step=0,
                    reward=np.nan,
                    done=False,
                )
            )

            done = False
            last_step = 0
            for step in range(1, int(args.max_steps) + 1):
                last_step = step
                if args.mode == "target":
                    action = qswitch_eval.action_from_target_actor_with_phase_lift(
                        model,
                        obs,
                        env,
                        deterministic=deterministic_target,
                    )
                else:
                    action = qswitch_eval.action_from_qswitch(
                        model,
                        obs,
                        env,
                        deterministic_target=deterministic_target,
                    )
                obs, rewards, dones, infos = env.step(action)
                reward = float(np.asarray(rewards).reshape(-1)[0])
                done = bool(np.asarray(dones).reshape(-1)[0])
                info = dict(infos[0]) if infos else {}
                state = qswitch_eval.debug_from_info(debug_state(env), info)
                all_rows.append(
                    trajectory_row(
                        real_env=real_env,
                        state=state,
                        episode=episode,
                        step=step,
                        reward=reward,
                        done=done,
                    )
                )
                if done or qswitch_eval.trajectory_reached_release(state, info):
                    break

            if not done:
                append_post_release_wait_rows(
                    args=args,
                    env=env,
                    real_env=real_env,
                    all_rows=all_rows,
                    episode=episode,
                    start_step=last_step,
                )
    finally:
        if primitive_ensemble is not None:
            primitive_ensemble.close()
        env.close()

    csv_path = None
    if save_csv:
        if run_dir is None:
            raise ValueError("run_dir wajib diisi ketika save_csv=True.")
        csv_path = run_dir / "replay_trajectory.csv"
        write_replay_csv(csv_path, all_rows)
    return csv_path, all_rows


def wrap_joint_error_deg(current_deg: np.ndarray, target_deg: np.ndarray) -> np.ndarray:
    return (current_deg - target_deg + 180.0) % 360.0 - 180.0


def format_deg(values: np.ndarray | list[float]) -> str:
    return ", ".join(f"{float(value):.2f}" for value in values)


def row_joint_deg(row: dict[str, Any]) -> np.ndarray:
    return np.rad2deg(
        np.asarray([row[column] for column in ARM_JOINT_COLUMNS], dtype=np.float64)
    )


def command_joint_deg_from_row(
    row: dict[str, Any], args: argparse.Namespace
) -> np.ndarray:
    offset_deg = np.asarray(args.joint_offset_deg, dtype=np.float64).reshape(6)
    return row_joint_deg(row) + offset_deg


def home_joint_deg(args: argparse.Namespace) -> np.ndarray:
    return (
        np.asarray(args.home_angles_deg, dtype=np.float64).reshape(6)
        if args.home_angles_deg is not None
        else np.asarray(args.joint_offset_deg, dtype=np.float64).reshape(6)
    )


def replay_transition_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("gripper_state", "open")),
        str(row.get("policy_phase", "n/a")),
        str(row.get("selected_label", "target_policy")),
    )


def filter_rows_for_replay(
    rows: list[dict[str, Any]],
    *,
    stride: int,
    max_points: int | None,
    min_delta_deg: float,
    phase_guard_window: int,
) -> list[dict[str, Any]]:
    if not rows:
        return []

    stride = max(1, int(stride))
    phase_guard_window = max(0, int(phase_guard_window))
    keep_indices = {0, len(rows) - 1}
    last_index = len(rows) - 1
    previous_key = replay_transition_key(rows[0])

    for index, row in enumerate(rows):
        if index % stride == 0:
            keep_indices.add(index)

        current_key = replay_transition_key(row)
        if current_key != previous_key:
            start = max(0, index - phase_guard_window - 1)
            end = min(last_index, index + phase_guard_window)
            keep_indices.update(range(start, end + 1))
        previous_key = current_key

    candidates = [rows[index] for index in sorted(keep_indices)]

    if max_points is not None and int(max_points) > 0 and len(candidates) > max_points:
        protected_rows = set()
        previous_key = replay_transition_key(candidates[0])
        for index, row in enumerate(candidates):
            current_key = replay_transition_key(row)
            if (
                index == 0
                or index == len(candidates) - 1
                or current_key != previous_key
            ):
                start = max(0, index - phase_guard_window - 1)
                end = min(len(candidates) - 1, index + phase_guard_window)
                protected_rows.update(range(start, end + 1))
            previous_key = current_key

        target_count = max(int(max_points), len(protected_rows), 2)
        indices = np.linspace(0, len(candidates) - 1, target_count)
        selected = {int(round(value)) for value in indices}
        selected.update(protected_rows)
        selected.add(0)
        selected.add(len(candidates) - 1)
        candidates = [row for index, row in enumerate(candidates) if index in selected]

    min_delta_deg = max(0.0, float(min_delta_deg))
    if min_delta_deg <= 0.0:
        return candidates

    filtered = [candidates[0]]
    last_sent_deg = row_joint_deg(candidates[0])
    last_transition_key = replay_transition_key(candidates[0])
    for row in candidates[1:]:
        target_deg = row_joint_deg(row)
        transition_key = replay_transition_key(row)
        max_delta = float(
            np.max(np.abs(wrap_joint_error_deg(target_deg, last_sent_deg)))
        )
        keep = (
            row is candidates[-1]
            or transition_key != last_transition_key
            or max_delta >= min_delta_deg
        )
        if keep:
            filtered.append(row)
            last_sent_deg = target_deg
            last_transition_key = transition_key
    return filtered


def make_replay_render_env(args: argparse.Namespace, pose: dict[str, Any]) -> Any:
    eval_args = build_eval_args(args)
    eval_args.render = args.real_replay_render
    task_config = qswitch_eval.task_config_from_args(eval_args)
    env = qswitch_eval.make_env(eval_args, task_config)
    real_env = real_env_from_vec(env)
    real_env.set_next_reset_pose(pose)
    env.reset()
    return env


def _finite_row_vec3(row: dict[str, Any], prefix: str) -> np.ndarray | None:
    values = [row.get(f"{prefix}_x"), row.get(f"{prefix}_y"), row.get(f"{prefix}_z")]
    try:
        point = np.asarray(values, dtype=np.float64).reshape(3)
    except Exception:
        return None
    return point if np.all(np.isfinite(point)) else None


def apply_replay_row_to_render_env(render_env: Any, row: dict[str, Any]) -> None:
    import mujoco

    real_env = real_env_from_vec(render_env)

    place_pos = _finite_row_vec3(row, "place")
    place_yaw = float(row.get("place_yaw", np.nan))
    if place_pos is not None and np.isfinite(place_yaw):
        real_env._set_place_pose_in_model(place_pos, real_env._yaw_to_quat(place_yaw))
        real_env._sync_target_site_to_active_place()

    qpos = real_env.data.qpos.copy()
    qvel = np.zeros_like(real_env.data.qvel)
    qpos[real_env._arm_qpos_indices] = np.asarray(
        [row[column] for column in ARM_JOINT_COLUMNS],
        dtype=np.float64,
    )

    gripper_state = str(row.get("gripper_state", "open"))
    gripper_qpos = (
        real_env._gripper_closed_target
        if gripper_state == "closed"
        else real_env._gripper_open_target
    )
    qpos[[real_env.gripL_qadr, real_env.gripR_qadr]] = gripper_qpos

    obj_pos = _finite_row_vec3(row, "obj")
    obj_yaw = float(row.get("obj_yaw", np.nan))
    if obj_pos is not None and np.isfinite(obj_yaw):
        object_info = real_env._get_active_obj_info()
        object_qposadr = int(object_info["qposadr"])
        qpos[object_qposadr : object_qposadr + 3] = obj_pos
        qpos[object_qposadr + 3 : object_qposadr + 7] = real_env._yaw_to_quat(obj_yaw)

    real_env.set_state(qpos, qvel)
    real_env.data.ctrl[real_env._arm_ctrl_indices] = qpos[real_env._arm_qpos_indices]
    if gripper_state == "closed":
        real_env._set_closed_gripper_target(real_env.data.ctrl)
    else:
        real_env._set_open_gripper_target(real_env.data.ctrl)
    real_env._sync_target_site_to_active_place()
    mujoco.mj_forward(real_env.model, real_env.data)
    real_env.render()


def execute_real(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    pose: dict[str, Any],
) -> None:
    from sim2real.remote import MyCobotRemote

    replay_rows = filter_rows_for_replay(
        rows,
        stride=args.replay_stride,
        max_points=args.replay_max_points,
        min_delta_deg=args.min_replay_delta_deg,
        phase_guard_window=args.phase_guard_window,
    )
    if not replay_rows:
        raise RuntimeError("Tidak ada trajectory row untuk dikirim ke robot.")
    print(f"Replay rows: {len(rows)} -> {len(replay_rows)}")

    render_env = None
    if args.real_replay_render != "none":
        render_env = make_replay_render_env(args, pose)

    mc = MyCobotRemote(args.robot_ip, port=args.robot_port, timeout=args.robot_timeout)
    try:
        mc.power_on()
        time.sleep(0.5)
        if not mc.update_state(timeout=args.robot_timeout):
            raise RuntimeError("Gagal ambil state robot sebelum replay.")

        if not args.no_home_before_replay:
            home_angles = home_joint_deg(args)
            print(f"Homing robot ke {home_angles.tolist()} sebelum replay...")
            home_ok = mc.send_angles_deg(
                home_angles.tolist(),
                speed=args.robot_speed,
                wait=True,
                ack_timeout=args.ack_timeout,
                settle_timeout=args.settle_timeout,
                tolerance_deg=args.tolerance_deg,
                poll_interval=args.state_poll_interval,
            )
            if not home_ok:
                raise RuntimeError("Gagal homing robot sebelum replay.")
            time.sleep(max(0.0, float(args.home_settle_seconds)))
            if not mc.update_state(timeout=args.robot_timeout):
                raise RuntimeError("Gagal ambil state robot setelah homing.")

        current_deg = np.asarray(mc.angles_deg, dtype=np.float64)
        first_target_deg = command_joint_deg_from_row(replay_rows[0], args)
        first_error = wrap_joint_error_deg(current_deg, first_target_deg)
        max_jump = float(np.max(np.abs(first_error)))
        if max_jump > float(args.max_jump_deg):
            raise RuntimeError(
                "Pose awal robot terlalu jauh dari target simulasi pertama: "
                f"{max_jump:.3f} deg > {args.max_jump_deg:.3f} deg."
            )

        last_gripper_state: str | None = None
        for index, row in enumerate(replay_rows, start=1):
            if render_env is not None:
                apply_replay_row_to_render_env(render_env, row)

            target_deg = command_joint_deg_from_row(row, args)
            print(
                f"Degrees target row {index}/{len(replay_rows)}: {format_deg(target_deg)}"
            )
            ok = mc.send_angles_deg(
                target_deg.tolist(),
                speed=args.robot_speed,
                wait=args.wait,
                ack_timeout=args.ack_timeout,
                settle_timeout=args.settle_timeout,
                tolerance_deg=args.tolerance_deg,
                poll_interval=args.state_poll_interval,
            )
            if not ok:
                state_text = "state robot tidak terbaca"
                if mc.update_state(timeout=args.robot_timeout):
                    current_deg = np.asarray(mc.angles_deg, dtype=np.float64)
                    error_deg = wrap_joint_error_deg(current_deg, target_deg)
                    state_text = (
                        f"target=[{format_deg(target_deg)}], "
                        f"current=[{format_deg(current_deg)}], "
                        f"error=[{format_deg(error_deg)}]"
                    )
                raise RuntimeError(
                    "Gagal kirim/menunggu trajectory "
                    f"row_replay={index}, csv_step={row.get('step')}, "
                    f"phase={row.get('policy_phase')}, "
                    f"gripper={row.get('gripper_state')}. {state_text}"
                )

            gripper_state = str(row.get("gripper_state", "open"))
            print(f"Gripper state: {gripper_state}")
            if gripper_state != last_gripper_state:
                mc.set_gripper_state(1 if gripper_state == "closed" else 0)
                last_gripper_state = gripper_state
            time.sleep(max(0.0, float(args.sleep_seconds)))

        if not args.no_home_after_replay:
            home_angles = home_joint_deg(args)
            print(f"Homing robot ke {home_angles.tolist()} setelah replay...")
            home_ok = mc.send_angles_deg(
                home_angles.tolist(),
                speed=args.robot_speed,
                wait=True,
                ack_timeout=args.ack_timeout,
                settle_timeout=args.settle_timeout,
                tolerance_deg=args.tolerance_deg,
                poll_interval=args.state_poll_interval,
            )
            if not home_ok:
                raise RuntimeError("Gagal homing robot setelah replay.")
            time.sleep(max(0.0, float(args.home_settle_seconds)))
    finally:
        mc.stop()
        if render_env is not None:
            render_env.close()


def main() -> None:
    args = parse_args()

    if args.execute_real and not args.pose_json:
        raise ValueError("--execute-real membutuhkan --pose-json yang sudah ada.")

    run_dir = (
        None if args.execute_real else make_run_dir(args.output_root, args.object_name)
    )

    if args.pose_json:
        pose = load_pose_json(args.pose_json)
    elif args.manual_pose:
        pose = manual_pose_from_args(args)
    elif args.skip_capture:
        raise ValueError("--skip-capture membutuhkan --pose-json atau --manual-pose.")
    else:
        pose = capture_apriltag_pose(args)

    print_pose_summary(pose)

    if run_dir is not None:
        pose_path = run_dir / "captured_pose.json"
        write_json(pose_path, pose)
        write_json(run_dir / "config.json", vars(args))
    else:
        pose_path = Path(args.pose_json).expanduser()

    csv_path, rows = run_simulation(
        args,
        pose,
        run_dir,
        save_csv=not bool(args.execute_real),
    )

    if run_dir is not None:
        summary = {
            "pose_json": str(pose_path),
            "trajectory_csv": str(csv_path),
            "rows": len(rows),
            "execute_real": bool(args.execute_real),
        }
        write_json(run_dir / "summary.json", summary)
        print(f"[OK] Pose saved: {pose_path}")
        print(f"[OK] Replay CSV: {csv_path}")
    else:
        print(f"[OK] Pose loaded: {pose_path}")
        print("[OK] Execute-real mode: tidak menyimpan file output baru.")

    print(f"[OK] Rows: {len(rows)}")
    if args.execute_real:
        execute_real(args, rows, pose)
        print("[OK] Real replay selesai.")
    else:
        print("[OK] Simulasi selesai. Tambahkan --execute-real untuk replay ke robot.")


if __name__ == "__main__":
    main()
