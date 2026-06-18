from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from qmpher.utils import resolve_repo_path, unwrap_env

if TYPE_CHECKING:
    from qmpher.q_switch_sac import QSwitchSAC


DEFAULT_XML = PROJECT_ROOT / "source" / "robot" / "object_place_box.xml"
DEFAULT_GRASP_XML = PROJECT_ROOT / "source" / "robot" / "object_lift_box.xml"
DEFAULT_INSERT_XML = PROJECT_ROOT / "source" / "robot" / "object_place_box.xml"
DEFAULT_GRASP_MODEL = PROJECT_ROOT / "melogs" / "grasp-best.zip"
DEFAULT_INSERT_MODEL = PROJECT_ROOT / "melogs" / "insert-best2.zip"
DEFAULT_RUN_ROOT = THIS_DIR / "runs"
DEFAULT_EVAL_LOG_ROOT = PROJECT_ROOT / "logs" / "eval"
DEFAULT_EVAL_POSE_CSV = THIS_DIR / "eval_pose_pairs.csv"

EVAL_POSE_FIELDS = [
    "pose_id",
    "obj_x",
    "obj_y",
    "obj_z",
    "place_x",
    "place_y",
    "place_z",
    "obj_yaw",
    "place_yaw",
]

TASK_CONFIGS: dict[str, dict[str, str | Path]] = {
    "box": {
        "xml_file": PROJECT_ROOT / "source" / "robot" / "object_place_box.xml",
        "object_name": "box",
        "place_body_name": "cube_place",
        "place_site_name": "cube_place_site",
        "place_geom_name": "cube_place_geom",
    },
    "triangle": {
        "xml_file": PROJECT_ROOT / "source" / "robot" / "object_place_triangle.xml",
        "object_name": "triangle",
        "place_body_name": "tri_place",
        "place_site_name": "tri_place_site",
        "place_geom_name": "tri_place_geom",
    },
    "cylinder": {
        "xml_file": PROJECT_ROOT / "source" / "robot" / "object_place_cylinder.xml",
        "object_name": "cylinder",
        "place_body_name": "cyl_place",
        "place_site_name": "cyl_place_site",
        "place_geom_name": "cyl_place_geom",
    },
}

EPISODE_LOG_FIELDS = [
    "run_id",
    "episode",
    "episode_in_task",
    "pose_id",
    "task",
    "object_name",
    "place_name",
    "seed",
    "steps",
    "reward",
    "done",
    "success",
    "target_pose_aligned",
    "terminated_success",
    "terminated_release",
    "terminated_lost_object",
    "selected_label",
    "ee_x_cm",
    "ee_y_cm",
    "ee_z_cm",
    "obj_x",
    "obj_y",
    "obj_z",
    "target_x",
    "target_y",
    "target_z",
    "place_x",
    "place_y",
    "place_z",
    "obj_target_dist",
    "obj_place_dist",
    "place_success_distance",
    "place_success",
    "obj_target_angle_deg",
    "ee_obj_dist",
    "object_target_local_radial_error",
    "object_target_local_height_error",
    "object_target_local_angle_deg",
    "success_counter",
]

STEP_LOG_FIELDS = [
    *EPISODE_LOG_FIELDS[:8],
    "step",
    *EPISODE_LOG_FIELDS[9:],
]

TRAJECTORY_FIELDS = [
    "run_id",
    "episode",
    "episode_in_task",
    "pose_id",
    "task",
    "object_name",
    "place_name",
    "seed",
    "step",
    "ee_x_cm",
    "ee_y_cm",
    "ee_z_cm",
    "obj_x",
    "obj_y",
    "obj_z",
    "place_x",
    "place_y",
    "place_z",
    "obj_yaw",
    "place_yaw",
    "selected_label",
    "reward",
    "done",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render/evaluate a trained QSwitchSAC model from qmp-her."
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Path to QSwitchSAC .zip. If omitted, picks the newest .zip under "
            "qmp-her/runs/**/models/."
        ),
    )
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--xml-file", default=str(DEFAULT_XML))
    parser.add_argument("--grasp-xml-file", default=str(DEFAULT_GRASP_XML))
    parser.add_argument(
        "--insert-xml-file",
        default=str(DEFAULT_INSERT_XML),
        help=(
            "Hidden insert primitive XML. Keep this box XML for the old box-only "
            "insert policy while the live eval env can use other objects."
        ),
    )
    parser.add_argument("--grasp-model", default=str(DEFAULT_GRASP_MODEL))
    parser.add_argument("--insert-model", default=str(DEFAULT_INSERT_MODEL))
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help=(
            "Default is 1 for single-task render/eval, or 100 per object with "
            "--eval-suite."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--render",
        choices=["none", "human", "rgb_array"],
        default=None,
        help="Default is human for single-task eval, or none with --eval-suite.",
    )
    parser.add_argument(
        "--mode",
        choices=["qswitch", "target"],
        default="qswitch",
        help=(
            "qswitch renders the same primitive/critic selector used during QMP "
            "rollouts; target renders only the learned SAC actor."
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--stochastic-target",
        action="store_true",
        help="Use stochastic SAC actor actions. Default is deterministic actor output.",
    )
    parser.add_argument(
        "--stochastic-primitives",
        action="store_true",
        help="Use stochastic primitive policy actions.",
    )
    parser.add_argument(
        "--non-strict-primitives",
        action="store_true",
        help="Skip primitive candidates when an adapter fails instead of raising.",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=1,
        help="Print a compact debug row every N steps. Use 0 to disable.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.02,
        help="Delay between rendered steps so the viewer is easier to inspect.",
    )
    parser.add_argument(
        "--show-env-prints",
        action="store_true",
        help="Show verbose prints coming from the environment reward/debug code.",
    )
    parser.add_argument(
        "--eval-suite",
        action="store_true",
        help=(
            "Run every object/place task for --episodes fixed pose pairs each. "
            "With the default --episodes 100, this evaluates 100 box, "
            "100 triangle, and 100 cylinder episodes."
        ),
    )
    parser.add_argument(
        "--eval-pose-csv",
        default=str(DEFAULT_EVAL_POSE_CSV),
        help=(
            "CSV with fixed eval pose pairs. Used by --eval-suite and may also "
            "be used by single-task eval when the path exists."
        ),
    )
    parser.add_argument(
        "--pose-id",
        type=int,
        default=None,
        help=(
            "Use only one pose_id from --eval-pose-csv. If --episodes is omitted, "
            "this runs one episode per selected task."
        ),
    )
    parser.add_argument(
        "--eval-log-root",
        default=str(DEFAULT_EVAL_LOG_ROOT),
        help="Root directory for evaluation CSV/JSON logs.",
    )
    parser.add_argument(
        "--no-step-log",
        action="store_true",
        help="Only write per-episode CSV rows, not per-step CSV rows.",
    )
    parser.add_argument(
        "--object-name",
        choices=sorted(TASK_CONFIGS),
        default="box",
        help="Live object name for single-task eval.",
    )
    parser.add_argument("--place-body-name", default=None)
    parser.add_argument("--place-site-name", default=None)
    parser.add_argument("--place-geom-name", default=None)
    parser.add_argument(
        "--place-success-distance",
        type=float,
        default=0.008,
        help=(
            "Evaluation success threshold for object-to-place distance. "
            "This uses the place site/body target, not the red `target` site."
        ),
    )

    parser.add_argument("--object-x-range", nargs=2, type=float, default=(0.20, 0.27))
    parser.add_argument("--object-y-range", nargs=2, type=float, default=(-0.10, 0.10))
    parser.add_argument("--object-z", type=float, default=0.025)
    parser.add_argument(
        "--object-yaw-range",
        nargs=2,
        type=float,
        default=(-np.pi / 4, np.pi / 4),
    )
    parser.add_argument(
        "--min-initial-object-target-distance",
        type=float,
        default=0.08,
        help="Minimum reset distance between object and target site, in meters.",
    )
    parser.add_argument(
        "--target-resample-attempts",
        type=int,
        default=1000,
        help="Maximum target samples tried before failing reset distance strictly.",
    )
    parser.add_argument("--reset-settle-steps", type=int, default=20)
    parser.add_argument("--manual-close-distance", type=float, default=0.01)
    parser.add_argument("--manual-close-angle-deg", type=float, default=15)
    parser.add_argument("--manual-release-distance", type=float, default=0.008)
    parser.add_argument("--manual-release-angle-deg", type=float, default=10.0)
    parser.add_argument(
        "--pre-release-hold-steps",
        type=int,
        default=20,
        help="Hold the robot still with gripper closed before opening on target.",
    )
    parser.add_argument(
        "--release-steps-required",
        type=int,
        default=80,
        help="Terminate after this many env steps in released gripper state.",
    )
    parser.add_argument("--success-distance", type=float, default=0.01)
    parser.add_argument("--success-angle-deg", type=float, default=10.0)
    parser.add_argument("--success-steps-required", type=int, default=5)

    parser.add_argument(
        "--include-zero-action",
        action="store_true",
        help="Add zero action as a Q-switch debug candidate.",
    )
    parser.add_argument(
        "--q-aggregation",
        choices=["min", "mean", "q1"],
        default="min",
    )
    parser.add_argument(
        "--selection-critic",
        choices=["target", "online"],
        default="target",
    )
    args = parser.parse_args()
    if args.episodes is None:
        args.episodes = (
            1 if args.pose_id is not None else (100 if args.eval_suite else 1)
        )
    if args.render is None:
        args.render = "none" if args.eval_suite else "human"
    return args


def require_file(path_arg: str | Path, label: str) -> Path:
    path = resolve_repo_path(path_arg)
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def resolve_latest_model(run_root_arg: str | Path) -> Path:
    run_root = resolve_repo_path(run_root_arg)
    candidates = sorted(
        run_root.glob("**/models/*.zip"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No QSwitchSAC .zip found under {run_root}. Pass --model explicitly."
        )
    return candidates[-1]


def make_env(args: argparse.Namespace, task_config: dict[str, str | Path]):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from qmpher.envs import QMPGraspInsertEnv

    xml_file = require_file(task_config["xml_file"], "QMP XML")
    render_mode = None if args.render == "none" else args.render

    def _make_env():
        return Monitor(
            QMPGraspInsertEnv(
                xml_file=str(xml_file),
                render_mode=render_mode,
                object_x_range=tuple(float(v) for v in args.object_x_range),
                object_y_range=tuple(float(v) for v in args.object_y_range),
                object_z=float(args.object_z),
                object_yaw_range=tuple(float(v) for v in args.object_yaw_range),
                min_initial_object_target_distance=float(
                    args.min_initial_object_target_distance
                ),
                target_resample_attempts=int(args.target_resample_attempts),
                reset_settle_steps=int(args.reset_settle_steps),
                close_distance=float(args.manual_close_distance),
                close_angle_deg=args.manual_close_angle_deg,
                release_distance=float(args.manual_release_distance),
                release_angle_deg=float(args.manual_release_angle_deg),
                pre_release_hold_steps=int(args.pre_release_hold_steps),
                release_steps_required=int(args.release_steps_required),
                success_distance=float(args.success_distance),
                success_angle_deg=float(args.success_angle_deg),
                success_steps_required=int(args.success_steps_required),
                object_name=str(task_config["object_name"]),
                place_body_name=str(task_config["place_body_name"]),
                place_site_name=str(task_config["place_site_name"]),
                place_geom_name=str(task_config["place_geom_name"]),
            )
        )

    return DummyVecEnv([_make_env])


def build_primitives(args: argparse.Namespace):
    from qmpher.primitives import (
        GraspPrimitiveAdapter,
        InsertPrimitiveAdapter,
        PrimitiveEnsemble,
    )

    grasp_model = require_file(args.grasp_model, "Grasp primitive model")
    insert_model = require_file(args.insert_model, "Insert primitive model")
    grasp_xml = require_file(args.grasp_xml_file, "Grasp XML")
    # The legacy primitive policies stay box-only. Live triangle/cylinder poses are
    # copied into hidden box envs by qmpher.sync for compatibility.
    insert_xml = require_file(args.insert_xml_file, "Insert XML")
    deterministic = not bool(args.stochastic_primitives)
    strict = not bool(args.non_strict_primitives)

    return PrimitiveEnsemble(
        [
            GraspPrimitiveAdapter(
                model_path=grasp_model,
                xml_file=grasp_xml,
                label="primitive_grasp",
                deterministic=deterministic,
                device=args.device,
                env_kwargs={"post_grasp_mode": "off"},
                strict=strict,
            ),
            InsertPrimitiveAdapter(
                model_path=insert_model,
                xml_file=insert_xml,
                grasp_model_path=grasp_model,
                grasp_xml_file=grasp_xml,
                label="primitive_insert",
                deterministic=deterministic,
                device=args.device,
                env_kwargs={"grasp_transfer_settle_steps": 0},
                strict=strict,
            ),
        ]
    )


def task_config_from_args(args: argparse.Namespace) -> dict[str, str | Path]:
    base = dict(TASK_CONFIGS[str(args.object_name)])
    xml_file = resolve_repo_path(args.xml_file)
    if str(args.object_name) == "box" or xml_file != resolve_repo_path(DEFAULT_XML):
        base["xml_file"] = xml_file
    if args.place_body_name is not None:
        base["place_body_name"] = str(args.place_body_name)
    if args.place_site_name is not None:
        base["place_site_name"] = str(args.place_site_name)
    if args.place_geom_name is not None:
        base["place_geom_name"] = str(args.place_geom_name)
    return base


def build_eval_schedule(total_episodes: int) -> list[str]:
    if total_episodes <= 0:
        return []
    schedule: list[str] = []
    for task_name in ["box", "triangle", "cylinder"]:
        schedule.extend([task_name] * total_episodes)
    return schedule


def create_eval_log_dir(root_arg: str | Path) -> Path:
    root = resolve_repo_path(root_arg)
    root.mkdir(parents=True, exist_ok=True)
    date_label = datetime.now().strftime("%Y-%m-%d")
    candidate = root / date_label
    if not candidate.exists():
        candidate.mkdir(parents=True)
        return candidate
    for suffix in range(2, 1000):
        candidate = root / f"{date_label}_{suffix:02d}"
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
    raise RuntimeError(f"Could not create a fresh eval log directory under {root}.")


def load_eval_pose_rows(path_arg: str | Path) -> list[dict[str, float | int]]:
    path = require_file(path_arg, "Evaluation pose CSV")
    rows: list[dict[str, float | int]] = []
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = [
            field
            for field in EVAL_POSE_FIELDS
            if field not in (reader.fieldnames or [])
        ]
        if missing:
            raise ValueError(
                f"Evaluation pose CSV {path} is missing field(s): {', '.join(missing)}"
            )
        for line_number, row in enumerate(reader, start=2):
            parsed: dict[str, float | int] = {}
            try:
                parsed["pose_id"] = int(row["pose_id"])
                for field in EVAL_POSE_FIELDS[1:]:
                    parsed[field] = float(row[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid evaluation pose row at {path}:{line_number}"
                ) from exc
            rows.append(parsed)
    if not rows:
        raise ValueError(f"Evaluation pose CSV {path} does not contain any rows.")
    return rows


def select_eval_pose_rows(
    rows: list[dict[str, float | int]],
    pose_id: int | None,
) -> list[dict[str, float | int]]:
    if pose_id is None:
        return rows
    selected = [row for row in rows if int(row["pose_id"]) == int(pose_id)]
    if not selected:
        available_ids = [int(row["pose_id"]) for row in rows]
        raise ValueError(
            f"pose_id={pose_id} was not found in evaluation pose CSV. "
            f"Available range: {min(available_ids)}..{max(available_ids)}."
        )
    return selected


def as_scalar(value: Any, default: float = np.nan) -> float:
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return default
    return scalar if np.isfinite(scalar) else default


def vec3_components(value: Any) -> tuple[float, float, float]:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except Exception:
        return (np.nan, np.nan, np.nan)
    if arr.size < 3:
        return (np.nan, np.nan, np.nan)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def yaw_from_state(debug_state: dict[str, Any], *keys: str) -> float:
    for key in keys:
        yaw = as_scalar(debug_state.get(key))
        if np.isfinite(yaw):
            return yaw
    return np.nan


def trajectory_row_from_state(
    *,
    run_id: str,
    episode: int,
    episode_in_task: int,
    pose_id: int | str | None,
    task: str,
    task_config: dict[str, str | Path],
    seed: int | None,
    step: int,
    reward: float,
    done: bool,
    debug_state: dict[str, Any],
) -> dict[str, Any]:
    ee_x, ee_y, ee_z = vec3_components(debug_state.get("ee_pos"))
    obj_x, obj_y, obj_z = vec3_components(debug_state.get("obj_pos"))
    place_x, place_y, place_z = vec3_components(
        debug_state.get("sampled_target_place_pos", debug_state.get("place_pos"))
    )
    qswitch = debug_state.get("qswitch", {})
    if not isinstance(qswitch, dict):
        qswitch = {}
    return {
        "run_id": run_id,
        "episode": int(episode),
        "episode_in_task": int(episode_in_task),
        "pose_id": "" if pose_id is None else pose_id,
        "task": task,
        "object_name": str(task_config["object_name"]),
        "place_name": str(task_config["place_body_name"]),
        "seed": "" if seed is None else int(seed),
        "step": int(step),
        "ee_x_cm": ee_x * 100.0 if np.isfinite(ee_x) else np.nan,
        "ee_y_cm": ee_y * 100.0 if np.isfinite(ee_y) else np.nan,
        "ee_z_cm": ee_z * 100.0 if np.isfinite(ee_z) else np.nan,
        "obj_x": obj_x,
        "obj_y": obj_y,
        "obj_z": obj_z,
        "place_x": place_x,
        "place_y": place_y,
        "place_z": place_z,
        "obj_yaw": yaw_from_state(
            debug_state,
            "applied_object_yaw",
            "sampled_object_yaw",
        ),
        "place_yaw": yaw_from_state(
            debug_state,
            "applied_target_place_yaw",
            "sampled_target_place_yaw",
        ),
        "selected_label": qswitch.get("selected_label", "n/a"),
        "reward": float(reward) if np.isfinite(float(reward)) else "",
        "done": int(bool(done)),
    }


def trajectory_reached_release(
    debug_state: dict[str, Any],
    info: dict[str, Any],
) -> bool:
    return bool(
        as_scalar(debug_state.get("manual_release_event_count"), 0.0) > 0.0
        or as_scalar(info.get("manual_release_event_count"), 0.0) > 0.0
        or bool(info.get("terminated_release", False))
    )


def write_trajectory_csv(path: Path, trajectory_rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRAJECTORY_FIELDS)
        writer.writeheader()
        for row in trajectory_rows:
            writer.writerow({field: row.get(field, "") for field in TRAJECTORY_FIELDS})


def finite_xyz_from_trajectory(
    trajectory_rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    steps: list[int] = []
    points: list[list[float]] = []
    for row in trajectory_rows:
        point = trajectory_point_meters(row)
        if np.all(np.isfinite(point)):
            steps.append(int(row.get("step", len(steps))))
            points.append(point)
    return (
        np.asarray(steps, dtype=np.float64),
        np.asarray(points, dtype=np.float64),
    )


def finite_prefixed_points_from_trajectory(
    trajectory_rows: list[dict[str, Any]],
    prefix: str,
) -> np.ndarray:
    points: list[np.ndarray] = []
    for row in trajectory_rows:
        point = point_from_row(row, prefix)
        if point is not None:
            points.append(point)
    return np.asarray(points, dtype=np.float64)


def trajectory_point_meters(row: dict[str, Any]) -> list[float]:
    point_cm = [
        as_scalar(row.get("ee_x_cm")),
        as_scalar(row.get("ee_y_cm")),
        as_scalar(row.get("ee_z_cm")),
    ]
    if np.all(np.isfinite(point_cm)):
        return [float(value) / 100.0 for value in point_cm]
    return [
        as_scalar(row.get("ee_x")),
        as_scalar(row.get("ee_y")),
        as_scalar(row.get("ee_z")),
    ]


def set_equal_3d_axes(ax: Any, points: np.ndarray) -> None:
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    center = (mins + maxs) / 2.0
    radius = float(np.max(maxs - mins) / 2.0)
    radius = max(radius, 1.5)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(0.0, center[2] - radius), center[2] + radius)


def point_from_row(row: dict[str, Any], prefix: str) -> np.ndarray | None:
    point = np.array(
        [
            as_scalar(row.get(f"{prefix}_x")),
            as_scalar(row.get(f"{prefix}_y")),
            as_scalar(row.get(f"{prefix}_z")),
        ],
        dtype=np.float64,
    )
    return point if np.all(np.isfinite(point)) else None


def fmt_cm_value(value_m: Any) -> str:
    value = as_scalar(value_m)
    if not np.isfinite(value):
        return "n/a"
    return f"{value * 100.0:.2f}"


def fmt_deg_value(value_rad: Any) -> str:
    value = as_scalar(value_rad)
    if not np.isfinite(value):
        return "n/a"
    return f"{np.rad2deg(value):.2f}"


def save_trajectory_plot(
    path: Path,
    trajectory_rows: list[dict[str, Any]],
    final_row: dict[str, Any] | None,
) -> None:
    if not trajectory_rows:
        return
    _steps, points = finite_xyz_from_trajectory(trajectory_rows)
    if points.size == 0:
        return
    points_cm = points * 100.0
    object_points = finite_prefixed_points_from_trajectory(trajectory_rows, "obj")
    object_points_cm = object_points * 100.0 if object_points.size else object_points

    os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

    import matplotlib

    matplotlib.use("Agg")
    local_mpl_toolkits = (
        Path(matplotlib.__file__).resolve().parent.parent / "mpl_toolkits"
    )
    if local_mpl_toolkits.exists():
        import mpl_toolkits

        mpl_toolkits_paths = list(getattr(mpl_toolkits, "__path__", []))
        local_mpl_toolkits_str = str(local_mpl_toolkits)
        if local_mpl_toolkits_str not in mpl_toolkits_paths:
            try:
                mpl_toolkits.__path__.insert(0, local_mpl_toolkits_str)
            except AttributeError:
                mpl_toolkits.__path__ = [local_mpl_toolkits_str, *mpl_toolkits_paths]
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(9.5, 9.5), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#f8fafc")
    fig.patch.set_facecolor("white")
    ax.grid(True, color="#dbe4ef", linewidth=0.8, alpha=0.8)

    first_row = trajectory_rows[0]
    place_point = point_from_row(first_row, "place")
    if place_point is None and final_row is not None:
        place_point = point_from_row(final_row, "place")
    place_header_row = (
        first_row
        if point_from_row(first_row, "place") is not None
        else (final_row or first_row)
    )

    fig.suptitle(
        "Trajektori End Effector dan Objek",
        y=0.985,
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.948,
        (
            "Posisi objek awal: "
            f"x={fmt_cm_value(first_row.get('obj_x'))} cm, "
            f"y={fmt_cm_value(first_row.get('obj_y'))} cm, "
            f"z={fmt_cm_value(first_row.get('obj_z'))} cm | "
            f"Orientasi yaw={fmt_deg_value(first_row.get('obj_yaw'))} deg"
        ),
        ha="center",
        va="center",
        fontsize=13,
    )
    fig.text(
        0.5,
        0.920,
        (
            "Target place: "
            f"x={fmt_cm_value(place_header_row.get('place_x'))} cm, "
            f"y={fmt_cm_value(place_header_row.get('place_y'))} cm, "
            f"z={fmt_cm_value(place_header_row.get('place_z'))} cm | "
            f"Orientasi yaw={fmt_deg_value(place_header_row.get('place_yaw'))} deg"
        ),
        ha="center",
        va="center",
        fontsize=13,
    )
    fig.text(
        0.5,
        0.892,
        (
            "Final obj-place: "
            f"{fmt_cm_value(final_row.get('obj_place_dist') if final_row else np.nan)} cm"
        ),
        ha="center",
        va="center",
        fontsize=13,
    )
    success = bool(as_scalar(final_row.get("success"), 0.0)) if final_row else False
    ax.text2D(
        0.5,
        0.955,
        f"Status: {'SUKSES' if success else 'GAGAL'}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        color="#15803d" if success else "#dc2626",
    )

    if len(points) >= 2:
        ax.plot(
            points_cm[:, 0],
            points_cm[:, 1],
            points_cm[:, 2],
            color="#2563eb",
            linewidth=3.2,
            alpha=0.95,
            label="EE trajectory",
        )
    else:
        ax.scatter(
            points_cm[:, 0],
            points_cm[:, 1],
            points_cm[:, 2],
            color="#2563eb",
            s=36,
        )

    scatter = ax.scatter(
        points_cm[:, 0],
        points_cm[:, 1],
        points_cm[:, 2],
        color="#2563eb",
        s=14,
        alpha=0.75,
        depthshade=False,
    )
    scatter.set_edgecolor("none")
    ax.scatter(
        points_cm[0, 0],
        points_cm[0, 1],
        points_cm[0, 2],
        color="#16a34a",
        s=70,
        marker="o",
        label="Start EE",
        depthshade=False,
    )
    ax.scatter(
        points_cm[-1, 0],
        points_cm[-1, 1],
        points_cm[-1, 2],
        color="#dc2626",
        s=80,
        marker="X",
        label="End EE",
        depthshade=False,
    )

    if object_points_cm.size:
        if len(object_points_cm) >= 2:
            ax.plot(
                object_points_cm[:, 0],
                object_points_cm[:, 1],
                object_points_cm[:, 2],
                color="#7c3aed",
                linewidth=2.8,
                alpha=0.9,
                linestyle="--",
                label="Object trajectory",
            )
        object_scatter = ax.scatter(
            object_points_cm[:, 0],
            object_points_cm[:, 1],
            object_points_cm[:, 2],
            color="#7c3aed",
            s=16,
            alpha=0.7,
            depthshade=False,
        )
        object_scatter.set_edgecolor("none")
        ax.scatter(
            object_points_cm[0, 0],
            object_points_cm[0, 1],
            object_points_cm[0, 2],
            color="#000000",
            s=70,
            marker="s",
            label="Object initial",
            depthshade=False,
        )
        ax.scatter(
            object_points_cm[-1, 0],
            object_points_cm[-1, 1],
            object_points_cm[-1, 2],
            color="#7c3aed",
            s=75,
            marker="D",
            label="Object final",
            depthshade=False,
        )

    axis_points = points_cm
    if object_points_cm.size:
        axis_points = np.vstack([axis_points, object_points_cm])
    if place_point is not None and np.all(np.isfinite(place_point)):
        axis_points = np.vstack([axis_points, (place_point * 100.0).reshape(1, 3)])
    set_equal_3d_axes(ax, axis_points)
    ax.set_xlabel("X (cm)", labelpad=12)
    ax.set_ylabel("Y (cm)", labelpad=12)
    ax.set_zlabel("Z (cm)", labelpad=16)
    ax.view_init(elev=24, azim=-58)
    handles = [
        Line2D(
            [0],
            [0],
            color="#2563eb",
            linewidth=3.0,
            label="EE trajectory",
        ),
        Line2D(
            [0],
            [0],
            color="#7c3aed",
            linewidth=2.6,
            linestyle="--",
            label="Object trajectory",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#16a34a",
            markeredgecolor="#16a34a",
            markersize=7,
            label="Start EE",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="none",
            markerfacecolor="#dc2626",
            markeredgecolor="#dc2626",
            markersize=8,
            label="End EE",
        ),
    ]
    if object_points_cm.size:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                markerfacecolor="#000000",
                markeredgecolor="#000000",
                markersize=7,
                label="Object initial",
            )
        )
        handles.append(
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor="#7c3aed",
                markeredgecolor="#7c3aed",
                markersize=7,
                label="Object final",
            )
        )
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        fontsize=11,
    )
    fig.subplots_adjust(left=0.03, right=0.93, bottom=0.04, top=0.84)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def debug_from_info(
    debug_state: dict[str, Any], info: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(debug_state)
    for key in (
        "ee_pos",
        "obj_pos",
        "target_pos",
        "place_pos",
        "obj_target_dist",
        "obj_place_dist",
        "object_target_dist",
        "obj_target_angle_rad",
        "object_target_rot_error",
        "ee_obj_dist",
        "ee_object_dist",
        "target_pose_aligned",
        "success_counter",
        "manual_release_event_count",
        "object_target_local_radial_error",
        "object_target_local_height_error",
        "object_target_local_angle_error",
    ):
        if key in info:
            merged[key] = info[key]
    if "qswitch" in info:
        merged["qswitch"] = info["qswitch"]
    return merged


def log_row_from_state(
    *,
    run_id: str,
    episode: int,
    episode_in_task: int,
    pose_id: int | str | None,
    task: str,
    task_config: dict[str, str | Path],
    seed: int | None,
    step: int,
    reward: float,
    done: bool,
    debug_state: dict[str, Any],
    info: dict[str, Any],
    place_success_distance: float,
) -> dict[str, Any]:
    ee_x, ee_y, ee_z = vec3_components(debug_state.get("ee_pos"))
    obj_x, obj_y, obj_z = vec3_components(debug_state.get("obj_pos"))
    target_x, target_y, target_z = vec3_components(debug_state.get("target_pos"))
    place_x, place_y, place_z = vec3_components(debug_state.get("place_pos"))
    qswitch = debug_state.get("qswitch", {})
    if not isinstance(qswitch, dict):
        qswitch = {}
    angle_rad = debug_state.get(
        "obj_target_angle_rad", debug_state.get("object_target_rot_error")
    )
    local_angle_rad = debug_state.get("object_target_local_angle_error")
    target_pose_aligned = bool(debug_state.get("target_pose_aligned", False))
    terminated_success = bool(info.get("terminated_success", False))
    obj_place_dist = as_scalar(debug_state.get("obj_place_dist"))
    if not np.isfinite(obj_place_dist):
        obj_place_dist = float(
            np.linalg.norm(
                np.asarray([obj_x, obj_y, obj_z], dtype=np.float64)
                - np.asarray([place_x, place_y, place_z], dtype=np.float64)
            )
        )
    place_success_distance = float(place_success_distance)
    place_success = bool(obj_place_dist <= place_success_distance)
    # if place_success:
    #     print(f"place success with obj_place_dist {obj_place_dist:.3f} at step {step}")
    success = place_success
    return {
        "run_id": run_id,
        "episode": int(episode),
        "episode_in_task": int(episode_in_task),
        "pose_id": "" if pose_id is None else pose_id,
        "task": task,
        "object_name": str(task_config["object_name"]),
        "place_name": str(task_config["place_body_name"]),
        "seed": "" if seed is None else int(seed),
        "steps": int(step),
        "step": int(step),
        "reward": float(reward),
        "done": int(bool(done)),
        "success": int(success),
        "target_pose_aligned": int(target_pose_aligned),
        "terminated_success": int(terminated_success),
        "terminated_release": int(bool(info.get("terminated_release", False))),
        "terminated_lost_object": int(bool(info.get("terminated_lost_object", False))),
        "selected_label": qswitch.get("selected_label", "n/a"),
        "ee_x": ee_x,
        "ee_y": ee_y,
        "ee_z": ee_z,
        "obj_x": obj_x,
        "obj_y": obj_y,
        "obj_z": obj_z,
        "target_x": target_x,
        "target_y": target_y,
        "target_z": target_z,
        "place_x": place_x,
        "place_y": place_y,
        "place_z": place_z,
        "obj_target_dist": as_scalar(
            debug_state.get("obj_target_dist", debug_state.get("object_target_dist"))
        ),
        "obj_place_dist": obj_place_dist,
        "place_success_distance": place_success_distance,
        "place_success": int(place_success),
        "obj_target_angle_deg": float(np.rad2deg(as_scalar(angle_rad))),
        "ee_obj_dist": as_scalar(
            debug_state.get("ee_obj_dist", debug_state.get("ee_object_dist"))
        ),
        "object_target_local_radial_error": as_scalar(
            debug_state.get("object_target_local_radial_error")
        ),
        "object_target_local_height_error": as_scalar(
            debug_state.get("object_target_local_height_error")
        ),
        "object_target_local_angle_deg": float(np.rad2deg(as_scalar(local_angle_rad))),
        "success_counter": int(debug_state.get("success_counter", 0)),
    }


def build_eval_qswitch_config(args: argparse.Namespace):
    from qmpher.q_switch_sac import QSwitchConfig

    return QSwitchConfig(
        enabled=args.mode == "qswitch",
        include_zero_action=bool(args.include_zero_action),
        epsilon_initial=0.0,
        epsilon_final=0.0,
        epsilon_decay_steps=1,
        q_aggregation=args.q_aggregation,
        use_target_critic_for_selection=args.selection_critic == "target",
    )


@contextlib.contextmanager
def maybe_suppress_stdout(enabled: bool):
    if not enabled:
        yield
        return

    with open(os.devnull, "w", encoding="utf-8") as devnull:
        with contextlib.redirect_stdout(devnull):
            yield


def first_real_env(vec_env: Any) -> Any:
    env = vec_env.envs[0]
    return unwrap_env(env)


def get_debug_state(vec_env: Any) -> dict[str, Any]:
    env = first_real_env(vec_env)
    getter = getattr(env, "get_debug_state", None)
    if not callable(getter):
        return {}
    try:
        state = getter()
    except Exception:
        return {}
    return dict(state) if isinstance(state, dict) else {}


def action_from_target_actor(
    model: "QSwitchSAC",
    obs: Any,
    *,
    deterministic: bool,
) -> np.ndarray:
    action, _ = model.predict(obs, deterministic=deterministic)
    return np.asarray(action, dtype=np.float32).reshape(1, -1)


def action_from_target_actor_with_debug(
    model: "QSwitchSAC",
    obs: Any,
    *,
    deterministic: bool,
) -> np.ndarray:
    action = action_from_target_actor(
        model,
        obs,
        deterministic=deterministic,
    )
    action = np.clip(
        action,
        model.action_space.low,
        model.action_space.high,
    )
    action_norm = float(np.linalg.norm(action))
    model._push_debug(
        {
            "enabled": 0,
            "num_candidates": 1,
            "candidate_labels": ["target_policy"],
            "candidate_sources": ["target_policy"],
            "candidate_q_values": [np.nan],
            "candidate_action_norms": [action_norm],
            "selected_index": 0,
            "selected_label": "target_policy",
            "selected_q": np.nan,
            "selected_action_norm": action_norm,
            "selection_mode": "target_actor",
            "target_included": 1,
            "num_timesteps": int(model.num_timesteps),
        }
    )
    return np.asarray(action, dtype=np.float32).reshape(1, -1)


def action_from_qswitch(
    model: "QSwitchSAC",
    obs: Any,
    vec_env: Any,
    *,
    deterministic_target: bool,
) -> np.ndarray:
    single_obs = model._extract_single_obs(obs)
    target_env = vec_env.envs[0]
    target_action = action_from_target_actor(
        model,
        obs,
        deterministic=deterministic_target,
    )
    selected_action, _buffer_action = model.qswitch_action(
        obs=single_obs,
        parent_action=target_action,
        target_env=target_env,
    )
    return selected_action


def fmt_float(value: Any, digits: int = 3) -> str:
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(scalar):
        return "nan"
    return f"{scalar:.{digits}f}"


def print_step_summary(
    *,
    episode: int,
    step: int,
    reward: float,
    done: bool,
    debug_state: dict[str, Any],
) -> None:
    qswitch = debug_state.get("qswitch", {})
    if not isinstance(qswitch, dict):
        qswitch = {}

    selected = qswitch.get("selected_label", "target_policy")
    selected_q = qswitch.get("selected_q", np.nan)
    selected_action_norm = qswitch.get("selected_action_norm", np.nan)
    ee_obj_dist = debug_state.get("ee_obj_dist", debug_state.get("ee_object_dist"))
    obj_target_dist = debug_state.get(
        "obj_target_dist", debug_state.get("object_target_dist")
    )
    obj_target_angle_rad = debug_state.get(
        "obj_target_angle_rad", debug_state.get("object_target_rot_error")
    )
    obj_target_angle_deg = (
        np.rad2deg(float(obj_target_angle_rad))
        if obj_target_angle_rad is not None
        else np.nan
    )
    lift_height = debug_state.get("lift_height")
    aligned = int(bool(debug_state.get("target_pose_aligned", False)))
    success_counter = debug_state.get("success_counter", 0)

    print(
        " | ".join(
            [
                f"ep {episode}",
                f"step {step}",
                f"reward {fmt_float(reward)}",
                f"sel {selected}",
                f"q {fmt_float(selected_q, 2)}",
                f"|a| {fmt_float(selected_action_norm, 2)}",
                f"ee-obj {fmt_float(ee_obj_dist)}",
                f"obj-tgt {fmt_float(obj_target_dist)}",
                f"ang {fmt_float(obj_target_angle_deg, 1)}deg",
                f"lift {fmt_float(lift_height)}",
                f"aligned {aligned}",
                f"succ {success_counter}",
                f"done {int(done)}",
            ]
        ),
        flush=True,
    )


def run_task_episodes(
    *,
    args: argparse.Namespace,
    qswitch_cls: type["QSwitchSAC"],
    model_path: Path,
    task: str,
    task_config: dict[str, str | Path],
    run_id: str,
    episode_start: int,
    episode_count: int,
    eval_pose_rows: list[dict[str, float | int]] | None,
    episode_writer: csv.DictWriter,
    step_writer: csv.DictWriter | None,
    trajectory_dir: Path,
) -> list[dict[str, Any]]:
    env = make_env(args, task_config)
    primitive_ensemble = build_primitives(args) if args.mode == "qswitch" else None
    qswitch_config = build_eval_qswitch_config(args)
    deterministic_target = not bool(args.stochastic_target)

    model = qswitch_cls.load(str(model_path), env=env, device=args.device)
    model.set_qswitch_ensemble(primitive_ensemble, qswitch_config)

    max_steps = int(
        args.max_steps or getattr(first_real_env(env), "max_episode_steps", 500)
    )
    suppress_env_prints = not bool(args.show_env_prints)
    rows: list[dict[str, Any]] = []

    try:
        for local_episode_idx in range(episode_count):
            global_episode = episode_start + local_episode_idx
            seed = args.seed + global_episode - 1 if args.seed is not None else None
            if seed is not None:
                env.seed(seed)
            pose_row = None
            pose_id = None
            if eval_pose_rows:
                pose_row = eval_pose_rows[local_episode_idx % len(eval_pose_rows)]
                pose_id = pose_row.get("pose_id")
                setter = getattr(first_real_env(env), "set_next_reset_pose", None)
                if not callable(setter):
                    raise RuntimeError(
                        "Evaluation env does not support fixed reset poses."
                    )
                setter(pose_row)
            obs = env.reset()
            final_row: dict[str, Any] | None = None
            trajectory_rows: list[dict[str, Any]] = []
            trajectory_recording_active = True
            reset_debug_state = get_debug_state(env)
            trajectory_rows.append(
                trajectory_row_from_state(
                    run_id=run_id,
                    episode=global_episode,
                    episode_in_task=local_episode_idx + 1,
                    pose_id=pose_id,
                    task=task,
                    task_config=task_config,
                    seed=seed,
                    step=0,
                    reward=np.nan,
                    done=False,
                    debug_state=reset_debug_state,
                )
            )

            for step_idx in range(1, max_steps + 1):
                if args.mode == "target":
                    action = action_from_target_actor_with_debug(
                        model,
                        obs,
                        deterministic=deterministic_target,
                    )
                else:
                    action = action_from_qswitch(
                        model,
                        obs,
                        env,
                        deterministic_target=deterministic_target,
                    )

                with maybe_suppress_stdout(suppress_env_prints):
                    obs, rewards, dones, infos = env.step(action)

                reward = float(np.asarray(rewards).reshape(-1)[0])
                done = bool(np.asarray(dones).reshape(-1)[0])
                info = dict(infos[0]) if infos else {}
                debug_state = debug_from_info(get_debug_state(env), info)
                row = log_row_from_state(
                    run_id=run_id,
                    episode=global_episode,
                    episode_in_task=local_episode_idx + 1,
                    pose_id=pose_id,
                    task=task,
                    task_config=task_config,
                    seed=seed,
                    step=step_idx,
                    reward=reward,
                    done=done,
                    debug_state=debug_state,
                    info=info,
                    place_success_distance=float(args.place_success_distance),
                )
                final_row = row
                if trajectory_recording_active:
                    trajectory_rows.append(
                        trajectory_row_from_state(
                            run_id=run_id,
                            episode=global_episode,
                            episode_in_task=local_episode_idx + 1,
                            pose_id=pose_id,
                            task=task,
                            task_config=task_config,
                            seed=seed,
                            step=step_idx,
                            reward=reward,
                            done=done,
                            debug_state=debug_state,
                        )
                    )
                    if trajectory_reached_release(debug_state, info):
                        trajectory_recording_active = False

                if step_writer is not None:
                    step_writer.writerow(
                        {field: row.get(field, "") for field in STEP_LOG_FIELDS}
                    )

                if args.print_every > 0 and step_idx % args.print_every == 0:
                    print_step_summary(
                        episode=global_episode,
                        step=step_idx,
                        reward=reward,
                        done=done,
                        debug_state=debug_state,
                    )

                if args.sleep > 0.0 and args.render != "none":
                    time.sleep(float(args.sleep))

                if done:
                    break

            if final_row is not None:
                episode_writer.writerow(
                    {field: final_row.get(field, "") for field in EPISODE_LOG_FIELDS}
                )
                rows.append(final_row)
                pose_suffix = f"_pose{pose_id}" if pose_id is not None else ""
                file_stem = (
                    f"episode_{global_episode:03d}_{task}"
                    f"{pose_suffix}_{str(task_config['object_name'])}"
                )
                write_trajectory_csv(
                    trajectory_dir / f"{file_stem}.csv",
                    trajectory_rows,
                )
                save_trajectory_plot(
                    trajectory_dir / f"{file_stem}.png",
                    trajectory_rows,
                    final_row,
                )
                print(
                    f"[EP] {global_episode:03d} task={task} "
                    f"success={final_row['success']} steps={final_row['steps']} "
                    f"obj-place={fmt_float(final_row['obj_place_dist'])}",
                    flush=True,
                )
    finally:
        if primitive_ensemble is not None:
            primitive_ensemble.close()
        env.close()

    return rows


def write_summary(
    log_dir: Path, rows: list[dict[str, Any]], args: argparse.Namespace
) -> None:
    by_task: dict[str, dict[str, Any]] = {}
    for task in sorted({str(row["task"]) for row in rows}):
        task_rows = [row for row in rows if row["task"] == task]
        success_count = sum(int(row["success"]) for row in task_rows)
        by_task[task] = {
            "episodes": len(task_rows),
            "success": success_count,
            "success_rate": success_count / len(task_rows) if task_rows else 0.0,
            "mean_steps": (
                float(np.mean([float(row["steps"]) for row in task_rows]))
                if task_rows
                else 0.0
            ),
            "mean_obj_target_dist": (
                float(np.nanmean([float(row["obj_target_dist"]) for row in task_rows]))
                if task_rows
                else np.nan
            ),
        }
    total_success = sum(int(row["success"]) for row in rows)
    summary = {
        "episodes": len(rows),
        "success": total_success,
        "success_rate": total_success / len(rows) if rows else 0.0,
        "by_task": by_task,
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    with (log_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)


def main() -> None:
    args = parse_args()
    try:
        from qmpher.q_switch_sac import QSwitchSAC
    except ModuleNotFoundError as exc:
        if exc.name == "stable_baselines3":
            print(
                "stable_baselines3 is required for Q-switch evaluation. "
                "Install the project dependencies first, for example: "
                "python -m pip install -r requirements.txt",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        raise

    model_path = (
        require_file(args.model, "QSwitchSAC model")
        if args.model
        else resolve_latest_model(args.run_root)
    )
    log_dir = create_eval_log_dir(args.eval_log_root)
    trajectory_dir = log_dir / "trajektori"
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    run_id = log_dir.name
    all_eval_pose_rows = load_eval_pose_rows(args.eval_pose_csv)
    eval_pose_rows = select_eval_pose_rows(all_eval_pose_rows, args.pose_id)
    schedule = (
        build_eval_schedule(int(args.episodes))
        if args.eval_suite
        else ["single"] * int(args.episodes)
    )

    config_path = log_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model_path": str(model_path),
                "schedule": schedule,
                "eval_pose_csv": str(resolve_repo_path(args.eval_pose_csv)),
                "eval_pose_count": len(eval_pose_rows),
                "eval_pose_total_count": len(all_eval_pose_rows),
                "selected_pose_id": args.pose_id,
                "task_configs": {
                    key: {sub_key: str(value) for sub_key, value in value.items()}
                    for key, value in TASK_CONFIGS.items()
                },
                "args": vars(args),
            },
            file,
            indent=2,
            default=str,
        )

    print(f"[OK] Model : {model_path}")
    print(f"[OK] Render: {args.render}")
    print(f"[OK] Mode  : {args.mode}")
    print(
        f"[OK] Poses : {resolve_repo_path(args.eval_pose_csv)} "
        f"({len(eval_pose_rows)}/{len(all_eval_pose_rows)})"
    )
    if args.pose_id is not None:
        row = eval_pose_rows[0]
        print(
            "[OK] Pose  : "
            f"id={int(row['pose_id'])} "
            f"obj=({row['obj_x']:.6f}, {row['obj_y']:.6f}, {row['obj_z']:.6f}) "
            f"place=({row['place_x']:.6f}, {row['place_y']:.6f}, {row['place_z']:.6f}) "
            f"yaw=({row['obj_yaw']:.6f}, {row['place_yaw']:.6f})"
        )
    print(f"[OK] Logs  : {log_dir}")
    print(f"[OK] Traj  : {trajectory_dir}")
    if args.eval_suite:
        counts = {task: schedule.count(task) for task in sorted(TASK_CONFIGS)}
        print(f"[OK] Suite : {counts}")
    if args.render != "none":
        print("Close the MuJoCo viewer or press Ctrl+C to stop.")

    all_rows: list[dict[str, Any]] = []
    try:
        with (log_dir / "episodes.csv").open(
            "w", newline="", encoding="utf-8"
        ) as episode_file:
            episode_writer = csv.DictWriter(episode_file, fieldnames=EPISODE_LOG_FIELDS)
            episode_writer.writeheader()
            step_file_cm = (
                contextlib.nullcontext(None)
                if args.no_step_log
                else (log_dir / "steps.csv").open("w", newline="", encoding="utf-8")
            )
            with step_file_cm as step_file:
                step_writer = None
                if step_file is not None:
                    step_writer = csv.DictWriter(step_file, fieldnames=STEP_LOG_FIELDS)
                    step_writer.writeheader()

                episode_cursor = 1
                if args.eval_suite:
                    for task in ["box", "triangle", "cylinder"]:
                        episode_count = schedule.count(task)
                        if episode_count <= 0:
                            continue
                        rows = run_task_episodes(
                            args=args,
                            qswitch_cls=QSwitchSAC,
                            model_path=model_path,
                            task=task,
                            task_config=TASK_CONFIGS[task],
                            run_id=run_id,
                            episode_start=episode_cursor,
                            episode_count=episode_count,
                            eval_pose_rows=eval_pose_rows,
                            episode_writer=episode_writer,
                            step_writer=step_writer,
                            trajectory_dir=trajectory_dir,
                        )
                        all_rows.extend(rows)
                        episode_cursor += episode_count
                else:
                    task_config = task_config_from_args(args)
                    rows = run_task_episodes(
                        args=args,
                        qswitch_cls=QSwitchSAC,
                        model_path=model_path,
                        task=str(args.object_name),
                        task_config=task_config,
                        run_id=run_id,
                        episode_start=1,
                        episode_count=int(args.episodes),
                        eval_pose_rows=eval_pose_rows,
                        episode_writer=episode_writer,
                        step_writer=step_writer,
                        trajectory_dir=trajectory_dir,
                    )
                    all_rows.extend(rows)
    except KeyboardInterrupt:
        print("\n[STOP] Evaluation interrupted.")
    finally:
        write_summary(log_dir, all_rows, args)
        total_success = sum(int(row["success"]) for row in all_rows)
        total = len(all_rows)
        rate = total_success / total if total else 0.0
        print(f"[DONE] episodes={total} success={total_success} rate={rate:.3f}")
        print(f"[DONE] logs={log_dir}")


if __name__ == "__main__":
    main()
