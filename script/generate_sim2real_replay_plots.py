from __future__ import annotations

import argparse
import csv
import math
import os
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "logs" / "sim2real_qmpher"
GRASPED_STATES = {"closed", "insert", "pre_release_hold", "released"}
EE_BEFORE_GRASP_COLOR = "#2563eb"
EE_AFTER_GRASP_COLOR = "#dc2626"
OBJECT_COLOR = "#f97316"
OBJECT_EDGE_COLOR = "#9a3412"
TARGET_PLACE_COLOR = "#0891b2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 3D replay trajectory plots from logs/sim2real_qmpher "
            "replay_trajectory.csv files."
        )
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=str(DEFAULT_ROOT),
        help="Root folder, object folder, episode folder, or replay_trajectory.csv.",
    )
    parser.add_argument(
        "--replay-stride",
        type=int,
        default=7,
        help="Plot every Nth replay row. The final row is always kept.",
    )
    parser.add_argument(
        "--objects",
        nargs="+",
        default=None,
        help="Optional object filters, for example: --objects box triangle cylinder.",
    )
    parser.add_argument(
        "--episodes",
        nargs="+",
        default=None,
        help=(
            "Optional episode filters. Accepts spaces or commas, for example: "
            "--episodes 1 5 10 or --episodes 1,5,10."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output base directory. Defaults to <root>/replay_plots_stride_<N>/<timestamp> "
            "for folder input, or the episode folder for --overwrite."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Save replay_trajectory_plot.png inside each episode folder.",
    )
    parser.add_argument("--tick-step-cm", type=float, default=10.0)
    parser.add_argument("--x-limits-cm", nargs=2, type=float, default=(0.0, 40.0))
    parser.add_argument("--y-limits-cm", nargs=2, type=float, default=(-20.0, 20.0))
    parser.add_argument("--z-limits-cm", nargs=2, type=float, default=(0.0, 45.0))
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--elev", type=float, default=24.0)
    parser.add_argument("--azim", type=float, default=-58.0)
    return parser.parse_args()


def resolve_path(path_arg: str | Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")
    return path


def load_plot_modules() -> tuple[Any, Any, Any]:
    os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))
    try:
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
                    mpl_toolkits.__path__ = [
                        local_mpl_toolkits_str,
                        *mpl_toolkits_paths,
                    ]

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unable to import Axes3D.*")
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        import numpy as np
        from matplotlib.lines import Line2D
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib and numpy are required. Install them with: "
            "pip install matplotlib numpy"
        ) from exc

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelweight": "normal",
            "axes.titleweight": "bold",
            "axes.linewidth": 1.0,
        }
    )
    return plt, np, Line2D


def parse_int(value: Any) -> int | None:
    try:
        parsed = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    return parsed


def parse_float(value: Any) -> float | None:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def parse_episode_filter(values: list[str] | None) -> set[int] | None:
    if values is None:
        return None
    episodes: set[int] = set()
    for value in values:
        for item in str(value).split(","):
            item = item.strip()
            if not item:
                continue
            episode = parse_int(item)
            if episode is None or episode <= 0:
                raise ValueError(f"Invalid episode number: {item}")
            episodes.add(episode)
    return episodes or None


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def point_cm_from_row(
    row: dict[str, Any], prefix: str
) -> tuple[float, float, float] | None:
    point = (
        parse_float(row.get(f"{prefix}_x")),
        parse_float(row.get(f"{prefix}_y")),
        parse_float(row.get(f"{prefix}_z")),
    )
    if any(value is None for value in point):
        return None
    return tuple(float(value) * 100.0 for value in point)


def first_valid_point(
    rows: list[dict[str, Any]],
    prefix: str,
) -> tuple[dict[str, Any], tuple[float, float, float]] | None:
    for row in rows:
        point = point_cm_from_row(row, prefix)
        if point is not None:
            return row, point
    return None


def last_valid_point(
    rows: list[dict[str, Any]],
    prefix: str,
) -> tuple[dict[str, Any], tuple[float, float, float]] | None:
    for row in reversed(rows):
        point = point_cm_from_row(row, prefix)
        if point is not None:
            return row, point
    return None


def yaw_deg_from_row(row: dict[str, Any] | None, key: str) -> float | None:
    if row is None:
        return None
    yaw_rad = parse_float(row.get(key))
    if yaw_rad is None:
        return None
    return math.degrees(yaw_rad)


def format_cm(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def format_deg(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def build_position_text(label: str, point_cm: tuple[float, float, float] | None) -> str:
    if point_cm is None:
        return f"{label}: -"
    return (
        f"{label}: "
        f"x={point_cm[0]:.2f} cm, "
        f"y={point_cm[1]:.2f} cm, "
        f"z={point_cm[2]:.2f} cm"
    )


def trajectory_length_cm(points_cm: Any, np: Any) -> float:
    if len(points_cm) < 2:
        return 0.0
    segment_lengths = np.linalg.norm(np.diff(points_cm, axis=0), axis=1)
    return float(np.sum(segment_lengths))


def final_obj_place_dist_cm(
    object_final_cm: tuple[float, float, float] | None,
    place_cm: tuple[float, float, float] | None,
    np: Any,
) -> float | None:
    if object_final_cm is None or place_cm is None:
        return None
    return float(np.linalg.norm(np.asarray(object_final_cm) - np.asarray(place_cm)))


def is_grasped(row: dict[str, Any]) -> bool:
    state = str(
        row.get("gripper_state") or row.get("policy_phase") or row.get("phase") or ""
    )
    return state.strip().lower() in GRASPED_STATES


def stride_rows(rows: list[dict[str, str]], stride: int) -> list[dict[str, str]]:
    if stride <= 0:
        raise ValueError("--replay-stride must be greater than 0.")
    if not rows:
        return rows
    sampled = rows[::stride]
    if sampled[-1] is not rows[-1]:
        sampled.append(rows[-1])
    return sampled


def set_axis_ticks(
    ax: Any,
    np: Any,
    limits: list[tuple[float, float]],
    tick_step_cm: float,
) -> None:
    axis_setters = (
        (ax.set_xlim, ax.set_xticks),
        (ax.set_ylim, ax.set_yticks),
        (ax.set_zlim, ax.set_zticks),
    )
    for (set_lim, set_ticks), (lower, upper) in zip(axis_setters, limits, strict=True):
        set_lim(lower, upper)
        tick_start = math.ceil(lower / tick_step_cm) * tick_step_cm
        tick_end = math.floor(upper / tick_step_cm) * tick_step_cm
        ticks = np.arange(tick_start, tick_end + 0.5 * tick_step_cm, tick_step_cm)
        set_ticks(ticks)
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect([upper - lower for lower, upper in limits])


def plot_ee_trajectory(ax: Any, ee_points_cm: Any, grasped: list[bool]) -> None:
    if len(ee_points_cm) < 2:
        ax.scatter(
            ee_points_cm[:, 0],
            ee_points_cm[:, 1],
            ee_points_cm[:, 2],
            color=EE_BEFORE_GRASP_COLOR,
            s=70,
            depthshade=False,
        )
        return

    for index in range(len(ee_points_cm) - 1):
        after_grasp = grasped[index] or grasped[index + 1]
        color = EE_AFTER_GRASP_COLOR if after_grasp else EE_BEFORE_GRASP_COLOR
        segment = ee_points_cm[index : index + 2]
        ax.plot(
            segment[:, 0],
            segment[:, 1],
            segment[:, 2],
            color=color,
            linewidth=4.4,
            alpha=0.97,
        )

    colors = [
        EE_AFTER_GRASP_COLOR if value else EE_BEFORE_GRASP_COLOR for value in grasped
    ]
    scatter = ax.scatter(
        ee_points_cm[:, 0],
        ee_points_cm[:, 1],
        ee_points_cm[:, 2],
        color=colors,
        s=24,
        alpha=0.78,
        depthshade=False,
    )
    scatter.set_edgecolor("none")


def discover_replay_csvs(root: Path) -> list[Path]:
    if root.is_file():
        if root.name != "replay_trajectory.csv":
            raise ValueError(f"Expected replay_trajectory.csv, got: {root}")
        return [root]
    if (root / "replay_trajectory.csv").exists():
        return [root / "replay_trajectory.csv"]
    return sorted(root.glob("**/replay_trajectory.csv"), key=replay_sort_key)


def replay_sort_key(path: Path) -> tuple[str, int, str]:
    object_name = path.parent.parent.name if path.parent.parent else ""
    match = re.search(r"episode_(\d+)", path.parent.name)
    episode = int(match.group(1)) if match else 10**9
    return (object_name, episode, str(path))


def episode_number(csv_path: Path, rows: list[dict[str, Any]]) -> int | None:
    match = re.search(r"episode_(\d+)", csv_path.parent.name)
    if match:
        return int(match.group(1))
    if rows:
        episode = parse_int(rows[0].get("episode"))
        if episode is not None:
            return episode
    return None


def output_path_for_csv(
    csv_path: Path,
    input_root: Path,
    output_base: Path | None,
    timestamp: str,
    stride: int,
    overwrite: bool,
) -> Path:
    if overwrite:
        return csv_path.parent / "replay_trajectory_plot.png"
    if output_base is None:
        base = (
            (input_root if input_root.is_dir() else input_root.parent)
            / f"replay_plots_stride_{stride}"
            / timestamp
        )
    else:
        base = output_base / timestamp
    object_name = csv_path.parent.parent.name
    episode_name = csv_path.parent.name
    return base / object_name / f"{episode_name}_replay_trajectory.png"


def save_plot(
    *,
    csv_path: Path,
    rows: list[dict[str, str]],
    sampled_rows: list[dict[str, str]],
    output_path: Path,
    stride: int,
    axis_limits: list[tuple[float, float]],
    tick_step_cm: float,
    dpi: int,
    elev: float,
    azim: float,
) -> bool:
    plt, np, Line2D = load_plot_modules()

    ee_points = [
        point
        for row in sampled_rows
        if (point := point_cm_from_row(row, "ee")) is not None
    ]
    object_points = [
        point
        for row in sampled_rows
        if (point := point_cm_from_row(row, "obj")) is not None
    ]
    if not ee_points:
        print(f"[WARN] No EE coordinates found, skipping: {csv_path}")
        return False

    ee_points_cm = np.asarray(ee_points, dtype=float)
    object_points_cm = np.asarray(object_points, dtype=float)
    grasped = [
        is_grasped(row)
        for row in sampled_rows
        if point_cm_from_row(row, "ee") is not None
    ]

    first_object = first_valid_point(rows, "obj")
    last_object = last_valid_point(rows, "obj")
    first_place = first_valid_point(rows, "place")
    object_initial_cm = None if first_object is None else first_object[1]
    object_final_cm = None if last_object is None else last_object[1]
    place_cm = None if first_place is None else first_place[1]
    object_initial_yaw = yaw_deg_from_row(
        first_object[0] if first_object else None, "obj_yaw"
    )
    place_yaw = yaw_deg_from_row(first_place[0] if first_place else None, "place_yaw")
    distance_cm = final_obj_place_dist_cm(object_final_cm, place_cm, np)
    ee_path_length = trajectory_length_cm(ee_points_cm, np)

    episode = episode_number(csv_path, rows)
    object_name = csv_path.parent.parent.name
    title_suffix = (
        f"{object_name} episode {episode:03d}" if episode is not None else object_name
    )

    fig = plt.figure(figsize=(12.8, 9.8), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")
    ax.grid(True, color="#cbd5e1", linewidth=0.75, alpha=0.78)

    plot_ee_trajectory(ax, ee_points_cm, grasped)
    if object_points_cm.size:
        if len(object_points_cm) >= 2:
            ax.plot(
                object_points_cm[:, 0],
                object_points_cm[:, 1],
                object_points_cm[:, 2],
                color=OBJECT_COLOR,
                linewidth=3.1,
                linestyle="--",
                alpha=0.9,
            )
        object_scatter = ax.scatter(
            object_points_cm[:, 0],
            object_points_cm[:, 1],
            object_points_cm[:, 2],
            color=OBJECT_COLOR,
            s=20,
            alpha=0.58,
            depthshade=False,
        )
        object_scatter.set_edgecolor("none")

    ax.scatter(
        ee_points_cm[0, 0],
        ee_points_cm[0, 1],
        ee_points_cm[0, 2],
        color="#16a34a",
        s=150,
        marker="o",
        depthshade=False,
    )
    ax.scatter(
        ee_points_cm[-1, 0],
        ee_points_cm[-1, 1],
        ee_points_cm[-1, 2],
        color=EE_AFTER_GRASP_COLOR,
        s=170,
        marker="X",
        depthshade=False,
    )
    if object_initial_cm is not None:
        ax.scatter(
            object_initial_cm[0],
            object_initial_cm[1],
            object_initial_cm[2],
            color="#fdba74",
            edgecolors=OBJECT_COLOR,
            linewidths=1.5,
            s=155,
            marker="s",
            depthshade=False,
        )
    if object_final_cm is not None:
        ax.scatter(
            object_final_cm[0],
            object_final_cm[1],
            object_final_cm[2],
            color=OBJECT_COLOR,
            edgecolors=OBJECT_EDGE_COLOR,
            linewidths=1.5,
            s=170,
            marker="^",
            depthshade=False,
        )
    if place_cm is not None:
        ax.scatter(
            place_cm[0],
            place_cm[1],
            place_cm[2],
            color=TARGET_PLACE_COLOR,
            s=175,
            marker="D",
            depthshade=False,
        )

    set_axis_ticks(ax, np, axis_limits, tick_step_cm)
    ax.set_xlabel("X (cm)", labelpad=18, fontsize=16, fontweight="bold")
    ax.set_ylabel("Y (cm)", labelpad=18, fontsize=16, fontweight="bold")
    ax.set_zlabel("Z (cm)", labelpad=18, fontsize=16, fontweight="bold")
    ax.tick_params(axis="both", which="major", labelsize=13, pad=7)
    ax.view_init(elev=elev, azim=azim)

    fig.suptitle(
        f"Replay Trajektori Sim2Real",
        y=0.987,
        fontsize=24,
        fontweight="bold",
    )
    object_text = build_position_text("Posisi objek awal", object_initial_cm)
    if object_initial_yaw is not None:
        object_text += f" | Orientasi yaw={format_deg(object_initial_yaw)} deg"
    place_text = build_position_text("Target place", place_cm)
    if place_yaw is not None:
        place_text += f" | Orientasi yaw={format_deg(place_yaw)} deg"

    fig.text(
        0.5,
        0.942,
        object_text,
        ha="center",
        va="center",
        fontsize=16,
        color="#111827",
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.907,
        place_text,
        ha="center",
        va="center",
        fontsize=16,
        color="#111827",
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.872,
        (f"Panjang lintasan EE replay: {ee_path_length:.2f} cm | "),
        ha="center",
        va="center",
        fontsize=16,
        color="#111827",
        fontweight="bold",
    )

    handles = [
        Line2D(
            [0], [0], color=EE_BEFORE_GRASP_COLOR, linewidth=4.0, label="EE trajectory"
        ),
        Line2D(
            [0], [0], color=EE_AFTER_GRASP_COLOR, linewidth=4.0, label="EE after grasp"
        ),
        Line2D(
            [0],
            [0],
            color=OBJECT_COLOR,
            linewidth=3.0,
            linestyle="--",
            alpha=0.9,
            label="Object trajectory",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#16a34a",
            markeredgecolor="#16a34a",
            markersize=10,
            label="Start EE",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="none",
            markerfacecolor=EE_AFTER_GRASP_COLOR,
            markeredgecolor=EE_AFTER_GRASP_COLOR,
            markersize=11,
            label="End EE",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="#fdba74",
            markeredgecolor=OBJECT_COLOR,
            markersize=10,
            label="Object initial",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor=OBJECT_COLOR,
            markeredgecolor=OBJECT_EDGE_COLOR,
            markersize=10,
            label="Object final",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=TARGET_PLACE_COLOR,
            markeredgecolor=TARGET_PLACE_COLOR,
            markersize=10,
            label="Target place",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.98),
        prop={"size": 13, "weight": "normal"},
        frameon=True,
        framealpha=0.94,
    )
    fig.subplots_adjust(left=0.03, right=0.94, bottom=0.04, top=0.81)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return True


def validate_axis_limits(
    axis_limits: list[tuple[float, float]], tick_step_cm: float
) -> None:
    if tick_step_cm <= 0.0:
        raise ValueError("--tick-step-cm must be greater than 0.")
    for axis_name, (lower, upper) in zip(("X", "Y", "Z"), axis_limits, strict=True):
        if lower >= upper:
            raise ValueError(f"{axis_name} axis lower limit must be below upper limit.")


def generate(args: argparse.Namespace) -> list[Path]:
    input_root = resolve_path(args.root)
    replay_csvs = discover_replay_csvs(input_root)
    selected_objects = (
        None if args.objects is None else {name.lower() for name in args.objects}
    )
    selected_episodes = parse_episode_filter(args.episodes)
    output_base = (
        None if args.output_dir is None else resolve_output_base(args.output_dir)
    )
    axis_limits = [
        (float(args.x_limits_cm[0]), float(args.x_limits_cm[1])),
        (float(args.y_limits_cm[0]), float(args.y_limits_cm[1])),
        (float(args.z_limits_cm[0]), float(args.z_limits_cm[1])),
    ]
    validate_axis_limits(axis_limits, float(args.tick_step_cm))
    timestamp = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")

    saved: list[Path] = []
    for csv_path in replay_csvs:
        object_name = csv_path.parent.parent.name.lower()
        if selected_objects is not None and object_name not in selected_objects:
            continue
        rows = load_rows(csv_path)
        episode = episode_number(csv_path, rows)
        if selected_episodes is not None and episode not in selected_episodes:
            continue
        sampled_rows = stride_rows(rows, int(args.replay_stride))
        output_path = output_path_for_csv(
            csv_path,
            input_root,
            output_base,
            timestamp,
            int(args.replay_stride),
            bool(args.overwrite),
        )
        plotted = save_plot(
            csv_path=csv_path,
            rows=rows,
            sampled_rows=sampled_rows,
            output_path=output_path,
            stride=int(args.replay_stride),
            axis_limits=axis_limits,
            tick_step_cm=float(args.tick_step_cm),
            dpi=int(args.dpi),
            elev=float(args.elev),
            azim=float(args.azim),
        )
        if plotted:
            saved.append(output_path)
            print(f"[OK] Saved: {output_path}")
    return saved


def resolve_output_base(output_dir_arg: str) -> Path:
    path = Path(output_dir_arg).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def main() -> None:
    saved = generate(parse_args())
    print(f"[OK] Saved replay plots: {len(saved)}")
    print("[OK] Done.")


if __name__ == "__main__":
    main()
