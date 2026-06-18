from __future__ import annotations

import argparse
import csv
import math
import os
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STEPS_CSVS = (
    PROJECT_ROOT / "logs" / "eval" / "box-final" / "steps.csv",
    PROJECT_ROOT / "logs" / "eval" / "tri-final" / "steps.csv",
    PROJECT_ROOT / "logs" / "eval" / "cylinder-final" / "steps.csv",
)
GRASPED_PHASES = {"insert", "closed", "pre_release_hold", "released"}
EE_BEFORE_GRASP_COLOR = "#2563eb"
EE_AFTER_GRASP_COLOR = "#dc2626"
OBJECT_COLOR = "#f97316"
OBJECT_EDGE_COLOR = "#9a3412"
TARGET_PLACE_COLOR = "#0891b2"


@dataclass(frozen=True)
class RunInput:
    run_dir: Path
    trajectory_csvs: list[Path]
    episodes_csv: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate bold trajectory PNGs from an eval run. Pass a steps.csv, "
            "a run directory, a trajektori directory, or individual trajectory CSVs."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help=(
            "Input path(s). Defaults to box-final, tri-final, and cylinder-final "
            "under logs/eval."
        ),
    )
    parser.add_argument(
        "--episodes",
        nargs="+",
        default=None,
        help=(
            "Only regenerate these episode numbers. Accepts spaces or commas, "
            "for example: --episodes 1 5 10 or --episodes 1,5,10."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Base output directory. Defaults to <run>/trajektori_regenerate/<timestamp>. "
            "With multiple runs, each run gets its own subdirectory."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite PNGs in the original <run>/trajektori directory.",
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
    if not path.exists() and "triangle-final" in str(path):
        alias = Path(str(path).replace("triangle-final", "tri-final"))
        if alias.exists():
            return alias.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")
    return path


def discover_run(path: Path) -> RunInput:
    if path.is_dir():
        if path.name == "trajektori":
            run_dir = path.parent
            trajectory_dir = path
        else:
            run_dir = path
            trajectory_dir = path / "trajektori"
    elif path.name in {"steps.csv", "episodes.csv"}:
        run_dir = path.parent
        trajectory_dir = run_dir / "trajektori"
    elif path.suffix.lower() == ".csv" and path.parent.name == "trajektori":
        run_dir = path.parent.parent
        trajectory_dir = path.parent
        return RunInput(run_dir, [path], optional_path(run_dir / "episodes.csv"))
    else:
        raise ValueError(
            "Input must be a steps.csv, episodes.csv, run directory, "
            "trajektori directory, or per-episode trajectory CSV."
        )

    if not trajectory_dir.exists():
        raise FileNotFoundError(f"Trajectory directory not found: {trajectory_dir}")
    trajectory_csvs = sorted(trajectory_dir.glob("*.csv"), key=trajectory_sort_key)
    if not trajectory_csvs:
        raise FileNotFoundError(f"No trajectory CSV files found in {trajectory_dir}")
    return RunInput(run_dir, trajectory_csvs, optional_path(run_dir / "episodes.csv"))


def optional_path(path: Path) -> Path | None:
    return path if path.exists() else None


def trajectory_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"episode_(\d+)", path.stem)
    episode = int(match.group(1)) if match else 10**9
    return (episode, path.name)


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
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 1.0,
        }
    )
    return plt, np, Line2D


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_episode_summaries(path: Path | None) -> dict[int, dict[str, str]]:
    if path is None:
        return {}
    summaries: dict[int, dict[str, str]] = {}
    for row in load_rows(path):
        episode = parse_int(row.get("episode"))
        if episode is not None:
            summaries[episode] = row
    return summaries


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


def parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    return None


def point_cm_from_row(
    row: dict[str, Any], prefix: str
) -> tuple[float, float, float] | None:
    if prefix == "ee":
        cm_point = point_from_columns(row, "ee_x_cm", "ee_y_cm", "ee_z_cm", 1.0)
        if cm_point is not None:
            return cm_point
        return point_from_columns(row, "ee_x", "ee_y", "ee_z", 100.0)
    return point_from_columns(row, f"{prefix}_x", f"{prefix}_y", f"{prefix}_z", 100.0)


def point_from_columns(
    row: dict[str, Any],
    x_key: str,
    y_key: str,
    z_key: str,
    scale: float,
) -> tuple[float, float, float] | None:
    point = (
        parse_float(row.get(x_key)),
        parse_float(row.get(y_key)),
        parse_float(row.get(z_key)),
    )
    if any(value is None for value in point):
        return None
    return tuple(float(value) * scale for value in point)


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


def normalize_phase(phase: Any) -> str:
    phase_label = str(phase).strip().lower()
    return "insert" if phase_label in GRASPED_PHASES else "grasping"


def episode_from_rows_or_path(rows: list[dict[str, Any]], path: Path) -> int:
    if rows:
        episode = parse_int(rows[0].get("episode"))
        if episode is not None:
            return episode
    match = re.search(r"episode_(\d+)", path.stem)
    if match:
        return int(match.group(1))
    raise ValueError(f"Could not determine episode number for {path}")


def success_from_row(row: dict[str, Any] | None) -> bool:
    if row is None:
        return False
    for key in ("success", "terminated_success", "place_success"):
        parsed = parse_bool(row.get(key))
        if parsed is not None:
            return parsed
    return False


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
        f"z={1.50:.2f} cm"
    )


def trajectory_length_cm(points_cm: Any, np: Any) -> float:
    if len(points_cm) < 2:
        return 0.0
    segment_lengths = np.linalg.norm(np.diff(points_cm, axis=0), axis=1)
    return float(np.sum(segment_lengths))


def final_obj_place_dist_cm(
    final_row: dict[str, Any] | None,
    final_object_cm: tuple[float, float, float] | None,
    place_cm: tuple[float, float, float] | None,
    np: Any,
) -> float | None:
    from_summary = parse_float(final_row.get("obj_place_dist") if final_row else None)
    if from_summary is not None:
        return from_summary * 100.0
    if final_object_cm is None or place_cm is None:
        return None
    return float(np.linalg.norm(np.asarray(final_object_cm) - np.asarray(place_cm)))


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


def plot_ee_trajectory(ax: Any, ee_points_cm: Any, phases: list[str]) -> None:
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
        phase_now = phases[index] if index < len(phases) else "grasping"
        phase_next = phases[index + 1] if index + 1 < len(phases) else phase_now
        grasped = phase_now == "insert" or phase_next == "insert"
        color = EE_AFTER_GRASP_COLOR if grasped else EE_BEFORE_GRASP_COLOR
        segment = ee_points_cm[index : index + 2]
        ax.plot(
            segment[:, 0],
            segment[:, 1],
            segment[:, 2],
            color=color,
            linewidth=4.4,
            alpha=0.97,
        )

    scatter_colors = [
        EE_AFTER_GRASP_COLOR if phase == "insert" else EE_BEFORE_GRASP_COLOR
        for phase in phases
    ]
    scatter = ax.scatter(
        ee_points_cm[:, 0],
        ee_points_cm[:, 1],
        ee_points_cm[:, 2],
        color=scatter_colors,
        s=22,
        alpha=0.78,
        depthshade=False,
    )
    scatter.set_edgecolor("none")


def save_episode_plot(
    *,
    trajectory_csv: Path,
    rows: list[dict[str, Any]],
    final_row: dict[str, Any] | None,
    output_path: Path,
    axis_limits: list[tuple[float, float]],
    tick_step_cm: float,
    dpi: int,
    elev: float,
    azim: float,
) -> bool:
    plt, np, Line2D = load_plot_modules()

    ee_points: list[tuple[float, float, float]] = []
    ee_phases: list[str] = []
    for row in rows:
        point = point_cm_from_row(row, "ee")
        if point is not None:
            ee_points.append(point)
            ee_phases.append(normalize_phase(row.get("phase")))

    if not ee_points:
        print(f"[WARN] No EE coordinates found, skipping: {trajectory_csv}")
        return False

    object_points = [
        point for row in rows if (point := point_cm_from_row(row, "obj")) is not None
    ]
    ee_points_cm = np.asarray(ee_points, dtype=float)
    object_points_cm = np.asarray(object_points, dtype=float)
    first_object = first_valid_point(rows, "obj")
    last_object = last_valid_point(rows, "obj")
    object_initial_cm = None if first_object is None else first_object[1]
    object_final_cm = None if last_object is None else last_object[1]

    place_cm = point_cm_from_row(final_row or {}, "place")
    if place_cm is None:
        first_place = first_valid_point(rows, "place")
        place_cm = None if first_place is None else first_place[1]
    place_row = final_row if point_cm_from_row(final_row or {}, "place") else rows[0]

    object_initial_yaw = yaw_deg_from_row(
        first_object[0] if first_object else None, "obj_yaw"
    )
    place_yaw = yaw_deg_from_row(rows[0], "place_yaw")
    distance_cm = final_obj_place_dist_cm(
        final_row,
        object_final_cm,
        place_cm,
        np,
    )
    success = success_from_row(final_row)
    status_text = "SUKSES" if success else "GAGAL"
    status_color = "#15803d" if success else "#b91c1c"
    ee_path_length_cm = trajectory_length_cm(ee_points_cm, np)
    fig = plt.figure(figsize=(12.8, 9.8), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")
    ax.grid(True, color="#cbd5e1", linewidth=0.75, alpha=0.78)

    plot_ee_trajectory(ax, ee_points_cm, ee_phases)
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
            s=18,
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
        "Trajektori End-Effector dan Objek",
        y=0.987,
        fontsize=24,
        fontweight="bold",
    )
    object_text = build_position_text("Posisi objek awal", object_initial_cm)
    if object_initial_yaw is not None:
        object_text += f" | Orientasi yaw={format_deg(object_initial_yaw)} deg"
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
    place_text = build_position_text("Target place", place_cm)
    if place_yaw is not None:
        place_text += f" | Orientasi yaw={format_deg(place_yaw)} deg"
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
        (
            f"Jarak akhir objek-place: {format_cm(distance_cm)} cm | "
            f"Panjang lintasan EE: {ee_path_length_cm:.2f} cm"
        ),
        ha="center",
        va="center",
        fontsize=16,
        color="#111827",
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.837,
        f"Status: {status_text}",
        ha="center",
        va="center",
        fontsize=17,
        color=status_color,
        fontweight="bold",
    )

    handles = [
        Line2D(
            [0],
            [0],
            color=EE_BEFORE_GRASP_COLOR,
            linewidth=4.0,
            label="EE trajectory",
        ),
        Line2D(
            [0],
            [0],
            color=EE_AFTER_GRASP_COLOR,
            linewidth=4.0,
            label="EE after grasp",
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


def output_dir_for_run(
    run: RunInput,
    args: argparse.Namespace,
    timestamp: str,
    multi_run: bool,
) -> Path:
    if args.overwrite:
        return run.run_dir / "trajektori"
    if args.output_dir is not None:
        base_dir = (
            resolve_path(args.output_dir)
            if Path(args.output_dir).exists()
            else Path(args.output_dir)
        )
        if not base_dir.is_absolute():
            base_dir = PROJECT_ROOT / base_dir
        base_dir = base_dir.resolve()
        return (
            base_dir / run.run_dir.name / timestamp
            if multi_run
            else base_dir / timestamp
        )
    return run.run_dir / "trajektori_regenerate" / timestamp


def validate_axis_limits(
    axis_limits: list[tuple[float, float]], tick_step_cm: float
) -> None:
    if tick_step_cm <= 0.0:
        raise ValueError("--tick-step-cm must be greater than 0.")
    for axis_name, (lower, upper) in zip(("X", "Y", "Z"), axis_limits, strict=True):
        if lower >= upper:
            raise ValueError(f"{axis_name} axis lower limit must be below upper limit.")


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
    if not episodes:
        raise ValueError("--episodes was provided but no episode numbers were parsed.")
    return episodes


def regenerate(args: argparse.Namespace) -> list[Path]:
    input_args = args.paths or [str(path) for path in DEFAULT_STEPS_CSVS]
    runs = [discover_run(resolve_path(path_arg)) for path_arg in input_args]
    selected_episodes = parse_episode_filter(args.episodes)
    axis_limits = [
        (float(args.x_limits_cm[0]), float(args.x_limits_cm[1])),
        (float(args.y_limits_cm[0]), float(args.y_limits_cm[1])),
        (float(args.z_limits_cm[0]), float(args.z_limits_cm[1])),
    ]
    validate_axis_limits(axis_limits, float(args.tick_step_cm))

    timestamp = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
    saved: list[Path] = []
    for run in runs:
        final_rows = load_episode_summaries(run.episodes_csv)
        output_dir = output_dir_for_run(run, args, timestamp, multi_run=len(runs) > 1)
        print(f"[OK] Run        : {run.run_dir}")
        print(f"[OK] Output dir : {output_dir}")
        for index, trajectory_csv in enumerate(run.trajectory_csvs, start=1):
            rows = load_rows(trajectory_csv)
            episode = episode_from_rows_or_path(rows, trajectory_csv)
            if selected_episodes is not None and episode not in selected_episodes:
                continue
            output_path = output_dir / trajectory_csv.with_suffix(".png").name
            plotted = save_episode_plot(
                trajectory_csv=trajectory_csv,
                rows=rows,
                final_row=final_rows.get(episode),
                output_path=output_path,
                axis_limits=axis_limits,
                tick_step_cm=float(args.tick_step_cm),
                dpi=int(args.dpi),
                elev=float(args.elev),
                azim=float(args.azim),
            )
            if plotted:
                saved.append(output_path)
            if index % 10 == 0 or index == len(run.trajectory_csvs):
                print(f"[OK] Plotted    : {index}/{len(run.trajectory_csvs)}")
    return saved


def main() -> None:
    saved = regenerate(parse_args())
    print(f"[OK] Saved trajectory plots: {len(saved)}")
    print("[OK] Done.")


if __name__ == "__main__":
    main()
