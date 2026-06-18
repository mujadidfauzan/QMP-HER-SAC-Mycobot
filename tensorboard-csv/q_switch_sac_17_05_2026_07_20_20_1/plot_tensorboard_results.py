from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN_DIR = Path(__file__).resolve().parent
EVENT_FILE = RUN_DIR / "events.out.tfevents.1778977222.trkb-MS-7D99.208881.0"
PLOT_DIR = RUN_DIR / "plots_revisi"
MAX_STEP = 2_000_000


PLOT_KEYS = ("reward", "success", "selection", "critic", "actor", "selected_q")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ekstrak scalar TensorBoard dan buat plot hasil Q-Switch SAC."
    )
    parser.add_argument(
        "--event-file",
        default=str(EVENT_FILE),
        help="Path file events.out.tfevents. Default memakai file di folder script.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PLOT_DIR),
        help="Folder output plot PNG/PDF.",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=MAX_STEP,
        help="Batas maksimum environment step yang dianalisis.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=None,
        help=(
            "Ukuran rolling window untuk smoothing. Default otomatis berdasarkan "
            "jumlah titik data."
        ),
    )
    parser.add_argument(
        "--smoothing",
        dest="smoothing",
        action="store_true",
        default=True,
        help="Aktifkan smoothing untuk semua plot. Default aktif.",
    )
    parser.add_argument(
        "--no-smoothing",
        dest="smoothing",
        action="store_false",
        help="Matikan smoothing untuk semua plot.",
    )
    parser.add_argument(
        "--no-smoothing-reward",
        action="store_true",
        help="Matikan smoothing hanya untuk plot reward mean.",
    )
    parser.add_argument(
        "--no-smoothing-success",
        action="store_true",
        help="Matikan smoothing hanya untuk plot success rate.",
    )
    parser.add_argument(
        "--no-smoothing-selection",
        action="store_true",
        help="Matikan smoothing hanya untuk plot Q-switch selection.",
    )
    parser.add_argument(
        "--no-smoothing-critic",
        action="store_true",
        help="Matikan smoothing hanya untuk plot critic loss.",
    )
    parser.add_argument(
        "--no-smoothing-actor",
        action="store_true",
        help="Matikan smoothing hanya untuk plot actor loss.",
    )
    parser.add_argument(
        "--no-smoothing-selected-q",
        action="store_true",
        help="Matikan smoothing hanya untuk plot selected Q.",
    )
    return parser.parse_args()


def smoothing_flags(args: argparse.Namespace) -> dict[str, bool]:
    flags = {key: bool(args.smoothing) for key in PLOT_KEYS}
    if args.no_smoothing_reward:
        flags["reward"] = False
    if args.no_smoothing_success:
        flags["success"] = False
    if args.no_smoothing_selection:
        flags["selection"] = False
    if args.no_smoothing_critic:
        flags["critic"] = False
    if args.no_smoothing_actor:
        flags["actor"] = False
    if args.no_smoothing_selected_q:
        flags["selected_q"] = False
    return flags


def load_scalars(event_file: Path) -> pd.DataFrame:
    accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    accumulator.Reload()

    rows: list[dict[str, float | int | str]] = []
    for tag in accumulator.Tags().get("scalars", []):
        for event in accumulator.Scalars(tag):
            rows.append(
                {
                    "tag": tag,
                    "step": int(event.step),
                    "wall_time": float(event.wall_time),
                    "value": float(event.value),
                }
            )

    if not rows:
        raise RuntimeError(f"Tidak ada scalar tag pada {event_file}")
    return pd.DataFrame(rows).sort_values(["tag", "step"]).reset_index(drop=True)


def tag_df(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    return df.loc[df["tag"] == tag, ["step", "value"]].copy()


def has_tag(df: pd.DataFrame, tag: str) -> bool:
    return bool((df["tag"] == tag).any())


def smooth(values: pd.Series, window: int | None = None) -> pd.Series:
    n = len(values)
    if n <= 3:
        return values
    if window is None:
        window = max(5, min(101, n // 25))
    if window % 2 == 0:
        window += 1
    return values.rolling(
        window=window,
        min_periods=max(2, window // 5),
        center=True,
    ).mean()


def style_axis(ax: plt.Axes, ylabel: str) -> None:
    ax.set_xlabel("Step (Juta)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linewidth=0.8)


def plot_single_metric(
    df: pd.DataFrame,
    *,
    tag: str,
    title: str,
    ylabel: str,
    label: str,
    color: str,
    filename: str,
    output_dir: Path,
    use_smoothing: bool,
    smooth_window: int | None,
    ylim: tuple[float, float] | None = None,
) -> None:
    data = tag_df(df, tag)
    if data.empty:
        raise ValueError(f"Tag tidak ditemukan: {tag}")

    x = data["step"].to_numpy(dtype=float) / 1_000_000.0
    y = data["value"].astype(float)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    if use_smoothing:
        ax.plot(
            x,
            y,
            color=color,
            alpha=0.16,
            linewidth=1.0,
            label="Original Data",
        )
        ax.plot(
            x,
            smooth(y, smooth_window),
            color=color,
            linewidth=2.4,
            label=f"Smoothed Data (Window=50)",
        )
    else:
        ax.plot(x, y, color=color, alpha=0.9, linewidth=1.8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    if ylim is not None:
        ax.set_ylim(*ylim)
    style_axis(ax, ylabel)
    if use_smoothing:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename}.png", dpi=240)
    fig.savefig(output_dir / f"{filename}.pdf")
    plt.close(fig)


def plot_qswitch_selection(
    df: pd.DataFrame,
    *,
    output_dir: Path,
    use_smoothing: bool,
    smooth_window: int | None,
) -> None:
    lines = [
        ("custom/qs/sel/pg", "Primitive grasp", "#2563eb"),
        ("custom/qs/sel/pi", "Primitive insert", "#f97316"),
        ("custom/qs/sel/tp", "Target policy", "#16a34a"),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for tag, label, color in lines:
        if not has_tag(df, tag):
            continue
        data = tag_df(df, tag)
        x = data["step"].to_numpy(dtype=float) / 1_000_000.0
        y = data["value"].astype(float)
        if use_smoothing:
            ax.scatter(x, y, color=color, alpha=0.045, s=9, linewidths=0)
            ax.plot(
                x,
                smooth(y, smooth_window),
                color=color,
                linewidth=2.3,
                label=label,
            )
        else:
            ax.step(
                x,
                y,
                where="post",
                color=color,
                alpha=0.72,
                linewidth=1.2,
                label=label,
            )

    ax.set_title("Grafik Frekuensi Pemilihan Q-Switch", fontsize=14, fontweight="bold")
    ax.set_ylim(-0.03, 1.03)
    style_axis(ax, "Frekuensi pemilihan")
    ax.legend(ncol=3, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "03_qswitch_selection.png", dpi=240)
    fig.savefig(output_dir / "03_qswitch_selection.pdf")
    plt.close(fig)


def summarize_tag(data: pd.DataFrame) -> dict[str, float | int]:
    values = data["value"].astype(float).to_numpy()
    steps = data["step"].astype(int).to_numpy()
    n = len(values)
    tail_n = max(1, int(np.ceil(0.10 * n)))
    head_n = max(1, int(np.ceil(0.10 * n)))
    return {
        "count": int(n),
        "first_step": int(steps[0]),
        "last_step": int(steps[-1]),
        "first": float(values[0]),
        "last": float(values[-1]),
        "min": float(np.nanmin(values)),
        "max": float(np.nanmax(values)),
        "mean": float(np.nanmean(values)),
        "early_10pct_mean": float(np.nanmean(values[:head_n])),
        "late_10pct_mean": float(np.nanmean(values[-tail_n:])),
    }


def build_summary(
    df: pd.DataFrame,
    *,
    event_file: Path,
    max_step: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    rows = []
    summary_by_tag: dict[str, dict[str, float | int]] = {}
    for tag, group in df.groupby("tag", sort=True):
        item = summarize_tag(group)
        summary_by_tag[tag] = item
        rows.append({"tag": tag, **item})

    selected_tags = [
        "rollout/ep_rew_mean",
        "rollout/success_rate",
        "custom/qs/sel/pg",
        "custom/qs/sel/pi",
        "custom/qs/sel/tp",
        "train/critic_loss",
        "train/actor_loss",
        "custom/qs/sel_q",
    ]
    report = {
        "event_file": str(event_file),
        "analysis_step_limit": int(max_step),
        "num_scalar_rows": int(len(df)),
        "num_tags": int(df["tag"].nunique()),
        "step_min": int(df["step"].min()),
        "step_max": int(df["step"].max()),
        "selected_metrics": {
            tag: summary_by_tag[tag] for tag in selected_tags if tag in summary_by_tag
        },
    }
    return pd.DataFrame(rows), report


def main() -> None:
    args = parse_args()
    event_file = Path(args.event_file).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    max_step = int(args.max_step)
    smooth_by_plot = smoothing_flags(args)

    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_scalars(event_file)
    df = df.loc[df["step"] <= max_step].copy()
    if df.empty:
        raise RuntimeError(f"Tidak ada scalar row sampai max_step={max_step}.")
    df.to_csv(RUN_DIR / "scalars_long.csv", index=False)

    summary_df, report = build_summary(df, event_file=event_file, max_step=max_step)
    summary_df.to_csv(RUN_DIR / "scalar_summary.csv", index=False)
    (RUN_DIR / "summary_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    plot_single_metric(
        df,
        tag="rollout/ep_rew_mean",
        title="Grafik Total Reward",
        ylabel="Reward ",
        label="Reward ",
        color="#2563eb",
        filename="01_reward_mean",
        output_dir=output_dir,
        use_smoothing=smooth_by_plot["reward"],
        smooth_window=args.smooth_window,
    )
    plot_single_metric(
        df,
        tag="rollout/success_rate",
        title="Grafik Success Rate",
        ylabel="Success rate",
        label="Success rate",
        color="#15803d",
        filename="02_success_rate",
        output_dir=output_dir,
        use_smoothing=smooth_by_plot["success"],
        smooth_window=args.smooth_window,
        ylim=(-0.03, 1.03),
    )
    plot_qswitch_selection(
        df,
        output_dir=output_dir,
        use_smoothing=smooth_by_plot["selection"],
        smooth_window=args.smooth_window,
    )
    plot_single_metric(
        df,
        tag="train/critic_loss",
        title="Grafik Critic Loss",
        ylabel="Loss",
        label="Critic loss",
        color="#dc2626",
        filename="04_critic_loss",
        output_dir=output_dir,
        use_smoothing=smooth_by_plot["critic"],
        smooth_window=args.smooth_window,
    )
    plot_single_metric(
        df,
        tag="train/actor_loss",
        title="Grafik Actor Loss",
        ylabel="Loss",
        label="Actor loss",
        color="#7c3aed",
        filename="05_actor_loss",
        output_dir=output_dir,
        use_smoothing=smooth_by_plot["actor"],
        smooth_window=args.smooth_window,
    )
    plot_single_metric(
        df,
        tag="custom/qs/sel_q",
        title="Grafik Nilai Q Terpilih",
        ylabel="Q value",
        label="Nilai Q Terpilih",
        color="#0f766e",
        filename="06_selected_q",
        output_dir=output_dir,
        use_smoothing=smooth_by_plot["selected_q"],
        smooth_window=args.smooth_window,
    )

    print(f"Memuat {len(df)} scalar rows dari {df['tag'].nunique()} tags")
    print(f"Batas analisis max_step={max_step}")
    print(f"Smoothing per plot: {smooth_by_plot}")
    print(f"CSV tersimpan di: {RUN_DIR}")
    print(f"Plot tersimpan di: {output_dir}")


if __name__ == "__main__":
    main()
