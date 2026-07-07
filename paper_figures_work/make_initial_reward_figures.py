from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Group, Line, Path as RLPath, Rect, String
from reportlab.lib import colors


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = PROJECT_ROOT / "result"
OUT_DIR = Path(os.environ.get("PAPER_FIGURES_OUT_DIR", str(BASE_DIR / "paper_figures")))
N_RL_STEPS_PER_EPISODE = 2208
COLOR_PALETTE = [
    "#1f77b4",
    "#2ca02c",
    "#9467bd",
    "#8c564b",
    "#d62728",
    "#ff7f0e",
    "#17becf",
    "#bcbd22",
    "#e377c2",
    "#7f7f7f",
]
KNOWN_ALGORITHM_ORDER = ["TD3", "DDPG", "PPO", "SAC"]


def preferred_algorithm_order(algorithm: str) -> tuple[int, str]:
    if algorithm in KNOWN_ALGORITHM_ORDER:
        return KNOWN_ALGORITHM_ORDER.index(algorithm), algorithm
    return len(KNOWN_ALGORITHM_ORDER), algorithm


def find_training_csv(run_dir: Path) -> Path | None:
    candidates = sorted(run_dir.glob("*_all_train_episodes.csv"))
    if candidates:
        return candidates[0]
    path = run_dir / "train_episodes.csv"
    if path.exists():
        return path
    return None


def find_eval_csv(run_dir: Path) -> Path | None:
    candidates = sorted(run_dir.glob("**/*eval_summary.csv"))
    if candidates:
        return candidates[0]
    path = run_dir / "comparison.csv"
    if path.exists():
        return path
    return None


def infer_episode_column(columns: Iterable[str], algorithm: str) -> str | None:
    expected = f"cumulative_{algorithm.lower()}_episode"
    if expected in columns:
        return expected
    if "episode" in columns:
        return "episode"
    cumulative_cols = [col for col in columns if col.startswith("cumulative_") and col.endswith("_episode")]
    if cumulative_cols:
        return cumulative_cols[0]
    return None


def discover_result_specs() -> tuple[dict[str, str], dict[str, dict], dict[str, dict]]:
    discovered: dict[str, dict] = {}
    if not BASE_DIR.exists():
        raise FileNotFoundError(f"Missing result directory: {BASE_DIR}")

    for algorithm_dir in sorted(path for path in BASE_DIR.iterdir() if path.is_dir()):
        algorithm = algorithm_dir.name.upper()
        if algorithm == "PAPER_FIGURES":
            continue

        run_specs = []
        for script_dir in sorted(path for path in algorithm_dir.iterdir() if path.is_dir()):
            for run_dir in sorted(path for path in script_dir.iterdir() if path.is_dir()):
                train_path = find_training_csv(run_dir)
                eval_path = find_eval_csv(run_dir)
                if train_path is not None and eval_path is not None:
                    run_specs.append((run_dir, train_path, eval_path))

        if run_specs:
            discovered[algorithm] = max(run_specs, key=lambda item: item[0].name)

    if not discovered:
        raise FileNotFoundError(f"No complete algorithm result runs found under: {BASE_DIR}")

    algorithms = sorted(discovered, key=preferred_algorithm_order)
    color_map = {
        algorithm: COLOR_PALETTE[index % len(COLOR_PALETTE)]
        for index, algorithm in enumerate(algorithms)
    }
    training_specs = {}
    eval_specs = {}

    for algorithm in algorithms:
        _run_dir, train_path, eval_path = discovered[algorithm]
        training_columns = pd.read_csv(train_path, nrows=0).columns
        eval_columns = pd.read_csv(eval_path, nrows=0).columns
        training_episode_col = infer_episode_column(training_columns, algorithm)
        eval_episode_col = infer_episode_column(eval_columns, algorithm)

        if training_episode_col is None:
            raise ValueError(f"{train_path} has no episode column")

        training_specs[algorithm] = {
            "path": train_path,
            "episode_col": training_episode_col,
        }
        eval_specs[algorithm] = {
            "path": eval_path,
            "episode_col": eval_episode_col,
        }

    return color_map, training_specs, eval_specs


COLORS, TRAINING_SPECS, EVAL_SPECS = discover_result_specs()

TRAIN_REQUIRED_COLUMNS = {
    "episode_reward",
    "tou_total_cost",
    "total_energy_kWh",
    "super_peak_energy_kWh",
    "comfort_violation_hours",
}

EVAL_REQUIRED_COLUMNS = {
    "tou_total_cost",
    "total_energy_kWh",
    "super_peak_energy_kWh",
    "occupied_violation_hours",
    "total_comfort_violation_K2",
}


def hex_color(hex_value: str, alpha: float = 1.0) -> colors.Color:
    hex_value = hex_value.lstrip("#")
    r = int(hex_value[0:2], 16) / 255.0
    g = int(hex_value[2:4], 16) / 255.0
    b = int(hex_value[4:6], 16) / 255.0
    return colors.Color(r, g, b, alpha=alpha)


BLACK = hex_color("#222222")
GREY = hex_color("#666666")
LIGHT_GREY = hex_color("#D8D8D8")
WHITE = colors.white


def check_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")


def check_columns(df: pd.DataFrame, required: set[str], source: Path) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{source} missing required columns: {missing}")


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def load_training_data() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for algo, spec in TRAINING_SPECS.items():
        path = spec["path"]
        check_file(path)
        df = pd.read_csv(path)
        check_columns(df, TRAIN_REQUIRED_COLUMNS | {spec["episode_col"]}, path)

        episode = numeric_series(df, spec["episode_col"]).astype(int)
        reward = numeric_series(df, "episode_reward")
        out = pd.DataFrame(
            {
                "data_kind": "training",
                "algorithm": algo,
                "source_file": str(path),
                "episode": episode,
                "training_steps": episode * N_RL_STEPS_PER_EPISODE,
                "episode_reward": reward,
                "reward_ma5": reward.rolling(window=5, min_periods=1).mean(),
                "tou_total_cost": numeric_series(df, "tou_total_cost"),
                "total_energy_kWh": numeric_series(df, "total_energy_kWh"),
                "super_peak_energy_kWh": numeric_series(df, "super_peak_energy_kWh"),
                "comfort_violation_hours": numeric_series(df, "comfort_violation_hours"),
                "stage": df["stage"] if "stage" in df.columns else "",
                "note": df["note"] if "note" in df.columns else "",
            }
        )
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def infer_candidate_type(row: pd.Series, algorithm: str) -> str:
    name = str(row.get("model_name", row.get("algo", "")))
    if "final" in name.lower():
        return "final"
    if "ckpt" in name.lower() or "checkpoint" in name.lower():
        return "checkpoint"
    return "stage"


def max_training_episode(algorithm: str) -> int:
    spec = TRAINING_SPECS[algorithm]
    df = pd.read_csv(spec["path"], usecols=[spec["episode_col"]])
    return int(numeric_series(df, spec["episode_col"]).max())


def load_eval_data() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for algo, spec in EVAL_SPECS.items():
        path = spec["path"]
        check_file(path)
        df = pd.read_csv(path)
        check_columns(df, EVAL_REQUIRED_COLUMNS, path)

        model_name = df["model_name"] if "model_name" in df.columns else df["algo"]
        if spec["episode_col"] is None:
            candidate_episode = pd.Series([max_training_episode(algo)] * len(df), index=df.index)
        else:
            check_columns(df, {spec["episode_col"]}, path)
            candidate_episode = numeric_series(df, spec["episode_col"]).astype(int)

        out = pd.DataFrame(
            {
                "data_kind": "eval_candidate",
                "algorithm": algo,
                "source_file": str(path),
                "model_name": model_name,
                "candidate_episode": candidate_episode,
                "candidate_type": [infer_candidate_type(row, algo) for _, row in df.iterrows()],
                "tou_total_cost": numeric_series(df, "tou_total_cost"),
                "total_energy_kWh": numeric_series(df, "total_energy_kWh"),
                "super_peak_energy_kWh": numeric_series(df, "super_peak_energy_kWh"),
                "occupied_violation_hours": numeric_series(df, "occupied_violation_hours"),
                "total_comfort_violation_K2": numeric_series(df, "total_comfort_violation_K2"),
                "occupied_max_zone_temp_C": numeric_series(df, "occupied_max_zone_temp_C")
                if "occupied_max_zone_temp_C" in df.columns
                else np.nan,
            }
        )
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


@dataclass
class PlotArea:
    x0: float
    y0: float
    width: float
    height: float
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def x(self, value: float) -> float:
        if self.xmax == self.xmin:
            return self.x0
        return self.x0 + (value - self.xmin) / (self.xmax - self.xmin) * self.width

    def y(self, value: float) -> float:
        if self.ymax == self.ymin:
            return self.y0
        return self.y0 + (value - self.ymin) / (self.ymax - self.ymin) * self.height


def text(
    drawing: Drawing | Group,
    x: float,
    y: float,
    value: str,
    size: float = 10,
    anchor: str = "start",
    color: colors.Color = BLACK,
    font: str = "Times-Roman",
) -> None:
    s = String(x, y, value, fontName=font, fontSize=size, fillColor=color)
    s.textAnchor = anchor
    drawing.add(s)


def add_rotated_text(
    drawing: Drawing | Group,
    x: float,
    y: float,
    value: str,
    angle: float,
    size: float = 10,
    anchor: str = "middle",
) -> None:
    g = Group()
    g.translate(x, y)
    g.rotate(angle)
    s = String(0, 0, value, fontName="Times-Roman", fontSize=size, fillColor=BLACK)
    s.textAnchor = anchor
    g.add(s)
    drawing.add(g)


def nice_ticks(vmin: float, vmax: float, n: int = 5) -> list[float]:
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        return [vmin]
    raw_step = abs(vmax - vmin) / max(n - 1, 1)
    magnitude = 10 ** math.floor(math.log10(raw_step))
    residual = raw_step / magnitude
    if residual <= 1:
        step = magnitude
    elif residual <= 2:
        step = 2 * magnitude
    elif residual <= 5:
        step = 5 * magnitude
    else:
        step = 10 * magnitude
    start = math.floor(vmin / step) * step
    end = math.ceil(vmax / step) * step
    ticks = []
    value = start
    while value <= end + 0.5 * step:
        ticks.append(value)
        value += step
    return ticks


def fmt_number(value: float) -> str:
    if abs(value) < 1e-9:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value - round(value)) < 1e-9:
        return f"{value:.0f}"
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def add_axes(
    drawing: Drawing,
    area: PlotArea,
    xlabel: str,
    ylabel: str,
    title: str,
    xticks: Iterable[float] | None = None,
    yticks: Iterable[float] | None = None,
) -> None:
    drawing.add(Rect(area.x0, area.y0, area.width, area.height, fillColor=None, strokeColor=BLACK, strokeWidth=0.8))
    xticks = [t for t in (list(xticks) if xticks is not None else nice_ticks(area.xmin, area.xmax)) if area.xmin <= t <= area.xmax]
    yticks = [t for t in (list(yticks) if yticks is not None else nice_ticks(area.ymin, area.ymax)) if area.ymin <= t <= area.ymax]

    for tick in xticks:
        x = area.x(tick)
        drawing.add(Line(x, area.y0, x, area.y0 + area.height, strokeColor=LIGHT_GREY, strokeWidth=0.35))
        drawing.add(Line(x, area.y0, x, area.y0 - 4, strokeColor=BLACK, strokeWidth=0.6))
        text(drawing, x, area.y0 - 16, fmt_number(tick), size=8, anchor="middle")

    for tick in yticks:
        y = area.y(tick)
        drawing.add(Line(area.x0, y, area.x0 + area.width, y, strokeColor=LIGHT_GREY, strokeWidth=0.35))
        drawing.add(Line(area.x0, y, area.x0 - 4, y, strokeColor=BLACK, strokeWidth=0.6))
        text(drawing, area.x0 - 8, y - 3, fmt_number(tick), size=8, anchor="end")

    text(drawing, area.x0 + area.width / 2, area.y0 - 36, xlabel, size=11, anchor="middle")
    add_rotated_text(drawing, area.x0 - 52, area.y0 + area.height / 2, ylabel, 90, size=11)
    text(drawing, area.x0 + area.width / 2, area.y0 + area.height + 18, title, size=12, anchor="middle", font="Times-Bold")


def make_polyline(points: list[tuple[float, float]], stroke: colors.Color, width: float, alpha: float = 1.0) -> RLPath:
    path = RLPath()
    started = False
    for x, y in points:
        if not np.isfinite(x) or not np.isfinite(y):
            started = False
            continue
        if not started:
            path.moveTo(x, y)
            started = True
        else:
            path.lineTo(x, y)
    path.strokeColor = colors.Color(stroke.red, stroke.green, stroke.blue, alpha=alpha)
    path.strokeWidth = width
    path.fillColor = None
    return path


def clip_segment_to_area(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    area: PlotArea,
) -> tuple[float, float, float, float] | None:
    """Clip one data-space segment to the plot area with Liang-Barsky clipping."""
    dx = x1 - x0
    dy = y1 - y0
    p = [-dx, dx, -dy, dy]
    q = [x0 - area.xmin, area.xmax - x0, y0 - area.ymin, area.ymax - y0]
    u1, u2 = 0.0, 1.0

    for pi, qi in zip(p, q):
        if abs(pi) < 1e-12:
            if qi < 0:
                return None
            continue
        ratio = qi / pi
        if pi < 0:
            if ratio > u2:
                return None
            u1 = max(u1, ratio)
        else:
            if ratio < u1:
                return None
            u2 = min(u2, ratio)

    return (
        x0 + u1 * dx,
        y0 + u1 * dy,
        x0 + u2 * dx,
        y0 + u2 * dy,
    )


def clipped_plot_segments(
    x_values: Iterable[float],
    y_values: Iterable[float],
    area: PlotArea,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segments = []
    points = [
        (float(x), float(y))
        for x, y in zip(x_values, y_values)
        if np.isfinite(float(x)) and np.isfinite(float(y))
    ]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        clipped = clip_segment_to_area(x0, y0, x1, y1, area)
        if clipped is None:
            continue
        cx0, cy0, cx1, cy1 = clipped
        segments.append(((area.x(cx0), area.y(cy0)), (area.x(cx1), area.y(cy1))))
    return segments


def save_drawing(builder, basename: str, width_in: float, height_in: float) -> list[Path]:
    outputs: list[Path] = []

    vector = builder(width_in * 72, height_in * 72)
    pdf_path = OUT_DIR / f"{basename}.pdf"
    svg_path = OUT_DIR / f"{basename}.svg"
    renderPDF.drawToFile(vector, str(pdf_path))
    renderSVG.drawToFile(vector, str(svg_path))
    outputs += [pdf_path, svg_path]
    return outputs


class PILCanvas:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.image = Image.new("RGB", (width, height), "white")
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def y(self, value: float) -> float:
        return self.height - value

    def line(self, xy: tuple[float, float, float, float], fill, width: int = 1, dash: bool = False) -> None:
        x1, y1, x2, y2 = xy
        y1, y2 = self.y(y1), self.y(y2)
        if not dash:
            self.draw.line((x1, y1, x2, y2), fill=fill, width=max(1, int(width)))
            return
        segments = 24
        for i in range(segments):
            if i % 2 == 0:
                t0 = i / segments
                t1 = (i + 1) / segments
                self.draw.line(
                    (
                        x1 + (x2 - x1) * t0,
                        y1 + (y2 - y1) * t0,
                        x1 + (x2 - x1) * t1,
                        y1 + (y2 - y1) * t1,
                    ),
                    fill=fill,
                    width=max(1, int(width)),
                )

    def rect(self, xy: tuple[float, float, float, float], outline, fill=None, width: int = 1) -> None:
        x0, y0, x1, y1 = xy
        self.draw.rectangle((x0, self.y(y1), x1, self.y(y0)), outline=outline, fill=fill, width=max(1, int(width)))

    def circle(self, x: float, y: float, r: float, outline, fill=None, width: int = 1) -> None:
        py = self.y(y)
        self.draw.ellipse((x - r, py - r, x + r, py + r), outline=outline, fill=fill, width=max(1, int(width)))

    def polygon(self, points: list[tuple[float, float]], outline, fill=None, width: int = 1) -> None:
        pts = [(x, self.y(y)) for x, y in points]
        self.draw.polygon(pts, outline=outline, fill=fill)
        if outline is not None and width > 1:
            self.draw.line(pts + [pts[0]], fill=outline, width=max(1, int(width)))

    def polyline(self, points: list[tuple[float, float]], fill, width: int = 1) -> None:
        if len(points) < 2:
            return
        pts = [(x, self.y(y)) for x, y in points]
        self.draw.line(pts, fill=fill, width=max(1, int(width)), joint="curve")

    def text(self, x: float, y: float, value: str, font: ImageFont.FreeTypeFont, fill, anchor: str = "start") -> None:
        bbox = self.draw.textbbox((0, 0), value, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        px = x
        if anchor == "middle":
            px -= tw / 2
        elif anchor == "end":
            px -= tw
        py = self.y(y) - th
        self.draw.text((px, py), value, font=font, fill=fill)

    def rotated_text(self, x: float, y: float, value: str, font: ImageFont.FreeTypeFont, fill, angle: int = 90) -> None:
        bbox = self.draw.textbbox((0, 0), value, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        layer = Image.new("RGBA", (tw + 8, th + 8), (255, 255, 255, 0))
        d = ImageDraw.Draw(layer)
        d.text((4, 4), value, font=font, fill=fill)
        rotated = layer.rotate(angle, expand=True)
        self.image.paste(rotated, (int(x - rotated.width / 2), int(self.y(y) - rotated.height / 2)), rotated)


def rgba(hex_value: str, alpha: int = 255) -> tuple[int, int, int, int]:
    hex_value = hex_value.lstrip("#")
    return (
        int(hex_value[0:2], 16),
        int(hex_value[2:4], 16),
        int(hex_value[4:6], 16),
        alpha,
    )


def pil_font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\timesbd.ttf" if bold else r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, max(1, int(size)))
    return ImageFont.load_default(size=max(1, int(size)))


def add_axes_pil(
    c: PILCanvas,
    area: PlotArea,
    xlabel: str,
    ylabel: str,
    title: str,
    scale: float,
    xticks: Iterable[float] | None = None,
    yticks: Iterable[float] | None = None,
) -> None:
    font7 = pil_font(7.8 * scale)
    font10 = pil_font(10.5 * scale)
    font_title = pil_font(11.8 * scale, bold=True)
    c.rect((area.x0, area.y0, area.x0 + area.width, area.y0 + area.height), outline=rgba("#222222"), width=int(0.8 * scale))
    xticks = [t for t in (list(xticks) if xticks is not None else nice_ticks(area.xmin, area.xmax)) if area.xmin <= t <= area.xmax]
    yticks = [t for t in (list(yticks) if yticks is not None else nice_ticks(area.ymin, area.ymax)) if area.ymin <= t <= area.ymax]
    for tick in xticks:
        x = area.x(tick)
        c.line((x, area.y0, x, area.y0 + area.height), fill=rgba("#D8D8D8", 180), width=int(0.35 * scale))
        c.line((x, area.y0, x, area.y0 - 4 * scale), fill=rgba("#222222"), width=int(0.6 * scale))
        c.text(x, area.y0 - 16 * scale, fmt_number(tick), font7, rgba("#222222"), anchor="middle")
    for tick in yticks:
        y = area.y(tick)
        c.line((area.x0, y, area.x0 + area.width, y), fill=rgba("#D8D8D8", 180), width=int(0.35 * scale))
        c.line((area.x0, y, area.x0 - 4 * scale, y), fill=rgba("#222222"), width=int(0.6 * scale))
        c.text(area.x0 - 8 * scale, y - 3 * scale, fmt_number(tick), font7, rgba("#222222"), anchor="end")
    c.text(area.x0 + area.width / 2, area.y0 - 36 * scale, xlabel, font10, rgba("#222222"), anchor="middle")
    c.rotated_text(area.x0 - 52 * scale, area.y0 + area.height / 2, ylabel, font10, rgba("#222222"), angle=90)
    c.text(area.x0 + area.width / 2, area.y0 + area.height + 18 * scale, title, font_title, rgba("#222222"), anchor="middle")


def save_png_from_builder(builder, basename: str, width_in: float, height_in: float) -> Path:
    width = int(width_in * 600)
    height = int(height_in * 600)
    image = builder(width, height)
    path = OUT_DIR / f"{basename}.png"
    image.save(path, dpi=(600, 600))
    return path


def plot_training_reward(training: pd.DataFrame, zoom: bool = False) -> list[Path]:
    x_min = 8.0 if zoom else 0.0
    x_max = 70.0
    y_min = -4500.0 if zoom else float(np.nanmin(training["episode_reward"]) * 1.05)
    y_max = 250.0
    x_ticks = [10, 20, 30, 40, 50, 60, 70] if zoom else [0, 10, 20, 30, 40, 50, 60, 70]
    y_ticks = [-4000, -3000, -2000, -1000, 0] if zoom else None
    title = (
        "Training reward trend, episode 8-70 zoomed view"
        if zoom
        else "Training reward under the initial reward function"
    )
    caption = (
        "Episode-axis zoom; lines are clipped at the y-axis limits, not reconnected after filtering."
        if zoom
        else "Single run per discovered algorithm; bold lines are 5-episode moving averages."
    )

    def draw_training_lines_reportlab(d: Drawing, area: PlotArea, scale: float) -> None:
        for algo in COLORS:
            subset = training[training["algorithm"] == algo].sort_values("episode")
            color = hex_color(COLORS[algo])
            raw_segments = clipped_plot_segments(subset["episode"], subset["episode_reward"], area)
            smooth_segments = clipped_plot_segments(subset["episode"], subset["reward_ma5"], area)
            for p0, p1 in raw_segments:
                d.add(Line(p0[0], p0[1], p1[0], p1[1], strokeColor=colors.Color(color.red, color.green, color.blue, alpha=0.22), strokeWidth=0.7 * scale))
            for p0, p1 in smooth_segments:
                d.add(Line(p0[0], p0[1], p1[0], p1[1], strokeColor=color, strokeWidth=1.7 * scale))

    def draw_training_lines_pil(c: PILCanvas, area: PlotArea, scale: float) -> None:
        for algo in COLORS:
            subset = training[training["algorithm"] == algo].sort_values("episode")
            color = COLORS[algo]
            raw_segments = clipped_plot_segments(subset["episode"], subset["episode_reward"], area)
            smooth_segments = clipped_plot_segments(subset["episode"], subset["reward_ma5"], area)
            for p0, p1 in raw_segments:
                c.line((p0[0], p0[1], p1[0], p1[1]), fill=rgba(color, 55), width=int(0.8 * scale))
            for p0, p1 in smooth_segments:
                c.line((p0[0], p0[1], p1[0], p1[1]), fill=rgba(color, 255), width=int(1.9 * scale))

    def build(width: float, height: float) -> Drawing:
        d = Drawing(width, height)
        scale = width / (7.2 * 72)
        margin_l, margin_r = 74 * scale, 24 * scale
        margin_b, margin_t = 66 * scale, 52 * scale
        area = PlotArea(
            margin_l,
            margin_b,
            width - margin_l - margin_r,
            height - margin_b - margin_t,
            x_min,
            x_max,
            y_min,
            y_max,
        )
        add_axes(
            d,
            area,
            "Episode",
            "Episode reward",
            title,
            xticks=x_ticks,
            yticks=y_ticks,
        )

        for ep in (10, 20):
            x = area.x(ep)
            d.add(Line(x, area.y0, x, area.y0 + area.height, strokeColor=GREY, strokeWidth=0.8 * scale, strokeDashArray=[4 * scale, 3 * scale]))
            text(d, x - 4 * scale, area.y0 + 6 * scale, f"{ep} ep", size=8 * scale, anchor="end", color=GREY)

        draw_training_lines_reportlab(d, area, scale)

        legend_x = area.x0 + area.width - 88 * scale
        legend_y = area.y0 + 18 * scale
        legend_gap = 13 * scale
        for idx, algo in enumerate(COLORS):
            color = hex_color(COLORS[algo])
            y = legend_y + (len(COLORS) - 1 - idx) * legend_gap
            d.add(Line(legend_x, y, legend_x + 18 * scale, y, strokeColor=color, strokeWidth=1.8 * scale))
            text(d, legend_x + 24 * scale, y - 3 * scale, algo, size=8.5 * scale)

        text(d, area.x0, 18 * scale, caption, size=8 * scale)
        return d

    basename = "fig1b_training_reward_curve_zoom" if zoom else "fig1_training_reward_curve"
    def build_png(width: int, height: int) -> Image.Image:
        c = PILCanvas(width, height)
        scale = width / (7.2 * 72)
        margin_l, margin_r = 74 * scale, 24 * scale
        margin_b, margin_t = 66 * scale, 52 * scale
        area = PlotArea(
            margin_l,
            margin_b,
            width - margin_l - margin_r,
            height - margin_b - margin_t,
            x_min,
            x_max,
            y_min,
            y_max,
        )
        add_axes_pil(
            c,
            area,
            "Episode",
            "Episode reward",
            title,
            scale,
            xticks=x_ticks,
            yticks=y_ticks,
        )

        for ep in (10, 20):
            x = area.x(ep)
            c.line((x, area.y0, x, area.y0 + area.height), fill=rgba("#666666", 210), width=int(0.8 * scale), dash=True)
            c.text(x - 4 * scale, area.y0 + 6 * scale, f"{ep} ep", pil_font(8 * scale), rgba("#666666"), anchor="end")

        draw_training_lines_pil(c, area, scale)

        legend_x = area.x0 + area.width - 88 * scale
        legend_y = area.y0 + 18 * scale
        legend_gap = 13 * scale
        for idx, algo in enumerate(COLORS):
            y = legend_y + (len(COLORS) - 1 - idx) * legend_gap
            c.line((legend_x, y, legend_x + 18 * scale, y), fill=rgba(COLORS[algo]), width=int(1.9 * scale))
            c.text(legend_x + 24 * scale, y - 3 * scale, algo, pil_font(8.5 * scale), rgba("#222222"))

        c.text(area.x0, 18 * scale, caption, pil_font(8 * scale), rgba("#222222"))
        return c.image

    outputs = save_drawing(build, basename, 7.2, 4.6)
    outputs.append(save_png_from_builder(build_png, basename, 7.2, 4.6))
    return outputs


def final_rows(eval_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algo in COLORS:
        subset = eval_df[eval_df["algorithm"] == algo].copy()
        finals = subset[subset["candidate_type"] == "final"]
        if finals.empty:
            finals = subset.sort_values("candidate_episode").tail(1)
        rows.append(finals.iloc[0])
    return pd.DataFrame(rows)


def plot_final_kpis(finals: pd.DataFrame) -> list[Path]:
    metrics = [
        ("tou_total_cost", "TOU total cost"),
        ("total_energy_kWh", "Total energy (kWh)"),
        ("super_peak_energy_kWh", "Super-peak energy (kWh)"),
        ("occupied_violation_hours", "Occupied violation hours"),
    ]

    def build(width: float, height: float) -> Drawing:
        d = Drawing(width, height)
        scale = width / (7.4 * 72)
        text(d, width / 2, height - 22 * scale, "Final-model evaluation KPIs under the initial reward function", size=12 * scale, anchor="middle", font="Times-Bold")
        algorithms = list(COLORS)
        final_by_algo = finals.set_index("algorithm").loc[algorithms]
        panel_w = (width - 90 * scale) / 2
        panel_h = (height - 94 * scale) / 2
        starts = [
            (58 * scale, height - 52 * scale - panel_h),
            (74 * scale + panel_w, height - 52 * scale - panel_h),
            (58 * scale, 48 * scale),
            (74 * scale + panel_w, 48 * scale),
        ]
        for idx, ((metric, title), (x0, y0)) in enumerate(zip(metrics, starts)):
            values = final_by_algo[metric].astype(float).to_numpy()
            ymax = max(values) * 1.18
            area = PlotArea(x0, y0, panel_w - 18 * scale, panel_h - 28 * scale, -0.5, len(algorithms) - 0.5, 0, ymax)
            d.add(Rect(area.x0, area.y0, area.width, area.height, fillColor=None, strokeColor=BLACK, strokeWidth=0.7 * scale))
            for tick in nice_ticks(0, ymax, 4):
                y = area.y(tick)
                d.add(Line(area.x0, y, area.x0 + area.width, y, strokeColor=LIGHT_GREY, strokeWidth=0.3 * scale))
                text(d, area.x0 - 5 * scale, y - 2.5 * scale, fmt_number(tick), size=7 * scale, anchor="end")
            bar_w = area.width / len(algorithms) * 0.65
            for i, algo in enumerate(algorithms):
                x_center = area.x(i)
                value = values[i]
                bar_h = area.y(value) - area.y0
                d.add(Rect(x_center - bar_w / 2, area.y0, bar_w, bar_h, fillColor=hex_color(COLORS[algo]), strokeColor=BLACK, strokeWidth=0.35 * scale))
                if idx >= 2:
                    text(d, x_center, area.y0 - 13 * scale, algo, size=7 * scale, anchor="middle")
                text(d, x_center, area.y(value) + 4 * scale, fmt_number(value), size=6.5 * scale, anchor="middle")
            text(d, area.x0 + area.width / 2, area.y0 + area.height + 10 * scale, title, size=9.5 * scale, anchor="middle", font="Times-Bold")
            text(d, area.x0 + 4 * scale, area.y0 + area.height - 12 * scale, f"({chr(ord('a') + idx)})", size=9 * scale, font="Times-Bold")
        text(d, 12 * scale, 16 * scale, "Lower values are better for all four KPIs.", size=8 * scale)
        return d

    def build_png(width: int, height: int) -> Image.Image:
        c = PILCanvas(width, height)
        scale = width / (7.4 * 72)
        c.text(width / 2, height - 22 * scale, "Final-model evaluation KPIs under the initial reward function", pil_font(12 * scale, bold=True), rgba("#222222"), anchor="middle")
        algorithms = list(COLORS)
        final_by_algo = finals.set_index("algorithm").loc[algorithms]
        panel_w = (width - 90 * scale) / 2
        panel_h = (height - 94 * scale) / 2
        starts = [
            (58 * scale, height - 52 * scale - panel_h),
            (74 * scale + panel_w, height - 52 * scale - panel_h),
            (58 * scale, 48 * scale),
            (74 * scale + panel_w, 48 * scale),
        ]
        for idx, ((metric, title), (x0, y0)) in enumerate(zip(metrics, starts)):
            values = final_by_algo[metric].astype(float).to_numpy()
            ymax = max(values) * 1.18
            area = PlotArea(x0, y0, panel_w - 18 * scale, panel_h - 28 * scale, -0.5, len(algorithms) - 0.5, 0, ymax)
            c.rect((area.x0, area.y0, area.x0 + area.width, area.y0 + area.height), outline=rgba("#222222"), width=int(0.7 * scale))
            for tick in nice_ticks(0, ymax, 4):
                y = area.y(tick)
                c.line((area.x0, y, area.x0 + area.width, y), fill=rgba("#D8D8D8", 180), width=int(0.35 * scale))
                c.text(area.x0 - 5 * scale, y - 2.5 * scale, fmt_number(tick), pil_font(7 * scale), rgba("#222222"), anchor="end")
            bar_w = area.width / len(algorithms) * 0.65
            for i, algo in enumerate(algorithms):
                x_center = area.x(i)
                value = values[i]
                bar_h = area.y(value) - area.y0
                c.rect((x_center - bar_w / 2, area.y0, x_center + bar_w / 2, area.y0 + bar_h), outline=rgba("#222222"), fill=rgba(COLORS[algo]), width=int(0.35 * scale))
                if idx >= 2:
                    c.text(x_center, area.y0 - 13 * scale, algo, pil_font(7 * scale), rgba("#222222"), anchor="middle")
                c.text(x_center, area.y(value) + 4 * scale, fmt_number(value), pil_font(6.5 * scale), rgba("#222222"), anchor="middle")
            c.text(area.x0 + area.width / 2, area.y0 + area.height + 10 * scale, title, pil_font(9.5 * scale, bold=True), rgba("#222222"), anchor="middle")
            c.text(area.x0 + 4 * scale, area.y0 + area.height - 12 * scale, f"({chr(ord('a') + idx)})", pil_font(9 * scale, bold=True), rgba("#222222"))
        c.text(12 * scale, 16 * scale, "Lower values are better for all four KPIs.", pil_font(8 * scale), rgba("#222222"))
        return c.image

    outputs = save_drawing(build, "fig2_final_evaluation_kpi_comparison", 7.4, 5.4)
    outputs.append(save_png_from_builder(build_png, "fig2_final_evaluation_kpi_comparison", 7.4, 5.4))
    return outputs


def plot_cost_comfort_tradeoff(eval_df: pd.DataFrame) -> list[Path]:
    def build(width: float, height: float) -> Drawing:
        d = Drawing(width, height)
        scale = width / (7.0 * 72)
        xmin = float(eval_df["tou_total_cost"].min() * 0.96)
        xmax = float(eval_df["tou_total_cost"].max() * 1.04)
        ymin = 0.0
        ymax = float(eval_df["occupied_violation_hours"].max() * 1.16)
        area = PlotArea(74 * scale, 66 * scale, width - 98 * scale, height - 118 * scale, xmin, xmax, ymin, ymax)
        add_axes(
            d,
            area,
            "TOU total cost",
            "Occupied violation hours",
            "Cost-comfort trade-off across checkpoint candidates",
        )

        offsets = {"TD3": (7, 7), "DDPG": (7, -10), "PPO": (7, -10), "SAC": (7, 7)}
        for algo in COLORS:
            subset = eval_df[eval_df["algorithm"] == algo].copy()
            color = hex_color(COLORS[algo])
            for _, row in subset.iterrows():
                d.add(Circle(area.x(row["tou_total_cost"]), area.y(row["occupied_violation_hours"]), 3.1 * scale, fillColor=colors.Color(color.red, color.green, color.blue, alpha=0.45), strokeColor=WHITE, strokeWidth=0.35 * scale))

            final = subset[subset["candidate_type"] == "final"]
            if final.empty:
                final = subset.sort_values("candidate_episode").tail(1)
            final_row = final.iloc[0]
            cx = area.x(final_row["tou_total_cost"])
            cy = area.y(final_row["occupied_violation_hours"])
            star = RLPath()
            radius_outer, radius_inner = 7.5 * scale, 3.2 * scale
            for i in range(10):
                angle = math.pi / 2 + i * math.pi / 5
                radius = radius_outer if i % 2 == 0 else radius_inner
                x = cx + math.cos(angle) * radius
                y = cy + math.sin(angle) * radius
                if i == 0:
                    star.moveTo(x, y)
                else:
                    star.lineTo(x, y)
            star.closePath()
            star.fillColor = color
            star.strokeColor = BLACK
            star.strokeWidth = 0.5 * scale
            d.add(star)

            dx, dy = offsets.get(algo, (7, 7))
            text(d, cx + dx * scale, cy + dy * scale, f"{algo} final", size=7.5 * scale, color=color)

            best = subset.sort_values("tou_total_cost").iloc[0]
            bx = area.x(best["tou_total_cost"])
            by = area.y(best["occupied_violation_hours"])
            diamond = RLPath()
            r = 5.2 * scale
            diamond.moveTo(bx, by + r)
            diamond.lineTo(bx + r, by)
            diamond.lineTo(bx, by - r)
            diamond.lineTo(bx - r, by)
            diamond.closePath()
            diamond.fillColor = None
            diamond.strokeColor = color
            diamond.strokeWidth = 1.1 * scale
            d.add(diamond)

        legend_x = area.x0 + area.width - 90 * scale
        legend_y = area.y0 + area.height - 14 * scale
        for idx, algo in enumerate(COLORS):
            y = legend_y - idx * 13 * scale
            d.add(Circle(legend_x, y, 3.2 * scale, fillColor=hex_color(COLORS[algo]), strokeColor=WHITE, strokeWidth=0.3 * scale))
            text(d, legend_x + 10 * scale, y - 3 * scale, algo, size=8 * scale)
        text(d, area.x0, 18 * scale, "Circles: candidates; stars: final models; hollow diamonds: lowest-cost candidates.", size=8 * scale)
        return d

    def build_png(width: int, height: int) -> Image.Image:
        c = PILCanvas(width, height)
        scale = width / (7.0 * 72)
        xmin = float(eval_df["tou_total_cost"].min() * 0.96)
        xmax = float(eval_df["tou_total_cost"].max() * 1.04)
        ymin = 0.0
        ymax = float(eval_df["occupied_violation_hours"].max() * 1.16)
        area = PlotArea(74 * scale, 66 * scale, width - 98 * scale, height - 118 * scale, xmin, xmax, ymin, ymax)
        add_axes_pil(
            c,
            area,
            "TOU total cost",
            "Occupied violation hours",
            "Cost-comfort trade-off across checkpoint candidates",
            scale,
        )

        offsets = {"TD3": (7, 7), "DDPG": (7, -10), "PPO": (7, -10), "SAC": (7, 7)}
        for algo in COLORS:
            subset = eval_df[eval_df["algorithm"] == algo].copy()
            for _, row in subset.iterrows():
                c.circle(area.x(row["tou_total_cost"]), area.y(row["occupied_violation_hours"]), 3.1 * scale, outline=rgba("#FFFFFF"), fill=rgba(COLORS[algo], 120), width=int(0.35 * scale))

            final = subset[subset["candidate_type"] == "final"]
            if final.empty:
                final = subset.sort_values("candidate_episode").tail(1)
            final_row = final.iloc[0]
            cx = area.x(final_row["tou_total_cost"])
            cy = area.y(final_row["occupied_violation_hours"])
            outer, inner = 7.5 * scale, 3.2 * scale
            star_points = []
            for i in range(10):
                angle = math.pi / 2 + i * math.pi / 5
                radius = outer if i % 2 == 0 else inner
                star_points.append((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius))
            c.polygon(star_points, outline=rgba("#222222"), fill=rgba(COLORS[algo]), width=int(0.5 * scale))
            dx, dy = offsets.get(algo, (7, 7))
            c.text(cx + dx * scale, cy + dy * scale, f"{algo} final", pil_font(7.5 * scale), rgba(COLORS[algo]))

            best = subset.sort_values("tou_total_cost").iloc[0]
            bx = area.x(best["tou_total_cost"])
            by = area.y(best["occupied_violation_hours"])
            r = 5.2 * scale
            c.polygon([(bx, by + r), (bx + r, by), (bx, by - r), (bx - r, by)], outline=rgba(COLORS[algo]), fill=None, width=int(1.1 * scale))

        legend_x = area.x0 + area.width - 90 * scale
        legend_y = area.y0 + area.height - 14 * scale
        for idx, algo in enumerate(COLORS):
            y = legend_y - idx * 13 * scale
            c.circle(legend_x, y, 3.2 * scale, outline=rgba("#FFFFFF"), fill=rgba(COLORS[algo]), width=int(0.3 * scale))
            c.text(legend_x + 10 * scale, y - 3 * scale, algo, pil_font(8 * scale), rgba("#222222"))
        c.text(area.x0, 18 * scale, "Circles: candidates; stars: final models; hollow diamonds: lowest-cost candidates.", pil_font(8 * scale), rgba("#222222"))
        return c.image

    outputs = save_drawing(build, "fig3_cost_comfort_tradeoff", 7.0, 4.8)
    outputs.append(save_png_from_builder(build_png, "fig3_cost_comfort_tradeoff", 7.0, 4.8))
    return outputs


def export_used_data(training: pd.DataFrame, eval_df: pd.DataFrame, finals: pd.DataFrame) -> None:
    training_export = training.copy()
    eval_export = eval_df.copy()

    for col in sorted(set(eval_export.columns).difference(training_export.columns)):
        training_export[col] = np.nan
    for col in sorted(set(training_export.columns).difference(eval_export.columns)):
        eval_export[col] = np.nan

    ordered_columns = sorted(training_export.columns)
    combined = pd.concat(
        [training_export[ordered_columns], eval_export[ordered_columns]],
        ignore_index=True,
    )
    combined.to_csv(OUT_DIR / "plot_data_used.csv", index=False, encoding="utf-8-sig")
    finals.to_csv(OUT_DIR / "final_kpi_table.csv", index=False, encoding="utf-8-sig")
    eval_df.to_csv(OUT_DIR / "eval_candidates_used.csv", index=False, encoding="utf-8-sig")


def verify_outputs(paths: list[Path]) -> None:
    missing_or_empty = [p for p in paths if not p.exists() or p.stat().st_size == 0]
    if missing_or_empty:
        raise RuntimeError(f"Empty or missing output files: {missing_or_empty}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    eval_df = load_eval_data()
    finals = final_rows(eval_df)
    export_used_data(training, eval_df, finals)

    outputs: list[Path] = []
    outputs += plot_training_reward(training, zoom=False)
    outputs += plot_training_reward(training, zoom=True)
    outputs += plot_final_kpis(finals)
    outputs += plot_cost_comfort_tradeoff(eval_df)
    outputs += [
        OUT_DIR / "plot_data_used.csv",
        OUT_DIR / "final_kpi_table.csv",
        OUT_DIR / "eval_candidates_used.csv",
    ]
    verify_outputs(outputs)

    print("Generated paper figures:")
    for path in outputs:
        print(path)

    print("\nFinal KPI audit:")
    print(
        finals[
            [
                "algorithm",
                "model_name",
                "tou_total_cost",
                "total_energy_kWh",
                "super_peak_energy_kWh",
                "occupied_violation_hours",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
