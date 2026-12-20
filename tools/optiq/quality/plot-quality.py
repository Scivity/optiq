#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ivan K
# SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
# See the repository LICENSING.md for mathematical and third-party material.

"""Render optiq-quality summary logs as a comparison image (no model required)."""

import argparse
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
import re
import tempfile

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PAIR = rf"({NUMBER})\s*±\s*({NUMBER})"
MAIN_ROW = re.compile(
    rf"^(\S+)\s+(OptiQ\s*\(\d+\)|stock)\s+({NUMBER})\s+({NUMBER})\s+"
    + r"\s+".join([PAIR] * 5) + r"\s*$"
)
TOKEN_ROW = re.compile(
    rf"^(\S+)\s+(\d+)\s*/\s*(\d+)\s*\(({NUMBER})\s*%\)\s+"
    rf"(\d+)\s*/\s*(\d+)\s+{PAIR}\s+({NUMBER})\s*$"
)
OVERLAP_ROW = re.compile(rf"^(\S+)\s+{PAIR}\s+{PAIR}\s+{PAIR}\s+{PAIR}\s*$")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
METRICS = ("tv", "cvar10", "cvar1", "ldd", "same")


@dataclass
class Model:
    name: str
    quantizer: str
    positions: int
    gib: float | None = None
    bpw: float | None = None
    values: dict = field(default_factory=dict)
    flips: int | None = None
    hard: int | None = None
    hard_n: int | None = None
    dp_worst: float | None = None
    reference_bytes: int | None = None
    reference_parameters: int | None = None
    preserved: int | None = None
    sequences: int | None = None


def quant_label(model):
    name = re.sub(r"\.gguf$", "", model.name, flags=re.IGNORECASE)
    name = re.sub(r"-\d{5}-of-\d{5}$", "", name)
    optiq = re.search(r"(?:^|[-_.])optiq(?=$|[-_.])", name, re.IGNORECASE)
    if optiq:
        # Keep named OptiQ variants (lean, hi36, mixed, ...) as well as AD provenance.
        label = name[optiq.end():].lstrip("-_.")
        if label:
            before = name[:optiq.start()]
            if re.search(r"(?:^|-)AD$", before, re.IGNORECASE) and not label.upper().startswith("AD-"):
                label = "AD-" + label
            return "OptiQ-" + label
    format_name = re.search(r"(?:^|[-.])((?:AD-)?(?:IQ|Q)\d+(?:_[a-z0-9]+)*(?:[-.].*)?)$",
                            name, re.IGNORECASE)
    label = format_name[1] if format_name else name
    return "OptiQ-" + label if model.quantizer.startswith("OptiQ") else label


def model_title(models):
    names = []
    for model in models:
        name = re.sub(r"\.gguf$", "", model.name, flags=re.IGNORECASE)
        name = re.sub(r"-\d{5}-of-\d{5}$", "", name)
        suffix = re.search(r"[-.](?:OptiQ|AD|IQ\d+|Q\d+|BF16|F16|F32)(?=$|[-_.])", name, re.IGNORECASE)
        if suffix:
            name = name[:suffix.start()]
        if name and name not in names:
            names.append(name)
    return " / ".join(names)


def stock_counterparts(models):
    # Different bit widths are independent candidates against BF16, not baselines
    # for one another. Only compare an OptiQ quant with the same stock format.
    def format_key(model):
        match = re.search(r"(?:^|-)((?:AD-)?(?:IQ|Q)\d+(?:_[a-z0-9]+)*)", quant_label(model), re.IGNORECASE)
        return match[1].lower() if match else None

    keys = [format_key(model) for model in models]
    return [next((j for j, other in enumerate(models)
                  if other.quantizer == "stock" and keys[i] is not None and keys[j] == keys[i]), None)
            if model.quantizer.startswith("OptiQ") else None for i, model in enumerate(models)]


def rank_models(models):
    def bit_width(model):
        if model.bpw is not None:
            return model.bpw
        match = re.search(r"(?:IQ|Q)(\d+)", quant_label(model), re.IGNORECASE)
        return float(match[1]) if match else -1.0

    return sorted(models, key=bit_width, reverse=True)


def parse_log(path):
    """Accept both the multi-model tables and the detailed single-model output."""
    models = []
    active = None
    positions = None
    reference_sizes = set()
    preserved = {}
    overlap_table = False
    text = ANSI.sub("", Path(path).read_text(encoding="utf-8", errors="replace"))
    for line in text.splitlines():
        line = line.strip()
        kept = re.fullmatch(r"preserved continuations: (\S+) (\d+) / (\d+)", line)
        if kept:
            count, total = int(kept[2]), int(kept[3])
            if total <= 0 or count > total:
                raise ValueError(f"{path}: invalid preserved continuation count")
            if kept[1] in preserved and preserved[kept[1]] != (count, total):
                raise ValueError(f"{path}: conflicting preserved continuation counts")
            preserved[kept[1]] = (count, total)
            continue
        size = re.fullmatch(r"reference size: (\d+) bytes, (\d+) parameters", line)
        if size:
            pair = tuple(map(int, size.groups()))
            if min(pair) <= 0:
                raise ValueError(f"{path}: invalid reference size")
            reference_sizes.add(pair)
            continue
        header = re.match(r"====== optiq-quality: (\d+) positions per model,", line)
        if header:
            positions = int(header[1])
            active = None
            continue
        if line.startswith("====== optiq-quality: TV as the geometric mean"):
            overlap_table = True
            continue
        if line.startswith("====== optiq-quality: flipped tokens"):
            overlap_table = False
        overlap = OVERLAP_ROW.fullmatch(line) if overlap_table else None
        if overlap:
            g = overlap.groups()
            candidates = [m for m in models if m.name == g[0]]
            if not candidates:
                raise ValueError(f"{path}: overlap row without a model summary: {g[0]}")
            for i, key in enumerate(("tvx", "c10x", "c1x", "answer")):
                candidates[-1].values[key] = float(g[1 + i * 2])
            continue
        detail = re.match(
            r"====== optiq-quality: (\S+) against \d+ sequences, up to \d+ positions each(?: \([^)]*\))? = (\d+) positions,", line
        )
        if detail:
            active = Model(detail[1], "unknown", int(detail[2]))
            models.append(active)
            continue
        row = MAIN_ROW.fullmatch(line)
        if row:
            if positions is None:
                raise ValueError(f"{path}: summary row without a position count")
            g = row.groups()
            model = Model(g[0], g[1], positions, float(g[2]), float(g[3]))
            for i, key in enumerate(METRICS):
                model.values[key] = float(g[4 + i * 2])
            models.append(model)
            continue
        token = TOKEN_ROW.fullmatch(line)
        if token:
            g = token.groups()
            candidates = [m for m in models if m.name == g[0]]
            if not candidates:
                raise ValueError(f"{path}: token row without a model summary: {g[0]}")
            model = candidates[-1]
            if model.positions != int(g[2]):
                raise ValueError(f"{path}: inconsistent position counts for {model.name}")
            model.flips, model.hard, model.hard_n = int(g[1]), int(g[4]), int(g[5])
            model.values["dp"], model.dp_worst = float(g[6]), float(g[8])
            continue
        if active is None:
            continue
        if line.startswith("Quantizer"):
            active.quantizer = "OptiQ" if "OptiQ (version" in line else "stock"
        for label, key in (
            (r"Mean\s+TV", "tv"), (r"CVaR 10% TV", "cvar10"),
            (r"CVaR 1% TV", "cvar1"), (r"Geomean LDD", "ldd"),
            (r"TV [x×]", "tvx"), (r"CVaR 10% TV [x×]", "c10x"), (r"CVaR 1% TV [x×]", "c1x"), (r"Answer nats", "answer"),
            (r"Same top token", "same"), (r"Mean\s+\|Δp\|", "dp"),
        ):
            match = re.match(rf"{label}\s*:\s*{PAIR}", line)
            if match:
                active.values[key] = float(match[1])
        match = re.match(r"Flipped tokens:\s*(\d+) of (\d+)", line)
        if match:
            if int(match[2]) != active.positions:
                raise ValueError(f"{path}: inconsistent position counts for {active.name}")
            active.flips = int(match[1])
        match = re.match(r"with a reference margin of 1 nat or more:\s*(\d+) of (\d+)", line)
        if match:
            active.hard, active.hard_n = map(int, match.groups())
        match = re.match(rf"CVaR 1% Δp\s*:\s*({NUMBER})", line)
        if match:
            active.dp_worst = float(match[1])
    if not models:
        raise ValueError(f"{path}: no optiq-quality summaries found (the run may still be in progress)")
    if len(reference_sizes) > 1:
        raise ValueError(f"{path}: conflicting reference sizes")
    for model in models:
        if model.name in preserved:
            model.preserved, model.sequences = preserved[model.name]
            model.values["preserved"] = 100 * model.preserved / model.sequences
        if "answer" in model.values:
            model.values["onpath"] = math.exp(-model.values["answer"])
        if model.hard is not None and model.hard_n:
            model.values["hard"] = 100 * model.hard / model.hard_n
        if reference_sizes:
            model.reference_bytes, model.reference_parameters = next(iter(reference_sizes))
        if not all(key in model.values for key in METRICS):
            raise ValueError(f"{path}: incomplete summary for {model.name}")
        if not all(math.isfinite(x) for x in model.values.values()):
            raise ValueError(f"{path}: non-finite metrics for {model.name}")
    return models


def theme_from_logo(path):
    import numpy as np
    from PIL import Image

    logo = Image.open(path).convert("RGB")
    pixels = np.asarray(logo)
    colors, counts = np.unique(pixels.reshape(-1, 3), axis=0, return_counts=True)
    background = colors[counts.argmax()]
    chroma = pixels.max(axis=2).astype(int) - pixels.min(axis=2).astype(int)
    mask = (chroma > 90) & (pixels.max(axis=2) > 130)
    yy, xx = np.where(mask)
    if not len(xx):
        raise ValueError(f"{path}: no saturated logo colors found")
    stops = []
    for x in np.quantile(xx, [0.04, 0.5, 0.96]):
        strip = pixels[mask & (abs(np.indices(mask.shape)[1] - x) < 8)]
        stops.append(np.median(strip, axis=0) / 255)
    crop = logo.crop((int(xx.min()) - 8, int(yy.min()) - 8, int(xx.max()) + 9, int(yy.max()) + 9))
    return background / 255, stops, crop


def render(models, output):
    models = rank_models(models)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import PathPatch
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    logo_path = Path(__file__).resolve().parents[3] / "img/logo.png"
    if not logo_path.is_file():
        logo_path = Path(__file__).with_name("logo.png")  # installed beside this script
    background, stops, logo = theme_from_logo(logo_path)
    palette = LinearSegmentedColormap.from_list("optiq", stops)
    colors = [palette(x) for x in np.linspace(0, 1, max(2, len(models)))][:len(models)]
    text_colors = ["#ce8bff" if color[2] > color[0] and color[2] > color[1] else color for color in colors]
    white, muted, border = "#eef0f6", "#9da5b6", "#515967"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": white,
                         "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": white})
    fig_w = 12.0          # inches; the image is shown scaled down, so the narrower it is drawn the larger its letters are
    n = len(models)
    quant_names = [quant_label(model) for model in models]
    counterpart = stock_counterparts(models)
    # All vertical dimensions are inches: one inset and one gutter for every card.
    inset, gutter = 0.22, 0.20
    header_top, header_content_h = 0.38, 0.64
    header_h = 2 * inset + header_content_h
    legend_row_h, table_row_h = 0.46, 0.48
    legend_h = 2 * inset + n * legend_row_h
    legend_top = header_top + header_h + gutter
    plot_h = max(1.05, 0.46 * n)
    chart_heading_h, tick_h = 0.78, 0.30
    chart_h = 2 * inset + chart_heading_h + plot_h + tick_h
    top = legend_top + legend_h + gutter
    table_top = top + 3 * (chart_h + gutter)
    table_h = 2 * inset + 0.60 + (n + 1) * table_row_h
    footer_top = table_top + table_h + gutter
    height = footer_top + 0.60
    left, right = 0.034, 0.966
    width = right - left
    gap, padding = gutter / fig_w, inset / fig_w
    column_width = (width - gap) / 2
    content_left, content_right = left + padding, right - padding
    fig = plt.figure(figsize=(fig_w, height), facecolor=background)

    def text(x, y, value, **kwargs):
        return fig.text(x, 1 - y / height, value, **kwargs)

    def bezier_rectangle(x, y, w, h, rx, ry=None):
        # Three cubic Bezier segments per corner: P0..P3, P3..P6, P6..P9.
        corner = (
            (1.52866498, 0.0),
            (1.08849296, 0.0),
            (0.86840694, 0.0),
            (0.63149379, 0.07491139),
            (0.37282383, 0.16905956),
            (0.16905956, 0.37282383),
            (0.07491139, 0.63149379),
            (0.0, 0.86840694),
            (0.0, 1.08849296),
            (0.0, 1.52866498),
        )
        ry = rx if ry is None else ry
        extent = corner[0][0]
        scale = min(1.0, w / (2 * extent * rx), h / (2 * extent * ry))
        rx, ry = rx * scale, ry * scale
        vertices = [(x + extent * rx, y)]
        codes = [PlotPath.MOVETO]
        for transform in (
            lambda px, py: (x + w - px * rx, y + py * ry),
            lambda px, py: (x + w - py * rx, y + h - px * ry),
            lambda px, py: (x + px * rx, y + h - py * ry),
            lambda px, py: (x + py * rx, y + px * ry),
        ):
            vertices.append(transform(*corner[0]))
            codes.append(PlotPath.LINETO)
            vertices.extend(transform(px, py) for px, py in corner[1:])
            codes.extend([PlotPath.CURVE4] * 9)
        vertices.append(vertices[0])
        codes.append(PlotPath.CLOSEPOLY)
        return PlotPath(vertices, codes)

    def block(x, y, width, block_height, radius=0.26, linewidth=0.9):
        path = bezier_rectangle(fig_w * x, height - y - block_height, fig_w * width, block_height, radius)
        fig.add_artist(PathPatch(path, transform=fig.dpi_scale_trans,
                                facecolor="none", edgecolor=border, linewidth=linewidth, zorder=-0.5))

    def metric_box(x, y, w, h, mutation_size):
        pad = 0.15 * mutation_size
        return bezier_rectangle(x - pad, y - pad, w + 2 * pad, h + 2 * pad, 0.22 * mutation_size)

    block(0.012, 0.19, 0.976, height - 0.38, radius=0.40, linewidth=1.2)
    block(left, header_top, width, header_h)
    block(left, legend_top, width, legend_h)

    # Reuse the actual logo, cropped to its lettering, on its original background.
    logo_h = header_content_h
    ax_logo = fig.add_axes([content_left, 1 - (header_top + inset + logo_h) / height, 0.12, logo_h / height])
    ax_logo.imshow(logo)
    ax_logo.axis("off")
    model_heading = text(0.19, header_top + inset + header_content_h / 2, model_title(models),
                 fontsize=28, weight="bold", va="center")
    for i, model in enumerate(models):
        y = legend_top + inset + (i + 0.5) * legend_row_h
        text(content_left, y, "●", color=colors[i], fontsize=14, va="center")
        text(content_left + 0.034, y, f"{i + 1:02d}  {model.name}", fontsize=13, va="center")
        text(content_right, y, quant_names[i], fontsize=13, color=text_colors[i], ha="right", va="center")

    panels = [
        ("preserved", "Preserved continuations", "% of the answers · no flip at BF16 margin ≥ 1 · ↑ better"),
        ("onpath", "Answers that stay on the BF16 path", "per {unit} answers, from first token to last · ↑ better"),
        ("cvar10", "CVaR 10% TV", "% · worst tenth of the positions · ↓ better"),
        ("cvar1", "CVaR 1% TV", "% · worst hundredth of the positions · ↓ better"),
        ("ldd", "Geomean LDD", "× · move over the room to a decision boundary · ↓ better"),
        ("hard", "Confident flips", "% · flipped at BF16 margin ≥ 1 · ↓ better"),
    ]
    for index, (key, title, unit) in enumerate(panels):
        row, col = divmod(index, 2)
        column_left = left + col * (column_width + gap)
        x = column_left + padding
        panel_top = top + row * (chart_h + gutter)
        block(column_left, panel_top, column_width, chart_h)
        text(x, panel_top + inset + 0.13, title, fontsize=16, weight="bold", va="center")
        per, per_name = 1.0, ""
        if key == "onpath" and all(key in m.values for m in models):
            # the chance of a whole answer is tiny: it is counted per a million, a billion, ... answers, the first that makes the best one 1 or more
            best = max(m.values[key] for m in models)
            per, per_name = next(((f, n_) for f, n_ in ((1e3, "thousand"), (1e6, "million"), (1e9, "billion"), (1e12, "trillion"), (1e15, "quadrillion"))
                                  if best * f >= 1), (1e18, "quintillion"))
            unit = unit.format(unit=per_name)
        text(x, panel_top + inset + 0.50, unit, fontsize=11.5, color=muted, va="center")
        ax = fig.add_axes([x + 0.016, 1 - (panel_top + inset + chart_heading_h + plot_h) / height,
                           column_width - 2 * padding - 0.03,
                           plot_h / height], facecolor=background)
        if not all(key in m.values for m in models):
            ax.text(0.5, 0.5, "Not reported in this log", color=muted, ha="center", va="center")
            ax.axis("off")
            continue
        # A bar is the number written next to it, from 0, on a linear axis; the bracket is the change of that same number
        values = np.array([m.values[key] for m in models]) * per
        labels = []
        for i, value in enumerate(values):
            if key == "onpath":
                label = f"{value:.3g}"
            else:
                label = f"{value:.2f}" + (" ×" if key == "ldd" else " %")
            if key == "preserved":
                label += f" · {models[i].preserved}/{models[i].sequences}"
            if counterpart[i] is not None:
                base = values[counterpart[i]]
                if key in ("preserved", "onpath"):      # what is better when it is higher is compared as a ratio
                    label += f"  [{value / base:.2f}×{' likelier' if key == 'onpath' else ''}]" if base > 0 else "  [ratio n/a]"
                else:
                    label += f"   [{100 * (value / base - 1):+.2f}%]" if base != 0 else "   [Δ n/a]"
            labels.append(label)
        drawn = values
        bars = ax.barh(range(n), drawn, height=0.48, color=colors, zorder=3)
        ax.set_yticks(range(n), [f"{i + 1:02d}" for i in range(n)])
        ax.invert_yaxis()
        end = float(max(drawn))
        scale_end = end if end > 0 else 1.0
        # Reserve the measured label width so every value fits after its bar.
        renderer = fig.canvas.get_renderer()
        font = FontProperties(family="DejaVu Sans", size=12, weight="medium")
        label_width = max(renderer.get_text_width_height_descent(label, font, False)[0] for label in labels)
        axis_width = fig_w * ax.get_position().width * fig.dpi
        reserved = min(0.75, (label_width + 16 * fig.dpi / 72) / axis_width)
        limit = scale_end / (1 - reserved)
        ax.set_xlim(0, limit)
        ticks = [tick for tick in MaxNLocator(nbins=5).tick_values(0, scale_end) if 0 <= tick <= scale_end]
        ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        # Clip only the bar faces, preserving their exact endpoints.
        bounds = ax.get_position()
        rx = 0.085 * limit / (fig_w * bounds.width)
        ry = 0.085 * abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / (height * bounds.height)
        for bar in bars:
            path = bezier_rectangle(bar.get_x(), bar.get_y(), bar.get_width(), bar.get_height(), rx, ry)
            bar.set_clip_path(path, ax.transData)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=border, alpha=0.3, linewidth=0.6)
        ax.tick_params(length=0, labelsize=11, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, (value, label) in enumerate(zip(drawn, labels)):
            ax.annotate(label, (value, i), xytext=(6, 0), textcoords="offset points", color=white,
                    fontsize=12, va="center", weight="medium",
                    bbox={"boxstyle": metric_box, "facecolor": background, "alpha": 0.83, "edgecolor": "none"})

    block(left, table_top, width, table_h)
    text(content_left, table_top + inset + 0.10, "SIZE & TOKEN CHANGES vs BF16", fontsize=13,
         weight="bold", color=muted, va="center")
    columns = [(content_left, "QUANT"), (0.28, "GiB"), (0.345, "bpw"), (0.41, "FLIPPED / ALL"),
               (0.55, "FLIPPED / MARGIN ≥ 1"), (0.72, "PRESERVED"), (content_right, "WORST 1% LOST p")]
    table_rows = [[]]
    for x, label in columns:
        table_rows[0].append(text(x, table_top + inset + 0.42, label, fontsize=10, color=muted,
                                 va="center", ha="right" if x == content_right else "left"))
    hard_counts = {model.hard_n for model in models if model.hard_n is not None}
    reference_sizes = {(model.reference_bytes, model.reference_parameters) for model in models
                       if model.reference_bytes is not None and model.reference_parameters is not None}
    if len(reference_sizes) > 1:
        raise ValueError("logs have different reference sizes")
    ref_bytes, ref_parameters = next(iter(reference_sizes)) if reference_sizes else (None, None)
    sequence_counts = {model.sequences for model in models if model.sequences is not None}
    reference = Model("BF16", "reference", models[0].positions, flips=0, hard=0,
                      preserved=next(iter(sequence_counts)) if len(sequence_counts) == 1 else None,
                      sequences=next(iter(sequence_counts)) if len(sequence_counts) == 1 else None,
                      gib=ref_bytes / 1024**3 if ref_bytes is not None else None,
                      bpw=8 * ref_bytes / ref_parameters if ref_parameters is not None else None,
                      hard_n=next(iter(hard_counts)) if len(hard_counts) == 1 else None, dp_worst=0.0)
    # The reference compared with itself has no flipped tokens or probability loss.
    # Its size is left unknown when the log does not record it.
    def flips_label(count, total):
        if count is None or not total:
            return "—"
        return f"{100 * count / total:.2f}% · {count:,}"

    for table_index, model in enumerate([reference, *models]):
        i = table_index - 1
        y = table_top + inset + 0.60 + (table_index + 0.5) * table_row_h
        name = "BF16 · baseline" if i < 0 else quant_names[i]
        color = muted if i < 0 else text_colors[i]
        fields = [f"{table_index:02d}  {name}",
                  "—" if model.gib is None else f"{model.gib:.2f}",
                  "—" if model.bpw is None else f"{model.bpw:.2f}",
                  flips_label(model.flips, model.positions),
                  flips_label(model.hard, model.hard_n),
                  "—" if model.preserved is None or not model.sequences else
                  f"{100 * model.preserved / model.sequences:.2f}% · {model.preserved} / {model.sequences}",
                  "—" if model.dp_worst is None else f"{abs(model.dp_worst):.2f}"]
        row_text = []
        for (x, _), value in zip(columns, fields):
            row_text.append(text(x, y, value, fontsize=12, color=color if x == content_left else white,
                                 ha="right" if x == content_right else "left", va="center"))
        table_rows.append(row_text)
    text(content_right, footer_top + 0.18, "optiq-quality", fontsize=11, color=muted, ha="right")
    # Size separators to the rendered text rather than the surrounding card.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_width = model_heading.get_window_extent(renderer).width
    available_width = (content_right - 0.19) * fig.bbox.width
    if title_width > available_width:
        model_heading.set_fontsize(model_heading.get_fontsize() * available_width / title_width)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    for row_text in table_rows:
        boxes = [artist.get_window_extent(renderer) for artist in row_text]
        x0 = min(box.x0 for box in boxes) / fig.bbox.width
        x1 = max(box.x1 for box in boxes) / fig.bbox.width
        y = (min(box.y0 for box in boxes) - 0.075 * fig.dpi) / fig.bbox.height
        fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure,
                              color=border, linewidth=0.9, solid_capstyle="round"))
    fig.savefig(output, dpi=160, facecolor=background)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="one comparison log or several detailed single-model logs")
    parser.add_argument("-o", "--output", type=Path, default=Path("quality-comparison.png"))
    args = parser.parse_args()
    try:
        models = [model for path in args.logs for model in parse_log(path)]
        if len({m.name for m in models}) != len(models):
            raise ValueError("duplicate model summaries; supply one completed run per model")
        if len({m.positions for m in models}) != 1:
            raise ValueError("logs have different position counts; compare runs on the same reference and tokens")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".optiq-plot-", dir=args.output.parent) as temporary:
            os.environ.setdefault("MPLCONFIGDIR", str(Path(temporary) / "matplotlib"))
            image = Path(temporary) / "comparison.png"
            render(models, image)
            image.replace(args.output)
    except ImportError as exc:
        parser.exit(1, f"Missing plotting dependency: {exc}. Install requirements/requirements-optiq-quality-plot.txt\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(args.output)


if __name__ == "__main__":
    main()
