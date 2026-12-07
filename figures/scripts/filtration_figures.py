#!/usr/bin/env python3
"""Draw compact VR diagrams from accepted, immutable finite metric data.

The drawing positions are projections or fixed graph layouts. They are never
used to compute distances. Every visible edge and triangular face is selected
using its actual integer birth, with the same closed comparison as the solver.
No invariant solver is called by this reporting script.
"""
from __future__ import annotations

from bisect import bisect_right
import hashlib
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np

BASE = Path(__file__).resolve().parents[1]
ACCEPTED = BASE / "data/filtration-geometry.json"
NOISE_RUN = BASE / "data/metric-inputs"
SCALE = 10**12
BLUE, ORANGE, GRAY = "#22637c", "#d27935", "#9eafb5"
LABELS = [r"$S^1$", r"$S^2$", r"$T^2$", r"$W$", r"$\mathbb{RP}^2$", "Klein",
          r"$\mathbb{RP}^2\vee S^1$", r"$\mathbb{RP}^2\times S^1$", r"$M_3$", r"$M_3\vee S^1$"]
METRICS = [
    "24-cycle shortest-path metric; each edge has length 1/2",
    "42-vertex subdivided icosahedral graph shortest-path metric; unit edges",
    "32 triangular-lattice samples on a 4-by-8 flat quotient torus",
    "24-cycle, 24-cycle and 12-vertex sphere joined at one vertex; edge lengths 1/2, 3/4 and 1",
    "11-vertex flag triangulation, unit-edge graph shortest-path metric",
    "14-vertex flag triangulation, unit-edge graph shortest-path metric",
    "11-vertex projective plane wedged with a 4-cycle; base edges 1, circle edges 3/2",
    "44-vertex staircase product triangulation, unit-edge graph shortest-path metric",
    "55-vertex barycentric subdivision of a degree-3 Moore space, unit-edge graph shortest-path metric",
    "55-vertex Moore model wedged with a 4-cycle; base edges 1, circle edges 3/2",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def projected(points):
    """Use a fixed orthographic projection when coordinates have three axes."""
    a = np.asarray(points, dtype=float)
    if a.shape[1] == 3:
        az, el = np.deg2rad(-58), np.deg2rad(24)
        x = -np.sin(az) * a[:, 0] + np.cos(az) * a[:, 1]
        y = -np.sin(el) * np.cos(az) * a[:, 0] - np.sin(el) * np.sin(az) * a[:, 1] + np.cos(el) * a[:, 2]
        return np.column_stack((x, y))
    return a


def cell_births(matrix):
    n = len(matrix)
    edges = [[a, b, matrix[a][b]] for a, b in combinations(range(n), 2)]
    triangles = [[a, b, c, max(matrix[a][b], matrix[a][c], matrix[b][c])]
                 for a, b, c in combinations(range(n), 3)]
    return {"vertices": n, "edge_births": edges, "triangle_births": triangles}


def diagram(ax, coords, cells, threshold, *, old=-1, count_check=None):
    """Render the complete selected 2-skeleton, without omitting dense faces."""
    xy = projected(coords)
    edges = [e for e in cells["edge_births"] if e[-1] <= threshold]
    faces = [f for f in cells["triangle_births"] if f[-1] <= threshold]
    counts = [len(xy), len(edges), len(faces)]
    if count_check is not None:
        assert counts == count_check[:3], (counts, count_check)
    # Draw old cells lightly; orange marks newly present edges and faces.
    if faces:
        polygons = [xy[f[:3]] for f in faces]
        colors = [ORANGE if f[-1] > old else BLUE for f in faces]
        ax.add_collection(PolyCollection(polygons, facecolors=colors, edgecolors="none",
                                        alpha=min(.13, 18 / max(len(faces), 1))))
    if edges:
        segments = [xy[e[:2]] for e in edges]
        colors = [ORANGE if e[-1] > old else BLUE for e in edges]
        ax.add_collection(LineCollection(segments, colors=colors,
                                        linewidths=.43 if len(edges) < 180 else .22,
                                        alpha=.66 if len(edges) < 180 else .32))
    ax.scatter(xy[:, 0], xy[:, 1], s=4.6, color=BLUE, zorder=5)
    ax.scatter(*xy[0], s=9, color="#1c2832", marker="s", zorder=6)
    span = np.maximum(xy.max(axis=0) - xy.min(axis=0), .1)
    ax.set_xlim(xy[:, 0].min() - .08 * span[0], xy[:, 0].max() + .08 * span[0])
    ax.set_ylim(xy[:, 1].min() - .09 * span[1], xy[:, 1].max() + .09 * span[1])
    ax.set_aspect("equal")
    ax.set_axis_off()
    return counts


def save(fig, name):
    files = {}
    for ext in ("pdf", "png"):
        p = BASE / "figures" / f"filtration-{name}.{ext}"
        fig.savefig(p, dpi=220, facecolor="white", **({"metadata": {"Title": None, "Author": None, "Creator": None, "Producer": None, "CreationDate": None, "ModDate": None}} if ext == "pdf" else {}))
        files[ext] = {"path": str(p.relative_to(BASE)), "sha256": sha(p)}
    plt.close(fig)
    return files


def clean_figure(data):
    fig, axes = plt.subplots(10, 3, figsize=(6.30, 7.20))
    fig.subplots_adjust(left=.175, right=.995, top=.94, bottom=.035, hspace=.36, wspace=.27)
    fig.text(.175, .975, "Isolated samples", fontsize=9, weight="bold")
    fig.text(.455, .975, "Reference scale", fontsize=9, weight="bold")
    fig.text(.745, .975, "Larger scale", fontsize=9, weight="bold")
    witnesses, metadata = [], []
    for row, case in enumerate(data["cases"]):
        ri = case["reference_stage_index"]
        stages = case["all_original_stages"]
        rg = stages[ri]["fundamental_group_display"]["plain"]
        late = next((s["index"] for s in stages[ri+1:]
                     if s["fundamental_group_display"]["plain"] != rg), ri+1)
        selected = [0, ri, late]
        y = .94 - (row + .5) * (.94 - .035) / 10
        fig.text(.012, y, LABELS[row], va="center", ha="left", fontsize=9)
        for col, index in enumerate(selected):
            stage = stages[index]
            counts = diagram(axes[row, col], case["strip_coordinates"], case["cells"], stage["r_pico"],
                             old=stages[selected[col-1]]["r_pico"] if col else -1,
                             count_check=stage["simplex_counts"])
            r = stage["r_pico"] / SCALE
            axes[row, col].set_title(f"i={index}, r={r:.3g}", fontsize=7.7, pad=1)
            witnesses.append({"case": case["id"], "index": index, "threshold_integer": stage["r_pico"],
                              "rendered_counts": counts, "drawing": "complete projected 2-skeleton"})
        metadata.append({"id": case["id"], "label": LABELS[row], "vertices": case["cells"]["vertices"],
                         "clean_stages": len(stages), "metric": METRICS[row], "reference_stage": ri,
                         "reference_scale": stages[ri]["r_pico"] / SCALE, "shown_stages": selected,
                         "noise_available": row < 4})
    return save(fig, "clean"), witnesses, metadata


def noisy_figure(data, asset_rows):
    fig, axes = plt.subplots(8, 3, figsize=(6.30, 6.60))
    fig.subplots_adjust(left=.20, right=.995, top=.947, bottom=.045, hspace=.36, wspace=.24)
    for col, t in enumerate((.98, 1.0, 1.2)):
        fig.text(.21 + col * .271, .978, rf"$r/h={t:g}$", fontsize=9, weight="bold")
    records, witnesses = [], []
    for pair, case in enumerate(data["cases"][:4]):
        identity = case["id"]
        noisy_id = identity + "-noise-eta-0.01-seed-101"
        noise = asset_rows[noisy_id]
        h = max(piece["h"] for piece in noise["metadata"]["perturbation"]["pieces"])
        thresholds = [round(f * h * SCALE) for f in (.98, 1.0, 1.2)]
        for cond in range(2):
            row = 2 * pair + cond
            row_doc = asset_rows[identity] if cond == 0 else noise
            doc = row_doc["metric_document"]
            raw_path = NOISE_RUN / "inputs" / f"{row_doc['id']}.json"
            assert read(raw_path) == doc
            cells = case["cells"] if cond == 0 else cell_births(doc["distance_matrix"])
            # The same fixed graph layout makes clean/noisy simplex changes
            # visible at matched physical thresholds. It is not a point embedding.
            coords = case["strip_coordinates"]
            y = .947 - (row + .5) * (.947 - .045) / 8
            fig.text(.012, y, LABELS[pair] + (" clean" if cond == 0 else " noisy"),
                     va="center", fontsize=8.8)
            for col, threshold in enumerate(thresholds):
                index = bisect_right(doc["scales"], threshold) - 1
                counts = diagram(axes[row, col], coords, cells, threshold,
                                 old=thresholds[col-1] if col else -1)
                axes[row, col].set_title(f"i={index}; E={counts[1]}, T={counts[2]}", fontsize=7.6, pad=1)
                witnesses.append({"case": row_doc["id"], "stage": index,
                                  "requested_scale_integer": threshold,
                                  "observed_stage_scale_integer": doc["scales"][index],
                                  "counts": counts, "input_sha256": sha(raw_path),
                                  "drawing": "same fixed layout in paired panels; complete 2-skeleton"})
            records.append({"id": row_doc["id"], "prototype": identity, "noisy": bool(cond),
                            "vertices": len(doc["distance_matrix"]), "stages": len(doc["scales"]),
                            "eta": .01 if cond else 0, "seed": 101 if cond else None,
                            "h": h, "shown_scale_integers": thresholds, "input_sha256": sha(raw_path),
                            "noise_rule": "Gaussian coordinate perturbations; remeasure fixed graph edges then shortest paths; torus uses unchanged flat quotient; W has anchored common vertex"})
    return save(fig, "noise"), witnesses, records




