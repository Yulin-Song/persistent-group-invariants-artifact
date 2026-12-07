#!/usr/bin/env python3
"""Redraw the experimental figures from the bundled, read-only plot data.

The modules reuse the report's drawing routines, with presentation changes
using the bundled plotting data. This entrypoint supplies portable input/output
paths and calls their drawing functions, not their
historical data-collection or normalisation main routines.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

PACKAGE = Path(__file__).resolve().parent
DATA = PACKAGE / "data"
GENERATOR = "persistent-homotopy-experiment-plots-v1"
GROUPS = ("clean", "noise", "corank")
# Renderer output names -> paper figure names.
PAPER_NAMES = {
    "clean": {
        "filtration-clean": "clean_filtration",
        "qrank-clean-curves-2": "clean_sizes",
        "qrank-clean-bars-3": "clean_weighted_rank_detail",
    },
    "noise": {
        "filtration-noise": "noisy_filtration",
        "qrank-noise": "noisy_qrank",
    },
    "corank": {"corank-signed-bars": "signed_corank"},
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_hashes() -> dict[str, str]:
    return {
        str(p.relative_to(PACKAGE)): sha(p)
        for folder in ("data", "scripts", "reference")
        for p in sorted((PACKAGE / folder).rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def check_data() -> None:
    """Verify the stored plotting inputs before calling a renderer."""
    for name, item in read(DATA / "integrity.json")["artifacts"].items():
        path = DATA / name
        if sha(path) != item["sha256"]:
            raise ValueError(f"Stored input differs from the accepted export: {name}")


def output_directory(path: Path) -> Path:
    out = path.expanduser().resolve()
    # Do not overwrite the package, its ancestors, or any input subtree.
    if out == PACKAGE or out in PACKAGE.parents:
        raise ValueError("Choose a separate output directory, for example build/.")
    for name in ("data", "scripts", "reference"):
        protected = PACKAGE / name
        if out == protected or protected in out.parents:
            raise ValueError(f"The {name}/ directory contains read-only inputs.")
    if out.exists() and any(out.iterdir()):
        receipt = out / "plot-manifest.json"
        if not receipt.is_file() or read(receipt).get("generator") != GENERATOR:
            raise ValueError("Output must be empty or a previous output of this script.")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "qa").mkdir(exist_ok=True)
    return out


def rank_style(plt) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42,
        "svg.fonttype": "none", "axes.linewidth": .6,
        "mathtext.fontset": "dejavusans",
    })


def draw_clean(out, plt, ff, qf, selected):
    with plt.rc_context():
        plt.rcdefaults()
        rank_style(plt)
        raw = read(DATA / "qrank-normalized-clean.json")
        by_id = {case["id"]: case for case in raw["cases"]}
        payload = copy.deepcopy(raw)
        payload["probes"] = list(selected.PROBES)
        payload["cases"] = [copy.deepcopy(by_id[key]) for key in selected.SPACE_IDS]
        for case in payload["cases"]:
            case["probes"] = {q: case["probes"][q] for q in selected.PROBES}
        # Clean plots select twelve of the seventeen original probe styles.
        # Restore these arrays before the noisy renderer indexes all 17 styles.
        colors, styles = qf.COLORS[:], qf.STYLES[:]
        positions = {q: k for k, q in enumerate(raw["probes"])}
        try:
            qf.COLORS = [colors[positions[q]] for q in selected.PROBES]
            qf.STYLES = [styles[positions[q]] for q in selected.PROBES]
            curves = selected.curve_pages(payload)
            bars = selected.barcode_pages(payload)
            filtration = selected.clean_filtration_figure()
        finally:
            qf.COLORS, qf.STYLES = colors, styles
    return {
        "curve_tracks": len(curves),
        "weighted_interval_types": len(bars["intervals"]),
        "all_interval_endpoints_and_exact_weights_covered": bars[
            "all_selected_endpoints_and_exact_weights_covered"
        ],
        "clean_filtration_panels": len(filtration["panels"]),
        "panel_counts_match_stored_topology": filtration[
            "all_21_panel_counts_agree_with_stored_topology"
        ],
    }


def draw_noise(out, plt, ff, qf):
    with plt.rc_context():
        plt.rcdefaults()
        rank_style(plt)
        qf.noise_page(read(DATA / "qrank-normalized-noise.json"))
    with plt.rc_context():
        plt.rcdefaults()
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 8,
            "pdf.fonttype": 42, "ps.fonttype": 42,
        })
        rows = {case["id"]: case for case in read(DATA / "filtration-metrics.json")["cases"]}
        _, panels, _ = ff.noisy_figure(read(ff.ACCEPTED), rows)
    return {
        "matched_scale_filtration_panels": len(panels),
        "metric_documents_checked_against_bundled_native_inputs": 8,
        "noisy_rank_render": read(out / "qa/normalized-figures-noise-render.json"),
    }


def draw_corank(out, plt, cf):
    cases = read(DATA / "corank-data.json")["cases"]
    with plt.rc_context():
        plt.rcdefaults()
        cf.style()
        cf.draw_stage(cases)
        cf.draw_bars(cases)
    return {
        "clean_and_noisy_cases": len(cases),
        "signed_interval_types": sum(len(c["signed_bars"]) for c in cases),
        "negative_interval_types": sum(
            b["coefficient"] < 0 for c in cases for b in c["signed_bars"]
        ),
        "scope": "Redraw of stored coefficients; native corank workers are not rerun.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PACKAGE / "build",
                        help="Output directory; default: this package's build/")
    parser.add_argument("--only", choices=GROUPS, action="append",
                        help="Render only this group; repeat to select several groups")
    args = parser.parse_args()
    groups = list(dict.fromkeys(args.only or GROUPS))
    check_data()
    before = input_hashes()
    out = output_directory(args.output)

    # Do not create bytecode in the published source directory.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PACKAGE / "scripts"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy
    import filtration_figures as ff
    import qrank_figures as qf
    import selected_figures as selected
    import corank_figures as cf

    # Override only the old adapter paths. Scientific data and drawing
    # functions are left unchanged; no historical module main() is called.
    ff.BASE = qf.BASE = selected.BASE = cf.OUT = out
    ff.ACCEPTED = DATA / "filtration-geometry.json"
    ff.NOISE_RUN = DATA / "metric-inputs"
    qf.SOURCE = DATA / "clean-presentation-tails.json"
    checks = {}
    for group in groups:
        print(f"Rendering {group} figures...", flush=True)
        if group == "clean":
            checks[group] = draw_clean(out, plt, ff, qf, selected)
        elif group == "noise":
            checks[group] = draw_noise(out, plt, ff, qf)
        else:
            checks[group] = draw_corank(out, plt, cf)
        for original, alias in PAPER_NAMES[group].items():
            for suffix in ("pdf", "png"):
                shutil.copy2(out / "figures" / f"{original}.{suffix}", out / f"{alias}.{suffix}")
    if input_hashes() != before:
        raise RuntimeError("A renderer modified a bundled input or source file.")
    receipt = {
        "generator": GENERATOR, "requested_groups": groups,
        "python": sys.version.split()[0], "matplotlib": matplotlib.__version__,
        "numpy": numpy.__version__, "input_hashes": before,
        "entrypoint_sha256": sha(Path(__file__)),
        "input_files_unchanged": True, "checks": checks,
        "outputs": {
            str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
            if p.is_file() and p.suffix in (".pdf", ".png")
        },
        "scope": "Plotting only; no native solver, group calculation or HPC run.",
    }
    (out / "plot-manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved plots and plot-manifest.json to {out}", flush=True)


if __name__ == "__main__":
    main()
