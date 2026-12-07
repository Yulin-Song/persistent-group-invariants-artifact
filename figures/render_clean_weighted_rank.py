#!/usr/bin/env python3
"""Render the manuscript's seven-space clean barcode from archived intervals."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
CASES = (
    ("circle-cycle-24", r"$S^1$", 24),
    ("sphere-mesh-42", r"$S^2$", 42),
    ("torus-flat-4x8", r"$T^2$", 32),
    ("wedge-cycles-24-sphere-12", r"$W=(S^1\vee S^1)\vee S^2$", 58),
    ("klein-bottle-14", "Klein bottle", 14),
    ("projective-plane-wedge-circle-14", r"$\mathbb{RP}^2\vee S^1$", 14),
    ("projective-plane-times-circle-44", r"$\mathbb{RP}^2\times S^1$", 44),
)
FAMILIES = (
    ("Cyclic", (("C2", "C_2"), ("C3", "C_3")), "blue!70!black"),
    ("Dihedral", (("D8", "D_4"), ("D16", "D_8"), ("D18", "D_9")), "orange!70!black"),
    ("Dicyclic", (("Q8", "Q_8"), ("Dic3", r"\mathrm{Dic}_3"), ("Q16", "Q_{16}")), "violet!72!black"),
    ("Symmetric", (("S3", "S_3"), ("S4", "S_4")), "teal!73!black"),
    ("Alternating", (("A4", "A_4"), ("A5", "A_5")), "red!70!black"),
)


def indexed_file(name):
    with (ROOT / "data" / name).open(encoding="utf-8") as f:
        return {c["id"]: c for c in json.load(f)["cases"]}


def body():
    data = indexed_file("qrank-normalized-clean.json")
    presentations = indexed_file("clean-presentation-tails.json")
    lines = [
        r"\begin{tikzpicture}[x=1pt,y=-1pt,font={\sffamily\fontsize{7}{8}\selectfont},inner sep=0pt]",
        r"\path[use as bounding box] (0,0) rectangle (405,370);",
    ]
    count = 0
    for z, (name, label, vertices) in enumerate(CASES):
        case = data[name]
        n = case["stages"]
        stages = presentations[name]["stages"]
        if len(stages) != n or [s["scale_integer"] for s in stages] != case["scales"]:
            raise ValueError(f"Presentation and rank stages disagree: {name}")
        tail = n
        while tail and stages[tail-1]["presentation"]["generators"] == 0:
            tail -= 1
        y = 22 + 49*z
        lines.append(rf"\node[anchor=west,font={{\sffamily\bfseries\fontsize{{7.5}}{{8}}\selectfont}}] at (2,{y}) {{{label}\quad ({vertices} vertices; {n} filtration values)}};")
        for j, (_, probes, color) in enumerate(FAMILIES):
            x = 27 + 80*j
            top, bottom = y+9, y+31
            def xp(i):
                return f"{x + 55*i/(n-1):.2f}"
            if tail < n-1:
                lines.append(rf"\fill[black!12] ({xp(tail)},{top}) rectangle ({xp(n-1)},{bottom});")
            lines.append(rf"\draw[black!65,line width=.28pt] ({x},{bottom}) -- ({xp(n-1)},{bottom});")
            middle = (n-1)//2 if tail == 0 else tail
            for i in sorted({0, middle, n-1}):
                if i >= n:
                    raise ValueError(f"Missing certified terminal stage: {name}")
                lines.extend([
                    rf"\draw[black!65,line width=.27pt] ({xp(i)},{bottom}) -- ++(0,1.6);",
                    rf"\node[anchor=north,font={{\sffamily\fontsize{{6.8}}{{7}}\selectfont}}] at ({xp(i)},{bottom+2.8:.2f}) {{{i}}};",
                ])
            for k, (probe, qlabel) in enumerate(probes):
                cy = top+4+7.3*k
                lines.append(rf"\node[anchor=east] at ({x-2.8:.2f},{cy:.2f}) {{\({qlabel}\)}};")
                bars = sorted(case["probes"][probe]["bars"], key=lambda b: (b["birth"], b["death"]))
                for level, bar in enumerate(bars):
                    birth, death = bar["birth"], bar["death"]
                    if not (isinstance(death, int) and 0 <= birth < death < n and death <= tail and bar["weight_prime_exponents"]):
                        raise ValueError(f"Unexpected interval: {name}, {probe}, {bar}")
                    yy = cy+(level-(len(bars)-1)/2)*1.7
                    lines.append(rf"\draw[{color},line width=.65pt,line cap=butt] ({xp(birth)},{yy:.2f}) -- ({xp(death)},{yy:.2f});")
                    count += 1
    if count != 124:
        raise ValueError(f"Expected 124 displayed interval types, got {count}")
    for j, (family, _, color) in enumerate(FAMILIES):
        lines.append(rf"\node[anchor=west,text={color}] at ({27+80*j},9) {{{family}}};")
    lines += [
        r"\node[anchor=north] at (202.5,358) {Filtration value index $i$};",
        r"\end{tikzpicture}",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("build/figure6"), help="output directory")
    p.add_argument("--tex-only", action="store_true", help="do not require LaTeX")
    a = p.parse_args()
    out = a.output.resolve()
    if out == ROOT or ROOT in out.parents:
        raise ValueError("Choose an output directory outside the bundled figures directory.")
    out.mkdir(parents=True, exist_ok=True)
    name = "clean_weighted_rank.tex"
    wrapper = r"""\documentclass[tikz,border=0pt]{standalone}
\usepackage{amsfonts}
\pdfinfoomitdate=1
\pdftrailerid{}
\begin{document}
"""
    (out / name).write_text(wrapper + body() + r"\end{document}" + "\n", encoding="utf-8")
    if not a.tex_only:
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", name], cwd=out, check=True)
    print("Rendered 7 clean inputs, 12 probes, 124 nonzero interval types; no solver run.")


if __name__ == "__main__":
    main()
