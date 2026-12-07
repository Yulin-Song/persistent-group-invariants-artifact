#!/usr/bin/env python3
"""Draw Q-size curves and weighted Q-rank barcodes from stored experiments.

Current manuscript: s_Q is raw image size and r_Q=log_{|Q|}s_Q.
Exact prime-exponent normalization and inversion are in qrank_normalized.py.
Original experimental exports are read-only. No invariant solver is run.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qrank_normalized import DISPLAY_IDS, ORDERS, sha
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, LogLocator, LogFormatterMathtext, NullLocator, NullFormatter

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "data/clean-presentation-tails.json"
TITLES = (
    r"$S^1$ (24 vertices)", r"$S^2$ (42 vertices)",
    r"$T^2$ (32 vertices)", r"$W=(S^1\vee S^1)\vee S^2$ (58 vertices)",
    r"$\mathbb{RP}^2$ (11 vertices)", "Klein bottle (14 vertices)",
    r"$\mathbb{RP}^2\vee S^1$ (14 vertices)",
    r"$\mathbb{RP}^2\times S^1$ (44 vertices)",
    r"$M(C_3,1)$ (55 vertices)", r"$M(C_3,1)\vee S^1$ (58 vertices)",
)
QLABELS = {
    "C2": r"$C_2$", "C3": r"$C_3$", "C4": r"$C_4$", "C8": r"$C_8$",
    "C9": r"$C_9$", "S3": r"$S_3$", "D8": r"$D_4$", "D16": r"$D_8$",
    "D18": r"$D_9$", "Q8": r"$Q_8$", "Dic3": r"$\mathrm{Dic}_3$",
    "Q16": r"$Q_{16}$", "S4": r"$S_4$", "A4": r"$A_4$", "A5": r"$A_5$",
    "H27": r"$H_{27}$", "Mod27": r"$\mathrm{Mod}_{27}$",
}
COLORS = ["#194f90", "#4078bd", "#6e9fd7", "#153c66", "#9dc2e5",
          "#ba3d35", "#b17713", "#da9b26", "#8c5700", "#238a68",
          "#5ab494", "#155d46", "#e0655d", "#8e5b9c", "#572e75",
          "#4b5055", "#8b9298"]
STYLES = ["-", "--", "-.", ":", "--", "-", "-", "--", ":", "-",
          "--", ":", "--", "-", "--", "-", "--"]


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7, length=2.5, pad=2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    ax.grid(axis="y", color="#e1e5e8", linewidth=.5)


def save(fig, name):
    path = BASE / "figures" / name
    fig.savefig(path.with_suffix(".pdf"), metadata={"Title": None, "Author": None, "Creator": None, "Producer": None, "CreationDate": None, "ModDate": None})
    fig.savefig(path.with_suffix(".png"), dpi=170)
    plt.close(fig)


def curve_pages(payload):
    qs = payload["probes"]
    for page in range(2):
        fig, axes = plt.subplots(5, 1, figsize=(6.3, 6.85), squeeze=False)
        fig.subplots_adjust(left=.12, right=.98, top=.895, bottom=.06, hspace=.73)
        handles = [Line2D([], [], color=COLORS[k], linestyle=STYLES[k], linewidth=1.2,
                          label=QLABELS[q]) for k, q in enumerate(qs)]
        fig.legend(handles=handles, ncol=9, loc="upper center", bbox_to_anchor=(.53, 1.005),
                   fontsize=7.3, frameon=False, handlelength=2.2, columnspacing=1.0, labelspacing=.45)
        for ax, c in zip(axes[:, 0], payload["cases"][5*page:5*page+5], strict=True):
            n = c["stages"]
            for k, q in enumerate(qs):
                values = c["probes"][q]["raw_size_diagonal"]
                ax.step(list(range(n)), values, where="post", color=COLORS[k],
                        linestyle=STYLES[k], linewidth=1.1, alpha=.95)
            ax.set_yscale("log")
            highest = max(max(c["probes"][q]["raw_size_diagonal"]) for q in qs)
            ax.set_ylim(.7, max(1.6, highest*1.6))
            ax.set_xlim(0, n-1)
            ax.set_ylabel(r"$s_Q(i,i)=|R_Q|$", fontsize=7, labelpad=2)
            ax.set_title(c["title"], loc="left", fontsize=8.6, pad=3)
            ax.set_xlabel(r"Filtration value index $i$", fontsize=7.3, labelpad=1.5)
            ax.yaxis.set_major_locator(LogLocator(numticks=4))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())
            if highest <= 3:
                ax.set_yticks([1] if highest == 1 else [1, highest])
                ax.set_yticklabels(["1"] if highest == 1 else ["1", str(highest)])
                if highest == 1:
                    ax.set_ylim(.8, 1.2)
            style_axes(ax)
            if highest == 1:
                ax.text(.45, .63, "All 17 probes: 1 at every filtration value", transform=ax.transAxes,
                        fontsize=7, color="#4b5055", ha="center")
        save(fig, f"qrank-clean-curves-{page+1}")


BARCODE_FAMILIES = (
    ("Cyclic", ("C2", "C3", "C4", "C8", "C9")),
    ("Dihedral", ("D8", "D16", "D18")),
    ("Dicyclic", ("Q8", "Dic3", "Q16")),
    ("Symmetric", ("S3", "S4")),
    ("Alternating", ("A4", "A5")),
    ("Nilpotent, order 27", ("H27", "Mod27")),
)


def trivial_tails(payload):
    """Locate only tails certified by zero-generator presentations.

    An order-one residual quotient alone would not prove pi_1 is trivial.
    The accepted compact presentations certify that every stage from this
    index onward has the trivial fundamental group.
    """
    source = json.loads(SOURCE.read_text())
    source_cases = {c["id"]: c for c in source["cases"]}
    tails = {}
    for c in payload["cases"]:
        stages = source_cases[c["id"]]["stages"]
        assert len(stages) == c["stages"]
        assert [s["scale_integer"] for s in stages] == c["scales"]
        first = len(stages)
        while first > 0 and stages[first-1]["presentation"]["generators"] == 0:
            first -= 1
        tails[c["id"]] = first
        assert all(s["presentation"]["generators"] == 0 for s in stages[first:])
    return tails


def family_bar_panel(ax, c, family, qs, payload, tail, *, labels=True):
    """Stack distinct interval types, keeping every exact real weight in CSV.

    This draws the support of the weighted barcode. It neither expands an
    enormous weight into millions of lines nor treats that weight as one.
    Empty Q rows remain visible so all family members are accounted for.
    """
    n = c["stages"]
    color_of = dict(zip(payload["probes"], COLORS, strict=True))
    xmax = n-1 + max(.055*(n-1), .06)
    ax.axvspan(tail, xmax, color="#f0f2f3", zorder=0)
    if 0 < tail < n:
        ax.axvline(tail, color="#b8c0c6", linewidth=.55, linestyle=(0, (2, 2)), zorder=1)
    cursor, centers, artists = 0.0, [], []
    for q in qs:
        bars = sorted(c["probes"][q]["bars"], key=lambda b: (b["birth"],
                       n if b["death"] is None else b["death"], b["weight_exact"]))
        centers.append(cursor + (max(1, len(bars))-1)/2)
        for b in bars:
            end = n if b["death"] is None else b["death"]
            ax.plot([b["birth"], end], [cursor, cursor], color=color_of[q],
                    linewidth=.8, solid_capstyle="butt", zorder=3)
            artists.append({"case": c["id"], "family": family, "Q": q,
                            "birth": b["birth"], "death": b["death"],
                            "weight_exact": b["weight_exact"],
                            "weight_prime_exponents": b["weight_prime_exponents"], "track": cursor})
            cursor += 1
        if not bars:
            ax.text(.035*xmax, cursor, "none", fontsize=6.5,
                    color="#8d969d", va="center")
            cursor += 1
        cursor += .9
    ax.set_yticks(centers, [QLABELS[q] for q in qs], fontsize=6.9)
    ax.set_ylim(cursor-.4, -.7)
    ax.set_xlim(0, xmax)
    deaths = sorted({b["death"] for q in qs for b in c["probes"][q]["bars"]
                     if b["death"] is not None})
    ticks = list(range(n)) if n <= 5 else sorted({0, n-1, *deaths})
    # Clean inputs have at most three distinct deaths. Never hide the last
    # original stage; the grey tail explains why the bars end before it.
    assert len(ticks) <= 5
    ax.set_xticks(ticks)
    ax.tick_params(axis="both", labelsize=6.6, length=2.2, pad=1.5)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(family, fontsize=7.7, loc="left", pad=3)
    ax.grid(False)
    if not labels:
        ax.tick_params(axis="x", labelbottom=False)
    return artists


def family_case(fig, slot, c, payload, tail):
    grid = slot.subgridspec(3, 3, height_ratios=(.18, 1, 1),
                           hspace=.4, wspace=.48)
    heading = fig.add_subplot(grid[0, :]);heading.axis("off")
    heading.text(0, .65, c["title"] + f"; {c['stages']} filtration values",
                 fontsize=8.8, weight="normal", va="center", ha="left")
    records = []
    for k, (family, qs) in enumerate(BARCODE_FAMILIES):
        ax = fig.add_subplot(grid[1+k//3, k % 3])
        records.extend(family_bar_panel(ax, c, family, qs, payload, tail,
                                       labels=k >= 3))
    return records


def barcode_pages(payload):
    """Four compact pages, with one panel per space and target family."""
    family_qs = [q for _, qs in BARCODE_FAMILIES for q in qs]
    assert len(family_qs) == len(set(family_qs)) == 17
    assert set(family_qs) == set(payload["probes"])
    tails = trivial_tails(payload)
    byid = {c["id"]: c for c in payload["cases"]}
    groups = [payload["cases"][:3], payload["cases"][3:5],
              payload["cases"][5:7], payload["cases"][7:]]
    records, empties, figures = [], [], []
    for number, cases in enumerate(groups, 1):
        ratios = [.115 if not any(c["probes"][q]["bars"] for q in payload["probes"])
                  else 1 for c in cases]
        fig = plt.figure(figsize=(6.3, 6.50 if number == 1 else 7.15))
        outer = fig.add_gridspec(len(cases), 1, left=.07, right=.99,
                                top=.965, bottom=.11, height_ratios=ratios,
                                hspace=.30 if len(cases) == 3 else .25)
        for slot, c in zip(outer, cases, strict=True):
            if not any(c["probes"][q]["bars"] for q in payload["probes"]):
                ax = fig.add_subplot(slot);ax.axis("off")
                ax.text(.5, .5, c["title"] + ": all 17 probes: Q-rank is zero at every filtration value",
                        fontsize=7.1, color="#52616d", va="center", ha="center")
                empties.extend({"case": c["id"], "Q": q} for q in payload["probes"])
            else:
                records.extend(family_case(fig, slot, c, payload, tails[c["id"]]))
        name = f"qrank-clean-bars-{number}"
        save(fig, name);figures.extend([f"figures/{name}.pdf", f"figures/{name}.png"])
    # A larger example is useful when reviewing the new family arrangement.
    c = byid["klein-bottle-14"]
    fig = plt.figure(figsize=(6.3, 3.6))
    outer = fig.add_gridspec(1, 1, left=.07, right=.99, top=.96, bottom=.13)
    family_case(fig, outer[0], c, payload, tails[c["id"]])
    save(fig, "qrank-family-klein-preview")
    figures.extend(["figures/qrank-family-klein-preview.pdf", "figures/qrank-family-klein-preview.png"])
    expected = {(c["id"], q, b["birth"], b["death"], b["weight_exact"])
                for c in payload["cases"] for q in payload["probes"]
                for b in c["probes"][q]["bars"]}
    drawn = {(r["case"], r["Q"], r["birth"], r["death"], r["weight_exact"])
             for r in records}
    assert drawn == expected and len(records) == len(expected)
    coverage = {(c["id"], q) for c in payload["cases"] for q in payload["probes"]}
    record = {"status": "PASS", "dihedral_display_only": DISPLAY_IDS, "Q_orders": ORDERS, "families": [{"family": f, "probes": list(qs)}
               for f, qs in BARCODE_FAMILIES], "case_Q_coverage": len(coverage),
              "distinct_interval_types": len(records), "all_normalized_endpoints_and_exact_weights_drawn": True,
              "weights_expanded_into_individual_lines": False,
              "inline_weight_labels": False,
              "trivial_pi1_suffix_starts": tails, "drawn_intervals": records,
              "empty_Q_rows": [{"case": c["id"], "Q": q}
                               for c in payload["cases"] for q in payload["probes"]
                               if not c["probes"][q]["bars"]],
              "family_panel_Q_rows": [{"case": c["id"], "family": f, "probes": list(qs)}
                                       for c in payload["cases"] if c["id"] != "sphere-mesh-42"
                                       for f, qs in BARCODE_FAMILIES],
              "all_empty_cases": empties,
              "input_data_sha256": hashlib.sha256((BASE/"data/qrank-clean-data.json").read_bytes()).hexdigest(),
              "source_presentation_data_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "figures": {name: hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in figures},
              "visual_review": "pending"}
    (BASE/"qa/normalized-figures-clean-render.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n")



def noise_page(payload):
    """Normalized diagonals and weighted interval support on original stages."""
    qs=payload['curve_probes']; bar_qs=payload['barcode_probes']; all_qs=list(QLABELS)
    colors={q:COLORS[all_qs.index(q)] for q in qs}; styles={q:STYLES[all_qs.index(q)] for q in qs}
    fig,axes=plt.subplots(4,2,figsize=(6.3,7.15),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(left=.10,right=.98,top=.925,bottom=.085,wspace=.27,hspace=.75)
    handles=[Line2D([],[],color=colors[q],linestyle=styles[q],linewidth=1.25,label=QLABELS[q]) for q in qs]
    fig.legend(handles=handles,ncol=6,frameon=False,fontsize=7.5,bbox_to_anchor=(.54,1.005),loc='upper center',columnspacing=1.2)
    drawn=[]
    for row,(c,title) in enumerate(zip(payload['cases'],TITLES[:4],strict=True)):
        n=c['stages'];tail=c['pi1_trivial_suffix_start'];ax=axes[row,0]
        top=0
        for q in qs:
            values=c['probes'][q]['diagonal'];top=max(top,max(values))
            ax.step(range(n),values,where='post',color=colors[q],linestyle=styles[q],linewidth=1)
        ax.set_yscale('symlog',linthresh=1,linscale=1)
        ax.set_ylim(0,max(1.2,top*1.4))
        if top<=2:
            ticks=[0,1,2] if top>1 else [0,.5,1]
            ax.set_yticks(ticks,[str(x) for x in ticks])
        else:
            max_exp=int(math.floor(math.log10(top)));step=max(1,math.ceil(max_exp/3))
            exponents=list(range(step,max_exp+1,step))
            ticks=[0.]+([1.] if max_exp<10 else [])+[10.**e for e in exponents]
            labels=['0']+(['1'] if max_exp<10 else [])+[rf'$10^{{{e}}}$' for e in exponents]
            ax.set_yticks(ticks,labels)
        ax.yaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0,n-1);ax.set_title(title,fontsize=8.2,loc='left',pad=3)
        ax.set_ylabel(r'$r_Q(i,i)$',fontsize=7.5,labelpad=1)
        ax.set_xlabel(r'Filtration value index $i$',fontsize=7,labelpad=1);style_axes(ax)
        ax=axes[row,1]
        ax.axvspan(tail,n-1,color='#f0f2f3',zorder=0)
        if 0<tail<n:ax.axvline(tail,color='#b8c0c6',linewidth=.55,linestyle=(0,(2,2)),zorder=1)
        bars=[(q,b) for q in bar_qs for b in c['probes'][q]['bars']]
        gap=max(2,len(bars)*.04);centers=[];cursor=0
        for q in bar_qs:
            records=sorted(c['probes'][q]['bars'],key=lambda b:(b['birth'],n if b['death'] is None else b['death']))
            centers.append(cursor+(max(1,len(records))-1)/2)
            for b in records:
                end=n if b['death'] is None else b['death']
                assert end<=tail
                ax.plot([b['birth'],end],[cursor]*2,color=colors[q],linewidth=.6,solid_capstyle='butt',zorder=3)
                drawn.append({'case':c['id'],'Q':q,'birth':b['birth'],'death':b['death'],
                              'weight_exact':b['weight_exact'],'weight_prime_exponents':b['weight_prime_exponents']})
                cursor+=1
            if not records:
                ax.text(.035*(n-1),cursor,'none',fontsize=6.5,color='#8d969d',va='center');cursor+=1
            cursor+=gap
        ax.set_yticks(centers,[QLABELS[q] for q in bar_qs],fontsize=7)
        ax.set_ylim(cursor,-2);ax.set_xlim(0,n-1)
        ax.set_title('Weighted Q-rank: '+str(len(bars))+' types',fontsize=7.7,loc='left',pad=3)
        ax.set_xlabel(r'Filtration value index $i$',fontsize=7,labelpad=1);style_axes(ax);ax.grid(False);ax.tick_params(axis='y',length=0)
    save(fig,'qrank-noise')
    expected={(c['id'],q,b['birth'],b['death'],b['weight_exact']) for c in payload['cases']
              for q in bar_qs for b in c['probes'][q]['bars']}
    assert {(r['case'],r['Q'],r['birth'],r['death'],r['weight_exact']) for r in drawn}==expected
    assert len(drawn)==len(expected)
    record={'status':'PASS','normalized_interval_types':len(drawn),'drawn_intervals':drawn,
            'dihedral_display_only':DISPLAY_IDS,'Q_orders':ORDERS,
            'pi1_trivial_suffix_starts':{c['id']:c['pi1_trivial_suffix_start'] for c in payload['cases']},
            'visual_review':'pending'}
    (BASE/'qa/normalized-figures-noise-render.json').write_text(json.dumps(record,indent=2)+'\n')




