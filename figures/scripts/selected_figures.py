#!/usr/bin/env python3
"""Select the report's seven spaces and twelve probes from stored results.

This changes presentation only. It neither recomputes invariants nor modifies
accepted data. Interval endpoints and exact weights come directly from the
previously checked weighted rank tables. Drawing positions are only layouts;
VR membership still uses the stored integer metric thresholds.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter, NullLocator

import filtration_figures as ff
import qrank_figures as qf

BASE = Path(__file__).resolve().parents[1]
SPACE_IDS = (
    'circle-cycle-24', 'sphere-mesh-42', 'torus-flat-4x8',
    'wedge-cycles-24-sphere-12', 'klein-bottle-14',
    'projective-plane-wedge-circle-14', 'projective-plane-times-circle-44',
)
PROBES = ('C2', 'C3', 'S3', 'D8', 'D16', 'D18', 'Q8', 'Dic3', 'Q16', 'S4', 'A4', 'A5')
FAMILIES = (
    ('Cyclic', ('C2', 'C3')),
    ('Dihedral', ('D8', 'D16', 'D18')),
    ('Dicyclic', ('Q8', 'Dic3', 'Q16')),
    ('Symmetric', ('S3', 'S4')),
    ('Alternating', ('A4', 'A5')),
)
# These stored figures are unaffected by a clean-space/probe selection.
UNCHANGED_FIGURE_STEMS = (
    'filtration-noise', 'qrank-noise', 'corank-stages', 'corank-signed-bars',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def curve_pages(payload):
    """Keep every stage and diagonal value; use the original probe styling."""
    coverage = []
    for number, cases in enumerate((payload['cases'][:4], payload['cases'][4:]), 1):
        fig, axes = plt.subplots(len(cases), 1, figsize=(6.3, 6.3 if len(cases) == 4 else 5.15), squeeze=False)
        fig.subplots_adjust(left=.12, right=.98, top=.88, bottom=.075, hspace=.82)
        handles = [Line2D([], [], color=qf.COLORS[k], linestyle=qf.STYLES[k], linewidth=1.2,
                          label=qf.QLABELS[q]) for k, q in enumerate(PROBES)]
        fig.legend(handles=handles, ncol=6, loc='upper center', bbox_to_anchor=(.54, 1.005),
                   fontsize=7.3, frameon=False, handlelength=2.2, columnspacing=1.1, labelspacing=.45)
        for ax, case in zip(axes[:, 0], cases, strict=True):
            n = case['stages']
            highest = 1
            for k, q in enumerate(PROBES):
                values = case['probes'][q]['raw_size_diagonal']
                assert len(values) == n
                ax.step(range(n), values, where='post', color=qf.COLORS[k], linestyle=qf.STYLES[k],
                        linewidth=1.1, alpha=.95)
                highest = max(highest, max(values))
                coverage.append({'case': case['id'], 'Q': q, 'stages': n,
                                 'raw_size_diagonal': values})
            ax.set_yscale('log')
            ax.set_ylim(.7, max(1.6, highest * 1.6))
            ax.set_xlim(0, n - 1)
            ax.set_ylabel(r'$s_Q(i,i)=|R_Q|$', fontsize=7, labelpad=2)
            ax.set_title(case['title'], loc='left', fontsize=8.6, pad=3)
            ax.set_xlabel(r'Filtration value index $i$', fontsize=7.3, labelpad=1.5)
            ax.yaxis.set_major_locator(LogLocator(numticks=4))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())
            if highest == 1:
                ax.set_ylim(.8, 1.2)
                ax.set_yticks([1], ['1'])
                ax.text(.45, .63, 'All selected probes: 1 at every filtration value', transform=ax.transAxes,
                        fontsize=7, color='#4b5055', ha='center')
            qf.style_axes(ax)
        qf.save(fig, f'qrank-clean-curves-{number}')
    return coverage


def family_case(fig, slot, case, payload, tail):
    """Five family panels: three above, two below, with shared space heading."""
    grid = slot.subgridspec(3, 3, height_ratios=(.18, 1, 1), hspace=.44, wspace=.48)
    heading = fig.add_subplot(grid[0, :])
    heading.axis('off')
    heading.text(0, .65, case['title'] + f"; {case['stages']} filtration values",
                 fontsize=8.8, va='center', ha='left')
    records = []
    for k, (family, qs) in enumerate(FAMILIES):
        ax = fig.add_subplot(grid[1 + k // 3, k % 3])
        records.extend(qf.family_bar_panel(ax, case, family, qs, payload, tail, labels=k >= 3))
    return records


def barcode_pages(payload):
    family_probes = [q for _, qs in FAMILIES for q in qs]
    assert len(family_probes) == len(set(family_probes)) == len(PROBES)
    assert set(family_probes) == set(PROBES)
    tails = qf.trivial_tails(payload)
    groups = [payload['cases'][:3], payload['cases'][3:5], payload['cases'][5:]]
    records, empties = [], []
    for number, cases in enumerate(groups, 1):
        ratios = [.115 if not any(c['probes'][q]['bars'] for q in PROBES) else 1 for c in cases]
        fig = plt.figure(figsize=(6.3, 6.5 if number == 1 else 7.15))
        outer = fig.add_gridspec(len(cases), 1, left=.07, right=.99, top=.965, bottom=.11,
                                height_ratios=ratios, hspace=.30 if len(cases) == 3 else .25)
        for slot, case in zip(outer, cases, strict=True):
            if not any(case['probes'][q]['bars'] for q in PROBES):
                ax = fig.add_subplot(slot)
                ax.axis('off')
                ax.text(.5, .5, case['title'] + ': all selected probes: Q-rank is zero at every filtration value',
                        fontsize=7.1, color='#52616d', va='center', ha='center')
                empties.extend({'case': case['id'], 'Q': q} for q in PROBES)
            else:
                records.extend(family_case(fig, slot, case, payload, tails[case['id']]))
        qf.save(fig, f'qrank-clean-bars-{number}')
    klein = next(c for c in payload['cases'] if c['id'] == 'klein-bottle-14')
    fig = plt.figure(figsize=(6.3, 3.6))
    outer = fig.add_gridspec(1, 1, left=.07, right=.99, top=.96, bottom=.13)
    family_case(fig, outer[0], klein, payload, tails[klein['id']])
    qf.save(fig, 'qrank-family-klein-preview')
    expected = {(c['id'], q, b['birth'], b['death'], b['weight_exact'])
                for c in payload['cases'] for q in PROBES for b in c['probes'][q]['bars']}
    drawn = {(r['case'], r['Q'], r['birth'], r['death'], r['weight_exact']) for r in records}
    assert drawn == expected and len(records) == len(expected)
    return {'intervals': records, 'empty_rows': empties, 'trivial_suffix_starts': tails,
            'all_selected_endpoints_and_exact_weights_covered': True}


def clean_filtration_figure():
    """Resolve labels and metrics by original case ID, never the selected row."""
    accepted = ff.read(ff.ACCEPTED)
    original_index = {case['id']: i for i, case in enumerate(accepted['cases'])}
    by_id = {case['id']: case for case in accepted['cases']}
    cases = [by_id[identity] for identity in SPACE_IDS]
    fig, axes = plt.subplots(len(cases), 3, figsize=(6.3, 6.8))
    fig.subplots_adjust(left=.19, right=.995, top=.94, bottom=.035, hspace=.40, wspace=.27)
    fig.text(.19, .975, 'Isolated samples', fontsize=9, weight='bold')
    fig.text(.465, .975, 'Reference scale', fontsize=9, weight='bold')
    fig.text(.752, .975, 'Larger scale', fontsize=9, weight='bold')
    witnesses, metadata = [], []
    for row, case in enumerate(cases):
        old_index = original_index[case['id']]
        ri = case['reference_stage_index']
        stages = case['all_original_stages']
        rg = stages[ri]['fundamental_group_display']['plain']
        late = next((s['index'] for s in stages[ri + 1:] if s['fundamental_group_display']['plain'] != rg), ri + 1)
        selected = [0, ri, late]
        y = .94 - (row + .5) * (.94 - .035) / len(cases)
        fig.text(.012, y, ff.LABELS[old_index], va='center', ha='left', fontsize=9)
        for col, index in enumerate(selected):
            stage = stages[index]
            counts = ff.diagram(axes[row, col], case['strip_coordinates'], case['cells'], stage['r_pico'],
                                old=stages[selected[col - 1]]['r_pico'] if col else -1,
                                count_check=stage['simplex_counts'])
            axes[row, col].set_title(f"i={index}, r={stage['r_pico'] / ff.SCALE:.3g}", fontsize=7.7, pad=1)
            witnesses.append({'case': case['id'], 'index': index, 'threshold_integer': stage['r_pico'],
                              'rendered_counts': counts, 'accepted_counts': stage['simplex_counts'][:3],
                              'drawing': 'complete projected 2-skeleton'})
        metadata.append({'id': case['id'], 'original_index': old_index, 'label': ff.LABELS[old_index],
                         'vertices': case['cells']['vertices'], 'metric': ff.METRICS[old_index],
                         'clean_stages': len(stages), 'reference_stage': ri,
                         'reference_scale': stages[ri]['r_pico'] / ff.SCALE, 'shown_stages': selected,
                         'noise_available': old_index < 4})
    files = ff.save(fig, 'clean')
    return {'files': files, 'source_sha256': sha(ff.ACCEPTED), 'panels': witnesses, 'cases': metadata,
            'all_21_panel_counts_agree_with_stored_topology': True,
            'all_memberships_use_integer_closed_metric_thresholds': True}




