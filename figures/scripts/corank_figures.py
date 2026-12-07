#!/usr/bin/env python3
"""Read sealed production corank tables and render two report figures.

This is a reporting adapter, not a corank solver. Each original-stage table is
recovered through the certified block locator. Signed interval coefficients are
computed by integer Mobius inversion and checked by reconstructing every
original interval. The independently executed Morse table must agree first.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parents[1]
PROTOTYPES = ('circle-cycle-24', 'sphere-mesh-42', 'torus-flat-4x8',
              'wedge-cycles-24-sphere-12')
ANALYTIC_IDS = ('projective-plane-11', 'klein-bottle-14',
                'projective-plane-wedge-circle-14', 'projective-plane-times-circle-44',
                'moore-3-55', 'moore-3-wedge-circle-58')
TITLES = (r'$S^1$ (24 points)', r'$S^2$ (42 points)',
          r'$T^2$ (32 points)', r'$W$ (58 points)')
BLUE, ORANGE, RED = '#235e83', '#c47723', '#c12c40'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_table(result):
    n = len(result['scales'])
    blocks = result['diagram']['blocks']
    block_table = np.zeros((len(blocks), len(blocks)), dtype=np.int16)
    assert len(result['pairs']) == len(blocks) * (len(blocks) + 1) // 2
    for pair in result['pairs']:
        block_table[pair['source_block'], pair['target_block']] = pair['corank']
    locator = np.asarray(result['diagram']['locator'], dtype=np.int32)
    assert len(locator) == n
    table = block_table[locator[:, None], locator[None, :]]
    assert np.array_equal(np.diag(table), result['stage_coranks'])
    return table


def invert(table, scales):
    """Return coefficients of [birth, death), with death n meaning infinity."""
    n = len(scales)
    extended = np.zeros((n + 1, n + 1), dtype=np.int16)
    extended[1:, :n] = table
    coefficients = np.triu(extended[1:, :n] - extended[:-1, :n]
                          - extended[1:, 1:] + extended[:-1, 1:])
    recovered = np.cumsum(np.cumsum(coefficients, axis=0)[:, ::-1], axis=1)[:, ::-1]
    assert np.array_equal(np.triu(recovered), np.triu(table))
    bars = []
    for birth, death_minus_one in np.argwhere(coefficients):
        birth, death = int(birth), int(death_minus_one) + 1
        bars.append({'birth_stage': birth, 'death_stage': death if death < n else None,
                     'birth_scale_pico': scales[birth],
                     'death_scale_pico': scales[death] if death < n else None,
                     'coefficient': int(coefficients[birth, death_minus_one])})
    return bars




def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.titlesize': 9, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.6, 'pdf.fonttype': 42,
                         'savefig.facecolor': 'white'})


def save(fig, stem):
    fig.savefig(OUT / 'figures' / f'{stem}.pdf', metadata={"Title": None, "Author": None, "Creator": None, "Producer": None, "CreationDate": None, "ModDate": None})
    fig.savefig(OUT / 'figures' / f'{stem}.png', dpi=180)
    plt.close(fig)


def draw_stage(cases):
    fig, axes = plt.subplots(4, 2, figsize=(6.3, 4.7))
    fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.96, hspace=1.0, wspace=.25)
    for index, case in enumerate(cases):
        ax = axes[index // 2, index % 2]
        stages = np.arange(case['stages'])
        color = ORANGE if case['noisy'] else BLUE
        ax.step(stages, case['stage_coranks'], where='post', color=color, linewidth=1.3)
        ax.set_xlim(0, case['stages'] - 1)
        ax.set_ylim(-.3, max(case['max_corank'] + .7, 1.5))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.grid(axis='y', color='#dddddd', linewidth=.45)
        status = 'noise' if case['noisy'] else 'clean'
        ax.set_title(f"{case['title']} - {status}; {case['stages']} filtration values", loc='left', pad=3, fontsize=8)
        ax.set_xlabel(r'Filtration value index $i$', labelpad=1, fontsize=7.5)
        ax.set_ylabel(r'$\operatorname{corank}(X)(i,i)$', labelpad=1, fontsize=7.5)
        ax.tick_params(labelsize=7.5, pad=1, length=2.5)
    save(fig, 'corank-stages')


def draw_bars(cases):
    fig, axes = plt.subplots(4, 2, figsize=(6.3, 6.6))
    fig.subplots_adjust(left=.055, right=.985, bottom=.12, top=.965, hspace=.68, wspace=.22)
    for index, case in enumerate(cases):
        ax = axes[index // 2, index % 2]
        bars = sorted(case['signed_bars'], key=lambda b: (b['coefficient'] >= 0,
                      b['birth_stage'], b['death_stage'] or case['stages']))
        for row, bar in enumerate(bars):
            death = bar['death_stage'] if bar['death_stage'] is not None else case['stages'] - 1
            ax.hlines(row, bar['birth_stage'], death,
                      color=RED if bar['coefficient'] < 0 else BLUE, linewidth=2.2)
            if abs(bar['coefficient']) != 1:
                ax.annotate(f"{bar['coefficient']:+d}", (death, row), xytext=(3, 1),
                            textcoords='offset points', fontsize=8,
                            color=RED if bar['coefficient'] < 0 else BLUE, fontweight='bold')
        if not bars:
            ax.text(.5, .5, 'No nonzero bars', ha='center', va='center',
                    transform=ax.transAxes, color='#777777', fontsize=8)
        ax.set_xlim(0, case['stages'] - 1)
        ax.set_ylim(max(len(bars) - .3, .7), -1.3 if case['negative_bars'] else -.7)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.grid(axis='x', color='#e2e2e2', linewidth=.45)
        status = 'noise' if case['noisy'] else 'clean'
        ax.set_title(f"{case['title']} - {status}", loc='left', pad=5)
        ax.set_xlabel(r'Filtration value index $i$', labelpad=1)
        for label_index, bar in enumerate(bar for bar in bars if bar['coefficient'] < 0):
            death_label = bar['death_stage'] if bar['death_stage'] is not None else r'\infty'
            label = rf"$[{bar['birth_stage']},{death_label})$: ${bar['coefficient']}$"
            ax.text(.37, .94 - .13 * label_index, label, color=RED, fontsize=8,
                    transform=ax.transAxes, ha='left', va='top', fontweight='bold')
    save(fig, 'corank-signed-bars')


def draw_extra(analytic):
    """Six analytic 0/1 curves, for a compact additional report panel."""
    assert tuple(case['id'] for case in analytic) == ANALYTIC_IDS
    titles = (r'$\mathbb{RP}^2$', r'$K$', r'$\mathbb{RP}^2\vee S^1$',
              r'$\mathbb{RP}^2\times S^1$', r'$M_3$', r'$M_3\vee S^1$')
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 1.78))
    fig.subplots_adjust(left=.055, right=.99, bottom=.19, top=.86, hspace=1.15, wspace=.31)
    for ax, case, title in zip(axes.flat, analytic, titles):
        values = case['stage_coranks']
        ax.step(range(len(values)), values, where='post', color=BLUE, linewidth=1.1)
        ax.set_xlim(0, len(values) - 1)
        ax.set_ylim(-.1, 1.15)
        ax.set_yticks([0, 1])
        ax.set_xticks(sorted({0, (len(values) - 1) // 2, len(values) - 1}))
        ax.tick_params(labelsize=7.5, pad=1, length=2.5)
        ax.set_title(title, fontsize=8, pad=2, loc='left')
        ax.grid(axis='y', color='#dddddd', linewidth=.4)
    fig.text(.5, .015, r'Filtration value index $i$', ha='center', fontsize=7.5)
    save(fig, 'corank-clean-extra')






