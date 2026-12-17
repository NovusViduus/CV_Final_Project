"""Make the two figures from the test split, including an unpaired real example."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

INK = '#142d46'
BLUE = '#3468a1'
TEAL = '#00796f'
ORANGE = '#c95321'


def panel(ax, title):
    ax.set_title(title, loc='left', fontweight='bold', fontsize=11, color=INK, pad=7)
    ax.tick_params(length=0, pad=5, labelsize=9, colors=INK)
    ax.grid(axis='y', color='#d7e2e6', linewidth=.65)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side == 'bottom')
        spine.set_color('#a4b4b9')


def save(fig, path):
    for suffix in ('.pdf', '.png'):
        fig.savefig(path.with_suffix(suffix), dpi=220, bbox_inches='tight', pad_inches=.1)
    plt.close(fig)


def make_figures(out, wl, example, roughness, metrics):
    info = metrics['example']
    # Plot in wavelength order. Keep NaNs in the traces so gaps break the lines.
    order = np.argsort(wl)
    x = wl[order]
    clean, styled, real = example[:, order]
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.13, hspace=.42)
    panel(a, f"A   ABC simulation {info['abc']}")
    panel(b, f"B   JWST reference  ·  {info['planet']}")
    a.plot(x, clean, color=BLUE, lw=1.9, label='Before')
    a.plot(x, styled, 'o-', ms=3.3, color=ORANGE, lw=1.2, label='After GAN')
    b.plot(x, real, 'o-', ms=3.3, color=TEAL, lw=1.2)
    a.legend(frameon=False, ncol=2, loc='lower right', bbox_to_anchor=(1.03, .99),
             fontsize=9, columnspacing=1.1, handlelength=1.5, handletextpad=.5)
    both = np.isfinite(clean)
    a.set_xlim(x[both].min() - .12, x[both].max() + .12)
    fig.supylabel('Transit depth  (z score)', fontsize=10, color=INK, x=.025)
    b.set_xlabel('Wavelength  (µm)', fontsize=10, color=INK, labelpad=6)
    save(fig, out / 'before_after')

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.1, 3.45), gridspec_kw={'wspace': .38})
    panel(left, 'A   Spectral roughness')
    panel(right, 'B   Top-1 retrieval')
    for key, name, color in [('clean', 'ABC', BLUE), ('noisy', 'ABC + noise', '#737887'),
                             ('gan', 'After GAN', ORANGE), ('jwst', 'JWST', TEAL)]:
        v = np.sort(roughness[key])
        left.step(v, np.arange(1, len(v) + 1) / len(v), where='post', label=name,
                  color=color, lw=1.8, ls='--' if key == 'noisy' else '-')
    left.legend(frameon=False, fontsize=8.5, loc='upper left', handlelength=1.6)
    left.set_xlabel('RMS change between adjacent bins', color=INK, fontsize=9)
    left.set_ylabel('Cumulative share', color=INK, fontsize=9)
    abc, repeat = metrics['abc_match_32'], metrics.get('jwst_archive')
    tests = [abc] + ([repeat] if repeat else [])
    x = np.arange(len(tests))
    for j, (k, name, color) in enumerate([('raw', 'Raw', BLUE), ('encoder', 'Encoder', TEAL),
                                          ('combined', 'Combined', ORANGE)]):
        vals = [abc[k]] + ([repeat[k] / repeat['queries']] if repeat else [])
        bars = right.bar(x + (j - 1) * .25, vals, .22, color=color, label=name)
        right.bar_label(bars, labels=[f'{v:.0%}' for v in vals], fontsize=8, padding=3, color=INK)
    labels = [f"ABC, 32 candidates\n{abc['queries']:,} queries"]
    if repeat:
        labels.append(f"JWST archive\n{repeat['queries']} queries")
    right.set_xticks(x, labels)
    right.set_ylim(0, 1.15)
    right.legend(frameon=False, fontsize=8.5, loc='upper center', ncol=3,
                 columnspacing=1.2, handlelength=1.1)
    for ax in (left, right):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, out / 'diagnostics')
