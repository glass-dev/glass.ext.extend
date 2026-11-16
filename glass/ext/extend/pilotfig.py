"""glass.ext.extend.pilotfig: aggregate pilot validation figures across a batch of runs.

Package entry point `glass-extend-pilotfig`. One command takes a list of run directories
and produces C_ell ratio figures against a chosen benchmark:

  --target corrected     CLASS benchmark x pixwin^2 + Born-weighted base shot
                         noise (default; see glass.ext.extend.corrections)
  --target theory        continuous CLASS benchmark, computed per run from its
                         own cosmology_used.txt

Figures (--figures, comma list):
  ma       single-panel moving-average mean ± 1σ across sims
  ma_sims  ma + individual sims coloured by σ₈
  panels   two-panel log-binned + MA diagnostic

Example:
  glass-extend-pilotfig production_runs/gowerstreet_grid_2048_dchi400_sh100_sim0* \
      --target theory --figures ma,ma_sims --out-dir figs_pilot
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import healpy as hp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# MNRAS style: 9pt Times, figures built at final printed width
# (textwidth ~7.0 in).
plt.rcParams.update({'font.family': 'serif',
                     'font.serif': ['Times New Roman', 'Nimbus Roman', 'STIXGeneral'],
                     'mathtext.fontset': 'stix', 'font.size': 9,
                     'axes.labelsize': 9, 'xtick.labelsize': 9,
                     'ytick.labelsize': 9, 'legend.fontsize': 9})


def build_parser():
    p = argparse.ArgumentParser(
        prog="glass-extend-pilotfig",
        description="Aggregate pilot validation figures across a batch of runs.")
    p.add_argument("runs", nargs="+",
                   help="run directories (each with kappa_map_*.fits + cosmology_used.txt)")
    p.add_argument("--target", choices=["corrected", "theory"],
                   default="corrected",
                   help="benchmark: corrected CLASS theory (x pixwin^2 + shot "
                        "noise, default) or raw continuous CLASS theory")
    p.add_argument("--suite", choices=["gowerstreet", "cosmogrid"],
                   default="gowerstreet",
                   help="base-simulation suite (shot-noise term of the corrected "
                        "benchmark)")
    p.add_argument("--figures", default="ma,ma_sims",
                   help="comma list from: ma, ma_sims, panels")
    p.add_argument("--out-dir", default=".", help="output directory")
    p.add_argument("--prefix", default="pilot_validation",
                   help="output filename prefix")
    p.add_argument("--ell-min", type=int, default=20)
    p.add_argument("--ell-max", type=int, default=1500)
    p.add_argument("--window", type=int, default=200, help="moving-average window")
    p.add_argument("--n-show", type=int, default=10,
                   help="ma_sims: number of individual sims to draw")
    p.add_argument("--select", choices=["spread", "best"], default="spread",
                   help="ma_sims sim selection: even σ₈ coverage or smallest |bias|")
    return p


# ------------------------------------------------------------------ benchmarks

def load_theory_class(run_dir, lmax):
    """Continuous CLASS benchmark from the run's own cosmology_used.txt."""
    from classy import Class
    raw = {}
    for line in (run_dir / 'cosmology_used.txt').read_text().splitlines():
        if ':' in line and not line.startswith('-'):
            k, v = line.split(':', 1)
            raw[k.strip()] = v.strip()

    params = {
        'H0':            float(raw['h']) * 100.0,
        'Omega_b':       float(raw['omega_b']),
        'Omega_cdm':     float(raw['omega_cdm']),
        'A_s':           float(raw['Final calibrated A_s']),
        'n_s':           float(raw['n_s']),
        'tau_reio':      float(raw['tau']),
        'N_ur':          0.0,
        'N_ncdm':        1,
        'deg_ncdm':      3,
        'm_ncdm':        float(raw['mnu']) / 3,
        'T_ncdm':        0.71611,
        'w0_fld':        float(raw['w0']),
        'wa_fld':        0.0,
        'Omega_Lambda':  0,
        'non linear':    'hmcode',
        'output':        'tCl lCl mPk',
        'lensing':       'yes',
        'l_max_scalars': lmax + 500,
        'P_k_max_h/Mpc': 10.0,
    }
    cosmo = Class()
    cosmo.set(params)
    cosmo.compute()
    cl_pp = cosmo.raw_cl(lmax + 1)['pp']
    cosmo.struct_cleanup()
    cosmo.empty()
    ells = np.arange(lmax + 1)
    return 0.25 * (ells * (ells + 1)) ** 2 * cl_pp[:lmax + 1]


# ------------------------------------------------------------------ statistics

def uniform_ma_ratio(cl_measured, cl_theory, ells, ell_min, ell_max, window):
    mask_ext = (ells >= ell_min) & (ells <= ell_max + window) & (cl_theory > 1e-20)
    ells_ext = ells[mask_ext]
    ratio_ext = cl_measured[mask_ext] / cl_theory[mask_ext]
    kernel = np.ones(window) / window
    ma = np.convolve(ratio_ext, kernel, mode='valid')
    ma_ells = ells_ext[:len(ma)]
    sci = ma_ells <= ell_max
    return ma_ells[sci], ma[sci]


def log_bin_ratio(cl_measured, cl_theory, ells, edges):
    mask = (ells >= edges[0]) & (ells <= edges[-1]) & (cl_theory > 1e-20)
    ells_m = ells[mask]
    ratio = cl_measured[mask] / cl_theory[mask]
    binned = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        in_bin = (ells_m >= edges[i]) & (ells_m < edges[i + 1])
        if in_bin.sum() > 0:
            binned[i] = np.mean(ratio[in_bin])
    return binned


def sim_name_of(run_dir):
    m = re.search(r'(sim\d+|cg\d+)', run_dir.name)
    return m.group(1) if m else run_dir.name


def load_all(args):
    results, missing = [], []
    lmax = args.ell_max + args.window   # all statistics live below this
    n_bins = 15
    edges = np.geomspace(args.ell_min, args.ell_max, n_bins + 1)
    for rd in args.runs:
        run_dir = Path(rd)
        sim = sim_name_of(run_dir)
        fits = sorted(run_dir.glob('kappa_map_*.fits'))
        if not fits or not (run_dir / 'cosmology_used.txt').exists():
            missing.append(sim)
            continue
        print(f'  {sim}: loading...', end=' ', flush=True)
        kappa = hp.read_map(str(fits[0]))
        cl_bench = load_theory_class(run_dir, lmax)
        if args.target == 'corrected':
            from glass.ext.extend.corrections import corrected_benchmark
            cl_bench, _ = corrected_benchmark(
                cl_bench, hp.get_nside(kappa), str(run_dir),
                suite=args.suite, warn=lambda m: print(f'({sim}: {m})', end=' '))
        ells = np.arange(lmax + 1)
        cl_meas = np.array(hp.anafast(kappa, lmax=lmax))
        ma_ells, ma_rat = uniform_ma_ratio(cl_meas, cl_bench, ells,
                                           args.ell_min, args.ell_max, args.window)
        bin_ratio = log_bin_ratio(cl_meas, cl_bench, ells, edges)
        txt = (run_dir / 'cosmology_used.txt').read_text()
        m_s8 = re.search(r'Final calibrated σ_8:\s*([\d.]+)', txt)
        results.append({'sim': sim,
                        's8': float(m_s8.group(1)) if m_s8 else np.nan,
                        'bin_cents': np.sqrt(edges[:-1] * edges[1:]),
                        'bin_ratio': bin_ratio,
                        'ma_ells': ma_ells, 'ma_ratio': ma_rat})
        print('done')
    if missing:
        print(f'\nMissing (skipped): {missing}')
    return results


def stack_ma(results):
    ref_ells = results[0]['ma_ells']
    all_ma = np.stack([np.interp(ref_ells, r['ma_ells'], r['ma_ratio'],
                                 left=np.nan, right=np.nan) for r in results])
    mean_ma = np.nanmean(all_ma, axis=0)
    if len(results) > 1:
        std_ma = np.nanstd(all_ma, axis=0, ddof=1)
    else:
        std_ma = np.zeros_like(mean_ma)
    return ref_ells, all_ma, mean_ma, std_ma


# ------------------------------------------------------------------ figures

BLUE = '#0072B2'


def _ratio_ylabel(args, ma=False):
    base = r'$C_\ell^{\rm meas} / C_\ell^{\rm theory}$'
    return base + (rf' (moving average, window $={args.window}$)' if ma else '')


def _bench_line(args):
    if args.target == 'corrected':
        return 'Theory (CLASS HMcode-2020)'
    return 'Theory (CLASS HMcode-2020)'


def _style_ratio_axis(ax, args):
    ax.axhline(1.0, color='black', lw=0.8)
    ax.axhline(1.01, color='#999999', lw=1.2, ls='--', alpha=0.8)
    ax.axhline(0.99, color='#999999', lw=1.2, ls='--', alpha=0.8)
    ax.fill_between([args.ell_min, args.ell_max], 0.99, 1.01, color=BLUE, alpha=0.04)
    ax.set_xscale('log')
    ax.set_xlim(args.ell_min, args.ell_max)
    ax.set_ylim(0.96, 1.04)
    ax.set_xlabel(r'Multipole $\ell$')
    ax.grid(True, alpha=0.25, which='both')


def _sims_label(n):
    return f'Mean ({n} sim{"s" if n > 1 else ""})'


def bias_stats(all_ma):
    """Mean bias and its standard error, in per cent.

    Each sim's bias is its moving-average ratio averaged over ell, minus 1; the
    quoted bias is the mean over sims and the uncertainty is the standard error
    of that mean (std over sims / sqrt(n)). Also returns the ell-averaged 1-sigma
    scatter between sims (the band half-width), which is printed to stdout but
    not shown in the box.
    """
    per_sim = (np.nanmean(all_ma, axis=1) - 1) * 100
    n = per_sim.size
    mean_bias = float(np.mean(per_sim))
    sem = float(np.std(per_sim, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    scatter = (float(np.nanmean(np.nanstd(all_ma, axis=0, ddof=1))) * 100
               if n > 1 else np.nan)
    return mean_bias, sem, scatter


def _bias_box(ax, all_ma):
    mean_bias, sem, scatter = bias_stats(all_ma)
    n = all_ma.shape[0]
    if n > 1:
        txt = f'bias = ${mean_bias:+.2f}\\% \\pm {sem:.2f}\\%$'
        print(f'  bias {mean_bias:+.3f}% +- {sem:.3f}% (s.e.m., n={n}); '
              f'ell-averaged 1-sigma scatter {scatter:.3f}%')
    else:
        txt = f'bias = ${mean_bias:+.2f}\\%$ ($n=1$)'
    ax.text(0.97, 0.05, txt,
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))


def fig_ma(results, args, out):
    ref_ells, all_ma, mean_ma, std_ma = stack_ma(results)
    n = len(results)
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(ref_ells, mean_ma, color=BLUE, lw=2.0, label=_sims_label(n))
    ax.fill_between(ref_ells, mean_ma - std_ma, mean_ma + std_ma,
                    color=BLUE, alpha=0.25,
                    label=r'$\pm1\sigma$' if n > 1 else '_nolegend_')
    _style_ratio_axis(ax, args)
    _bias_box(ax, all_ma)
    ax.set_ylabel(_ratio_ylabel(args, ma=True))
    ax.legend(title=f'vs {_bench_line(args)}', framealpha=0.9,
              loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {out}')


def fig_ma_sims(results, args, out):
    ref_ells, all_ma, mean_ma, std_ma = stack_ma(results)
    n = len(results)
    n_show = min(args.n_show, n)
    if args.select == 'best':
        score = [abs(np.nanmean(all_ma[i]) - 1) for i in range(n)]
        idx = list(np.argsort(score)[:n_show])
    else:  # even sigma_8 coverage
        order = np.argsort([r['s8'] for r in results])
        idx = list(order[np.linspace(0, n - 1, n_show).astype(int)])
    chosen = [results[i] for i in idx]
    print("  show-sims (%s): %s" % (args.select,
          ', '.join(f"{r['sim']}(s8={r['s8']:.2f})" for r in chosen)))

    s8s = [r['s8'] for r in chosen]
    norm = plt.Normalize(min(s8s), max(s8s)) if len(set(s8s)) > 1 else plt.Normalize(0, 1)
    cmap = plt.cm.viridis
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for r in chosen:
        ax.plot(r['ma_ells'], r['ma_ratio'], color=cmap(norm(r['s8'])),
                lw=1.1, alpha=0.85, zorder=2)
    ax.fill_between(ref_ells, mean_ma - std_ma, mean_ma + std_ma,
                    color=BLUE, alpha=0.15, zorder=1, label=fr'$\pm1\sigma$ ({n} sims)' if n > 1 else '_nolegend_')
    ax.plot(ref_ells, mean_ma, color=BLUE, lw=2.6, zorder=4, label=_sims_label(n))
    _style_ratio_axis(ax, args)
    _bias_box(ax, all_ma)
    ax.set_ylabel(_ratio_ylabel(args, ma=True))
    ax.legend(title=f'vs {_bench_line(args)}', framealpha=0.9,
              loc='upper right', fontsize=8)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label(rf'$\sigma_8$ ({len(chosen)} of {n} sims)')
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {out}')


def fig_panels(results, args, out):
    ref_ells, all_ma, mean_ma, std_ma = stack_ma(results)
    n = len(results)
    all_bins = np.stack([r['bin_ratio'] for r in results])
    mean_bin = np.nanmean(all_bins, axis=0)
    std_bin = (np.nanstd(all_bins, axis=0, ddof=1) if n > 1
               else np.zeros_like(mean_bin))
    cents = results[0]['bin_cents']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(cents, mean_bin, color=BLUE, lw=2.0, label=_sims_label(n))
    ax1.fill_between(cents, mean_bin - std_bin, mean_bin + std_bin,
                     color=BLUE, alpha=0.25, label=r'$\pm1\sigma$')
    _style_ratio_axis(ax1, args)
    ax1.set_ylabel(_ratio_ylabel(args))
    ax1.legend(framealpha=0.9, loc='upper right', fontsize=8)

    ax2.plot(ref_ells, mean_ma, color=BLUE, lw=2.0, label=_sims_label(n))
    ax2.fill_between(ref_ells, mean_ma - std_ma, mean_ma + std_ma,
                     color=BLUE, alpha=0.25, label=r'$\pm1\sigma$')
    _style_ratio_axis(ax2, args)
    _bias_box(ax2, all_ma)
    ax2.set_ylabel(_ratio_ylabel(args, ma=True))
    ax2.legend(title=f'vs {_bench_line(args)}', framealpha=0.9,
               loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {out}')


FIGURES = {'ma': fig_ma, 'ma_sims': fig_ma_sims, 'panels': fig_panels}


def main(argv=None):
    args = build_parser().parse_args(argv)
    wanted = [f.strip() for f in args.figures.split(',') if f.strip()]
    for f in wanted:
        if f not in FIGURES:
            sys.exit(f"glass-extend-pilotfig: unknown figure '{f}' "
                     f"(choose from {', '.join(FIGURES)})")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.target

    print(f'=== glass-extend-pilotfig: {len(args.runs)} runs, target={suffix}, '
          f'figures={",".join(wanted)} ===\n')
    results = load_all(args)
    if not results:
        sys.exit('glass-extend-pilotfig: no usable runs found')
    for f in wanted:
        FIGURES[f](results, args, out_dir / f'{args.prefix}_{suffix}_{f}.png')
    print('Done')
    return 0


if __name__ == '__main__':
    sys.exit(main())
