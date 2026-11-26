"""glass.ext.extend.cli: the one-call user entry point.

`glass-extend` runs production plus validation in one command (README: Usage).
It runs the two drivers as subprocesses so each stage keeps its own logs, flags
and exit codes; a validation failure never masks a production success.

`glass-extend-produce` / `glass-extend-validate` expose the drivers standalone via runpy passthrough.
"""

import argparse
import runpy
import subprocess
import sys

VALIDATION_FLAVOURS = {
    # name -> (extra validate flags, output tag)
    "uncorrected": (["--no-corrected-theory"], "uncorr"),
    "corrected": (["--corrected-theory"], "corr"),
}

MATTER_CLS_FLAGS = {
    # --matter-cls choice -> producer flags, both always explicit
    "biaskz": ["--matter-cls-biaskz", "--no-matter-cls-total"],
    "total": ["--matter-cls-total", "--no-matter-cls-biaskz"],
    "cdm": ["--no-matter-cls-biaskz", "--no-matter-cls-total"],
}


def build_parser():
    p = argparse.ArgumentParser(
        prog="glass-extend",
        description="glass.ext.extend one-call runner: production + validation.")
    p.add_argument("--sim", required=True,
                   help="base-simulation directory (e.g. data_gower/sim00230)")
    p.add_argument("--suite", default="gowerstreet",
                   choices=["gowerstreet", "gowerstreet2", "cosmogrid", "agora"],
                   help="base-simulation suite (selects the per-suite loader)")
    p.add_argument("--out", default=None,
                   help="output directory (default: auto-derived production_runs/grid_... name)")
    # physics flags, passed straight through to the producer
    p.add_argument("--nside", type=int, default=2048)
    p.add_argument("--num-shells", type=int, default=100)
    p.add_argument("--delta-chi", type=float, default=400.0)
    p.add_argument("--shift", type=float, default=1.0)
    p.add_argument("--ladder-theory", default="nonlinear",
                   choices=["linear", "nonlinear"],
                   help="theory spectra used by the ladder recipe (default nonlinear)")
    p.add_argument("--ladder-pixwin", action=argparse.BooleanOptionalAction, default=True,
                   help="imprint the pixel window on the ladder recipe (on by default)")
    p.add_argument("--ladder-window-points", type=int, default=1001,
                   help="largest number of redshift points per generated shell window "
                        "(default 1001; 0 keeps the GLASS sampling, much slower)")
    p.add_argument("--matter-cls", default="biaskz", choices=list(MATTER_CLS_FLAGS),
                   help="shell spectra: biaskz = total matter via a CAMB b(k,z) table, the "
                        "form of glass.ext.camb pull request 23 (default); total = total "
                        "matter via sqrt(R_i R_j) scaling of the pairs; cdm = cold dark "
                        "matter only")
    p.add_argument("--autocal", action=argparse.BooleanOptionalAction, default=False,
                   help="auto-calibrate A_s on the base shells (off by default: "
                        "the simulation's stated A_s is used)")
    p.add_argument("--tag", default="")
    # validation plan
    p.add_argument("--validations", default="corrected",
                   help="comma list from: %s (or 'none')" % ",".join(VALIDATION_FLAVOURS))
    p.add_argument("--theory-mode", default="class_hmcode")
    p.add_argument("--ell-cutoff", type=int, default=1500)
    p.add_argument("--skip-produce", action="store_true",
                   help="rerun validations on an existing --out directory")
    return p


def derive_output_dir(args):
    """Mirror the producer's auto-naming when --out is not given."""
    if args.out:
        out = args.out
    else:
        import os
        if getattr(args, "suite", "gowerstreet") == "cosmogrid":
            # mirror the producer: cosmogrid dirs are named by the loader's short
            # name (run_0009 -> cg0009) so the validator can recognise the suite
            from glass.ext.extend.loaders.cosmogrid import resolve as _cg_resolve
            _, sim_name = _cg_resolve(args.sim)
        elif getattr(args, "suite", "gowerstreet") == "agora":
            # mirror the producer: agora.resolve always returns the fixed short
            # name 'agora' regardless of the directory's actual basename (e.g.
            # data_agora), so the validator's --input must match that, not
            # os.path.basename(args.sim)
            from glass.ext.extend.loaders.agora import resolve as _agora_resolve
            _, sim_name = _agora_resolve(sim_dir=args.sim)
        else:
            sim_name = os.path.basename(os.path.normpath(args.sim))
        # the suite always leads the name, mirroring the producer
        parts = [getattr(args, "suite", "gowerstreet"),
                 f"grid_{args.nside}", f"dchi{int(args.delta_chi)}", f"sh{args.num_shells}"]
        if args.shift != 1.0:
            parts.append(f"shift{args.shift}")
        out = "production_runs/" + "_".join(parts + [sim_name])
    if args.tag:
        out = out if out.endswith(args.tag) else f"{out}_{args.tag}"
    return out


def build_plan(args):
    """Pure: turn parsed args into the ordered list of subprocess argv lists."""
    plan = []
    py = sys.executable
    if not args.skip_produce:
        cmd = [py, "-m", "glass.ext.extend.produce",
               "--sim-dir", args.sim,
               "--nside", str(args.nside),
               "--num-shells", str(args.num_shells),
               "--delta-chi", str(args.delta_chi),
               "--shift", str(args.shift)]
        if getattr(args, "suite", "gowerstreet") != "gowerstreet":
            cmd += ["--suite", args.suite]
        # recipe flags are always passed explicitly, so the producer's log
        # records the full recipe
        cmd += ["--ladder-theory", args.ladder_theory,
                "--ladder-pixwin" if args.ladder_pixwin else "--no-ladder-pixwin",
                "--ladder-window-points", str(args.ladder_window_points),
                *MATTER_CLS_FLAGS[args.matter_cls],
                "--autocal" if args.autocal else "--no-autocal"]
        if args.tag:
            cmd += ["--tag", args.tag]
        if args.out:
            cmd += ["--out", args.out]
        plan.append(("produce", cmd))

    out_dir = derive_output_dir(args)
    if args.validations.strip().lower() != "none":
        for name in [v.strip() for v in args.validations.split(",") if v.strip()]:
            if name not in VALIDATION_FLAVOURS:
                raise SystemExit(f"glass-extend: unknown validation flavour '{name}' "
                                 f"(choose from {', '.join(VALIDATION_FLAVOURS)})")
            extra, tag = VALIDATION_FLAVOURS[name]
            cmd = [py, "-m", "glass.ext.extend.validate",
                   "--input", out_dir,
                   "--theory-mode", args.theory_mode,
                   "--ell-cutoff", str(args.ell_cutoff),
                   "--tag", tag] + extra
            if getattr(args, "suite", "gowerstreet") != "gowerstreet":
                cmd += ["--suite", args.suite]
            plan.append((f"validate[{name}]", cmd))
    return plan


def main(argv=None):
    args = build_parser().parse_args(argv)
    plan = build_plan(args)
    print(f"glass-extend: {len(plan)} stages planned")
    for stage, cmd in plan:
        print(f"glass-extend: --- {stage} ---")
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"glass-extend: stage '{stage}' failed (exit {rc}); stopping here. "
                  f"Completed stages are preserved.", file=sys.stderr)
            return rc
    print("glass-extend: all stages complete")
    return 0


def produce_passthrough():
    """Console entry `glass-extend-produce`: run the producer with sys.argv passthrough."""
    runpy.run_module("glass.ext.extend.produce", run_name="__main__")


def validate_passthrough():
    """Console entry `glass-extend-validate`: run the validator with sys.argv passthrough."""
    runpy.run_module("glass.ext.extend.validate", run_name="__main__")


if __name__ == "__main__":
    sys.exit(main())
