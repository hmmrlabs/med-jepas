import argparse
import json
from pathlib import Path

from med_jepa.adapter import AdapterConfig, run_adapter
from med_jepa.audit import AuditConfig, run_audit
from med_jepa.dials import ARMS, DialsConfig, run_dials
from med_jepa.e1 import LOSSES, E1Config, run_e1
from med_jepa.e1c import E1cConfig, run_e1c
from med_jepa.e3 import E3Config, run_gate, summarize
from med_jepa.e8 import report as e8_report
from med_jepa.probe import DEFAULT_ENCODERS, ProbeConfig, run_probe
from med_jepa.slide_jepa import ARMS as SLIDE_ARMS
from med_jepa.slide_jepa import SlideJepaConfig, run_slide_jepa
from med_jepa.surprise import SurpriseConfig, run_surprise


def main() -> None:
    parser = argparse.ArgumentParser(prog="medjepa")
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser(
        "probe-overlap", help="S0: zero-shot cell homomorphism in frozen encoder spaces"
    )
    probe.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="ISBI 2014 Train45Test90 folder, or the Cx22 folder holding Cx22-* and CCEDD/png_src",
    )
    probe.add_argument("--dataset", choices=["isbi14", "cx22"], default="isbi14")
    probe.add_argument("--output-dir", type=Path, default=Path("runs/s0_overlap_probe"))
    probe.add_argument("--encoders", default=",".join(DEFAULT_ENCODERS))
    probe.add_argument("--train-per-bin", type=int, default=400)
    probe.add_argument("--test-per-bin", type=int, default=200)
    probe.add_argument("--seeds", default="0,1,2")
    probe.add_argument("--device", default="cuda")
    e1 = commands.add_parser(
        "train-e1", help="E1: train a hidden-cell predictor (docs/e1-e3-plan.md)"
    )
    e1.add_argument("--data-dir", type=Path, required=True)
    e1.add_argument("--dataset", choices=["isbi14", "cx22"], default="cx22")
    e1.add_argument("--output-dir", type=Path, default=Path("runs/e1"))
    e1.add_argument("--encoder", default="google/medsiglip-448")
    e1.add_argument("--loss", choices=LOSSES, default="infonce")
    e1.add_argument("--train-per-bin", type=int, default=3000)
    e1.add_argument("--test-per-bin", type=int, default=200)
    e1.add_argument("--epochs", type=int, default=40)
    e1.add_argument("--seeds", default="0,1,2")
    e1.add_argument("--workers", type=int, default=8)
    e1.add_argument("--device", default="cuda")
    e1c = commands.add_parser(
        "train-e1c", help="E1c: fine-tune MedSigLIP's last blocks, then swap them into MedGemma"
    )
    e1c.add_argument("--data-dir", type=Path, required=True)
    e1c.add_argument("--dataset", choices=["isbi14", "cx22"], default="cx22")
    e1c.add_argument("--output-dir", type=Path, default=Path("runs/e1c"))
    e1c.add_argument("--unfreeze", type=int, default=4)
    e1c.add_argument("--guard-weight", type=float, default=1.0)
    e1c.add_argument("--steps", type=int, default=3000)
    e1c.add_argument("--batch-size", type=int, default=32)
    e1c.add_argument("--test-per-bin", type=int, default=200)
    e1c.add_argument("--readout-per-bin", type=int, default=30)
    e1c.add_argument("--seed", type=int, default=0)
    e1c.add_argument("--device", default="cuda")
    e3 = commands.add_parser(
        "e3-gate", help="E3 gate: linear probes for real cell classes on the frozen E1 predictor"
    )
    e3.add_argument("--cric-dir", type=Path)
    e3.add_argument("--sipakmed-dir", type=Path)
    e3.add_argument("--herlev-dir", type=Path)
    e3.add_argument("--predictor-dir", type=Path, default=Path("runs/e1_infonce"))
    e3.add_argument("--no-predictor", action="store_true", help="skip the E1 predictor columns")
    e3.add_argument("--tower", type=Path, help="slide-JEPA student checkpoint (E4)")
    e3.add_argument("--output-dir", type=Path, default=Path("runs/e3_gate"))
    e3.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    e3.add_argument("--device", default="cuda")
    sj = commands.add_parser(
        "train-slide-jepa", help="E4 arm 1: I-JEPA on unlabelled slides, MedSigLIP's last blocks"
    )
    sj.add_argument("--ccedd-dir", type=Path)
    sj.add_argument("--cric-dir", type=Path)
    sj.add_argument("--sipakmed-dir", type=Path)
    sj.add_argument("--output-dir", type=Path, default=Path("runs/e4_slide_jepa"))
    sj.add_argument("--steps", type=int, default=3000)
    sj.add_argument("--batch-size", type=int, default=32)
    sj.add_argument("--guard-weight", type=float, default=0.1)
    sj.add_argument("--unfreeze", type=int, default=4)
    sj.add_argument("--lr-tower", type=float, default=3e-5)
    sj.add_argument("--target", choices=["tokens", "residual"], default="tokens")
    sj.add_argument("--target-scale", type=float, nargs=2, default=[0.15, 0.2])
    sj.add_argument("--targets", type=int, default=4)
    sj.add_argument("--loss", choices=["mse", "barlow"], default="mse")
    sj.add_argument("--barlow-lambda", type=float, default=0.005)
    sj.add_argument("--arm", choices=SLIDE_ARMS, default="latent", help="E8 objective")
    sj.add_argument("--sigreg-weight", type=float, default=0.05)
    sj.add_argument("--pixel-weight", type=float, default=1.0)
    sj.add_argument("--seed", type=int, default=0)
    sj.add_argument("--device", default="cuda")
    ad = commands.add_parser(
        "e4-adapter", help="E4: a look-here token for frozen MedGemma 1.5 on CRIC, per arm"
    )
    ad.add_argument("--cric-dir", type=Path, required=True)
    ad.add_argument("--output-dir", type=Path, default=Path("runs/e4_adapter"))
    ad.add_argument(
        "--box-cache",
        action="append",
        default=[],
        metavar="ARM=NPZ",
        help="an E3 gate cache of CRIC windows at --window, giving that arm's box tokens",
    )
    ad.add_argument("--window", type=int, default=512)
    ad.add_argument("--steps", type=int, default=1000)
    ad.add_argument("--batch-size", type=int, default=8)
    ad.add_argument("--eval-every", type=int, default=250)
    ad.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ad.add_argument("--device", default="cuda")
    su = commands.add_parser(
        "e5-surprise", help="E5a: a cell's surprise given its context, as a linear-gate input"
    )
    su.add_argument("--predictor", type=Path, required=True)
    su.add_argument("--cric-dir", type=Path)
    su.add_argument("--sipakmed-dir", type=Path)
    su.add_argument("--herlev-dir", type=Path)
    su.add_argument("--output-dir", type=Path, default=Path("runs/e5a_surprise"))
    su.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    su.add_argument("--batch-size", type=int, default=64)
    su.add_argument("--device", default="cuda")
    au = commands.add_parser(
        "e7-audit", help="E7: what the slide-JEPA students lost, from the cached gate tokens"
    )
    au.add_argument("--runs-dir", type=Path, default=Path("runs"))
    au.add_argument("--cric-dir", type=Path)
    au.add_argument("--sipakmed-dir", type=Path)
    au.add_argument("--herlev-dir", type=Path)
    au.add_argument("--output-dir", type=Path, default=Path("runs/e7_audit"))
    au.add_argument(
        "--gate",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="audit these gate dirs (under --runs-dir) against frozen e3_gate, not E4 to E5b",
    )
    au.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    au.add_argument("--device", default="cuda")
    er = commands.add_parser("e8-report", help="E8: each arm against the pre-registered rule")
    er.add_argument("--runs-dir", type=Path, default=Path("runs"))
    er.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    di = commands.add_parser("e6-dials", help="E6: the indicator-light toy, measured")
    di.add_argument("--output-dir", type=Path, default=Path("runs/e6_dials"))
    di.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    di.add_argument(
        "--lights",
        nargs="+",
        default=["8:1.0", "3:0.15"],
        help="light conditions as SIZE:CONTRAST",
    )
    di.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    di.add_argument("--steps", type=int, default=4000)
    di.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "e7-audit":
        run_audit(
            AuditConfig(
                output_dir=args.output_dir,
                runs_dir=args.runs_dir,
                cric_dir=args.cric_dir,
                sipakmed_dir=args.sipakmed_dir,
                herlev_dir=args.herlev_dir,
                seeds=args.seeds,
                device=args.device,
                **(
                    {"gates": {"frozen": "e3_gate", **dict(g.split("=", 1) for g in args.gate)}}
                    if args.gate
                    else {}
                ),
            )
        )
    if args.command == "e8-report":
        out = e8_report(args.runs_dir, args.seeds)
        (args.runs_dir / "e8_report.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
    if args.command == "e6-dials":
        run_dials(
            DialsConfig(
                output_dir=args.output_dir,
                arms=args.arms,
                lights=[(int(v.split(":")[0]), float(v.split(":")[1])) for v in args.lights],
                seeds=args.seeds,
                steps=args.steps,
                device=args.device,
            )
        )
    if args.command == "train-slide-jepa":
        run_slide_jepa(
            SlideJepaConfig(
                output_dir=args.output_dir,
                ccedd_dir=args.ccedd_dir,
                cric_dir=args.cric_dir,
                sipakmed_dir=args.sipakmed_dir,
                steps=args.steps,
                batch_size=args.batch_size,
                guard_weight=args.guard_weight,
                unfreeze=args.unfreeze,
                lr_tower=args.lr_tower,
                target=args.target,
                target_scale=tuple(args.target_scale),
                targets=args.targets,
                loss=args.loss,
                barlow_lambda=args.barlow_lambda,
                arm=args.arm,
                sigreg_weight=args.sigreg_weight,
                pixel_weight=args.pixel_weight,
                seed=args.seed,
                device=args.device,
            )
        )
    if args.command == "e5-surprise":
        run_surprise(
            SurpriseConfig(
                predictor=args.predictor,
                output_dir=args.output_dir,
                cric_dir=args.cric_dir,
                sipakmed_dir=args.sipakmed_dir,
                herlev_dir=args.herlev_dir,
                seeds=args.seeds,
                batch_size=args.batch_size,
                device=args.device,
            )
        )
    if args.command == "e4-adapter":
        run_adapter(
            AdapterConfig(
                cric_dir=args.cric_dir,
                output_dir=args.output_dir,
                box_caches={k: Path(v) for k, v in (x.split("=", 1) for x in args.box_cache)},
                window=args.window,
                steps=args.steps,
                batch_size=args.batch_size,
                eval_every=args.eval_every,
                seeds=args.seeds,
                device=args.device,
            )
        )
    if args.command == "e3-gate":
        results = run_gate(
            E3Config(
                output_dir=args.output_dir,
                cric_dir=args.cric_dir,
                sipakmed_dir=args.sipakmed_dir,
                herlev_dir=args.herlev_dir,
                predictor_dir=None if args.no_predictor else args.predictor_dir,
                tower=args.tower,
                seeds=args.seeds,
                device=args.device,
            )
        )
        summary = summarize(results)
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        for key, (mean, sd) in summary.items():
            if key.endswith("/balanced_acc"):
                print(f"{key}: {mean:.3f} +- {sd:.3f}")
    if args.command == "train-e1c":
        run_e1c(
            E1cConfig(
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                dataset=args.dataset,
                unfreeze=args.unfreeze,
                guard_weight=args.guard_weight,
                steps=args.steps,
                batch_size=args.batch_size,
                test_per_bin=args.test_per_bin,
                readout_per_bin=args.readout_per_bin,
                seed=args.seed,
                device=args.device,
            )
        )
    if args.command == "train-e1":
        run_e1(
            E1Config(
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                dataset=args.dataset,
                encoder=args.encoder,
                loss=args.loss,
                train_per_bin=args.train_per_bin,
                test_per_bin=args.test_per_bin,
                epochs=args.epochs,
                seeds=[int(x) for x in args.seeds.split(",")],
                workers=args.workers,
                device=args.device,
            )
        )
    if args.command == "probe-overlap":
        run_probe(
            ProbeConfig(
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                dataset=args.dataset,
                encoders=args.encoders.split(","),
                train_per_bin=args.train_per_bin,
                test_per_bin=args.test_per_bin,
                seeds=[int(x) for x in args.seeds.split(",")],
                device=args.device,
            )
        )
