import argparse
import json
from pathlib import Path

from med_jepa.e1 import LOSSES, E1Config, run_e1
from med_jepa.e1c import E1cConfig, run_e1c
from med_jepa.e3 import E3Config, run_gate, summarize
from med_jepa.probe import DEFAULT_ENCODERS, ProbeConfig, run_probe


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
    e3.add_argument("--output-dir", type=Path, default=Path("runs/e3_gate"))
    e3.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    e3.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "e3-gate":
        results = run_gate(
            E3Config(
                output_dir=args.output_dir,
                cric_dir=args.cric_dir,
                sipakmed_dir=args.sipakmed_dir,
                herlev_dir=args.herlev_dir,
                predictor_dir=args.predictor_dir,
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
