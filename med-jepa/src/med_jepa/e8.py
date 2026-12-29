"""E8: four objectives on the E4b setup, read against the pass rule fixed in docs/e1-e3-plan.md.

Each (arm, pretraining seed) has a training dir `e8_<arm>_s<seed>` and an E3 gate dir
`e8_<arm>_s<seed>_gate`; the E7 audit over all of them (`e8_audit`) gives the meanpool Herlev
transfer. Every gate number is first averaged over the 3 split seeds. An arm's score is the mean
over its pretraining seeds, and its spread is the larger of the sd over pretraining seeds and the
frozen tower's sd over split seeds.

    CRIC     best window's box tokens, 6 classes: pass if arm - frozen > spread
    Herlev   meanpool transfer (E7 H1 held): pass if arm >= frozen - spread
"""

import json
from pathlib import Path

import numpy as np

ARMS = {"mse": "latent", "self_sigreg": "self_sigreg", "mse_pixels": "mse_pixels", "mim": "mim"}
WINDOWS = (256, 384, 512)


def cric_box(summary: dict, window: int) -> tuple[float, float]:
    mean, sd = summary[f"cric/w{window}/multiclass/box/balanced_acc"]
    return float(mean), float(sd)


def report(runs_dir: Path, seeds: list[int], audit: str = "e8_audit") -> dict:
    frozen_gate = json.loads((runs_dir / "e3_gate" / "summary.json").read_text())
    f_cric = max((cric_box(frozen_gate, w) + (w,) for w in WINDOWS), key=lambda t: t[0])
    audit_path = runs_dir / audit / "summary.json"
    audit_sum = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    herlev_key = "probes/herlev_transfer/meanpool"
    f_herlev = audit_sum.get(f"frozen/{herlev_key}")
    out: dict = {
        "frozen": {
            "cric_box": {"mean": f_cric[0], "split_sd": f_cric[1], "window": f_cric[2]},
            "herlev_meanpool": f_herlev and {"mean": f_herlev[0], "split_sd": f_herlev[1]},
        }
    }
    for arm in ARMS:
        runs = []
        for seed in seeds:
            name = f"e8_{arm}_s{seed}"
            path = runs_dir / f"{name}_gate" / "summary.json"
            if not path.exists():
                continue
            train = json.loads((runs_dir / name / "results.json").read_text())
            runs.append(
                {
                    "seed": seed,
                    "gate": json.loads(path.read_text()),
                    "herlev": audit_sum.get(f"{name}/{herlev_key}"),
                    "drift": train.get("token_cosine_to_original"),
                    "rank_residual": train.get("rank_residual_student"),
                }
            )
        if not runs:
            continue
        by_window = {w: [cric_box(r["gate"], w)[0] for r in runs] for w in WINDOWS}
        best = max(WINDOWS, key=lambda w: np.mean(by_window[w]))
        score, sd = float(np.mean(by_window[best])), float(np.std(by_window[best]))
        spread = max(sd, f_cric[1])
        row: dict = {
            "seeds": [r["seed"] for r in runs],
            "cric_box": {
                "window": best,
                "per_seed": by_window[best],
                "mean": score,
                "seed_sd": sd,
                "spread": spread,
                "gain": score - f_cric[0],
                "pass": score - f_cric[0] > spread,
            },
            "drift": [r["drift"] for r in runs],
            "rank_residual": [r["rank_residual"] for r in runs],
        }
        herlev = [r["herlev"][0] for r in runs if r["herlev"]]
        if f_herlev and len(herlev) == len(runs):
            h, hsd = float(np.mean(herlev)), float(np.std(herlev))
            hspread = max(hsd, f_herlev[1])
            row["herlev_meanpool"] = {
                "per_seed": herlev,
                "mean": h,
                "seed_sd": hsd,
                "spread": hspread,
                "change": h - f_herlev[0],
                "pass": h >= f_herlev[0] - hspread,
            }
            row["pass"] = row["cric_box"]["pass"] and row["herlev_meanpool"]["pass"]
        out[arm] = row
    return out
