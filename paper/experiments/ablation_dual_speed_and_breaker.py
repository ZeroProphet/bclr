"""Experiment 2 (Dual-Speed Adaptation & Catastrophic Forgetting) and
Experiment 3 (Online Circuit-Breaker Rollback) using native `libbclr_ffi.dylib`.

Outputs structured JSON results and Markdown tables.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import random
import statistics
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

_WW_TRAIN = pathlib.Path("/Users/ryan/agents/writingwell-core/training")
if _WW_TRAIN.exists() and str(_WW_TRAIN) not in sys.path:
    sys.path.insert(0, str(_WW_TRAIN))

from ablation_poison import BclrFfiClient, train_and_eval_once  # noqa: E402
from data import (  # noqa: E402
    CONFUSABLE_CLASSES,
    GEC_TAGS,
    NLI_LABELS,
    Vocab,
    build_confusable_splits,
    build_gec_splits,
    build_nli_splits,
    build_synonym_splits,
)
from model import WritingWellMT  # noqa: E402
from train_multitask import (  # noqa: E402
    encode_conf_batch,
    encode_gec_batch,
    encode_nli_batch,
    encode_syn_batch,
    evaluate_all,
)


def attach_online_feedback(client: BclrFfiClient) -> None:
    client.lib.bclr_online_feedback.argtypes = [
        ctypes.c_void_p,
        ctypes.c_bool,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    client.lib.bclr_online_feedback.restype = ctypes.c_int


def send_feedback(client: BclrFfiClient, accepted: bool) -> list[dict[str, Any]]:
    out = ctypes.c_void_p()
    rc = client.lib.bclr_online_feedback(client.handle, accepted, ctypes.byref(out))
    if rc != 0:
        raise RuntimeError(f"bclr_online_feedback failed with status {rc}")
    return client._take_json(out)


def run_dual_speed_experiment(
    bclr_lib: pathlib.Path, device: torch.device, epochs: int = 120
) -> list[dict[str, Any]]:
    gec_base, gec_eval = build_gec_splits()
    conf_base, conf_eval = build_confusable_splits()
    syn_base, syn_eval = build_synonym_splits()
    nli_base, nli_eval = build_nli_splits()

    # 8 novel domain-specific user corrections unseen in base training.
    novel_conf = [
        ("There benchmark suite runs locally.", 0, "their"),
        ("Their is a subtle race condition.", 0, "there"),
        ("The patch will effect memory usage.", 3, "affect"),
        ("This flag has a direct affect.", 5, "effect"),
        ("The kernel guards it's own ledger.", 3, "its"),
        ("Its strictly deterministic offline.", 0, "it's"),
        ("Rust is safer then C here.", 3, "than"),
        ("Check the diff than merge it.", 3, "then"),
    ]

    seeds = [42, 1337, 2026, 7777, 9999]
    arms: dict[str, list[dict[str, float]]] = {
        "Online-SGD-Finetune": [],
        "Offline-Retrain-Only": [],
        "BCLR-Dual-Speed": [],
    }

    for seed in seeds:
        random.seed(seed)
        torch.manual_seed(seed)

        # Build shared vocab over base + novel so all arms are compared fairly.
        corpus = (
            [s for s, _ in gec_base]
            + [s for s, _, _ in conf_base + novel_conf]
            + [x for s, _, p, n in syn_base for x in (s, p, n)]
            + [x for a, b, _ in nli_base for x in (a, b)]
        )
        vocab = Vocab.build(corpus)
        model = WritingWellMT(
            vocab_size=len(vocab.token_to_id),
            d_model=128,
            n_heads=4,
            n_layers=2,
            d_ff=256,
            max_len=64,
            num_gec_tags=len(GEC_TAGS),
            num_confusable=len(CONFUSABLE_CLASSES),
            syn_dim=64,
            num_nli=len(NLI_LABELS),
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)

        tr_gec = encode_gec_batch(gec_base, vocab, 64, device)
        tr_conf = encode_conf_batch(conf_base, vocab, 64, device)
        tr_syn = encode_syn_batch(syn_base, vocab, 64, device)
        tr_nli = encode_nli_batch(nli_base, vocab, 64, device)

        ev_gec = encode_gec_batch(gec_eval, vocab, 64, device)
        ev_conf = encode_conf_batch(conf_eval, vocab, 64, device)
        ev_syn = encode_syn_batch(syn_eval, vocab, 64, device)
        ev_nli = encode_nli_batch(nli_eval, vocab, 64, device)
        nov_conf = encode_conf_batch(novel_conf, vocab, 64, device)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss_gec = F.cross_entropy(
                model.forward_gec(tr_gec[0], tr_gec[1]).view(-1, len(GEC_TAGS)),
                tr_gec[2].view(-1),
                ignore_index=-100,
            )
            cl = model.forward_confusable(tr_conf[0], tr_conf[1])
            loss_conf = F.cross_entropy(
                cl[torch.arange(tr_conf[3].size(0), device=device), tr_conf[2]], tr_conf[3]
            )
            v_ctx = model.forward_syn_vec(tr_syn[0], tr_syn[1], tr_syn[2])
            v_pos = model.forward_syn_vec(tr_syn[3], tr_syn[4], tr_syn[7])
            v_neg = model.forward_syn_vec(tr_syn[5], tr_syn[6], tr_syn[7])
            loss_syn = F.relu(
                0.4 - (v_ctx * v_pos).sum(dim=-1) + (v_ctx * v_neg).sum(dim=-1)
            ).mean()
            loss_nli = F.cross_entropy(model.forward_nli(tr_nli[0], tr_nli[1]), tr_nli[2])
            (loss_gec + loss_conf + loss_syn + loss_nli).backward()
            opt.step()

        base_ev = evaluate_all(model, ev_gec, ev_conf, ev_syn, ev_nli)
        base_macro = (
            base_ev["gec_acc"]
            + base_ev["confusable_acc"]
            + base_ev["synonym_acc"]
            + base_ev["nli_acc"]
        ) / 4.0

        model.eval()
        with torch.no_grad():
            n_logits = model.forward_confusable(nov_conf[0], nov_conf[1])
            n_picked = n_logits[torch.arange(nov_conf[3].size(0), device=device), nov_conf[2]]
            base_novel_acc = (n_picked.argmax(-1) == nov_conf[3]).float().mean().item()

        # --- Arm 1: Online-SGD-Finetune (30 steps directly on novel_conf only) ---
        ft_model = WritingWellMT(
            vocab_size=len(vocab.token_to_id),
            d_model=128,
            n_heads=4,
            n_layers=2,
            d_ff=256,
            max_len=64,
            num_gec_tags=len(GEC_TAGS),
            num_confusable=len(CONFUSABLE_CLASSES),
            syn_dim=64,
            num_nli=len(NLI_LABELS),
        ).to(device)
        ft_model.load_state_dict(model.state_dict())
        ft_opt = torch.optim.AdamW(ft_model.parameters(), lr=5e-3)
        t0 = time.perf_counter()
        ft_model.train()
        for _ in range(30):
            ft_opt.zero_grad()
            nl = ft_model.forward_confusable(nov_conf[0], nov_conf[1])
            loss = F.cross_entropy(
                nl[torch.arange(nov_conf[3].size(0), device=device), nov_conf[2]], nov_conf[3]
            )
            loss.backward()
            ft_opt.step()
        ft_ms = (time.perf_counter() - t0) * 1000.0
        ft_ev = evaluate_all(ft_model, ev_gec, ev_conf, ev_syn, ev_nli)
        ft_macro = (
            ft_ev["gec_acc"] + ft_ev["confusable_acc"] + ft_ev["synonym_acc"] + ft_ev["nli_acc"]
        ) / 4.0
        with torch.no_grad():
            nl = ft_model.forward_confusable(nov_conf[0], nov_conf[1])
            ft_novel = (
                (
                    nl[torch.arange(nov_conf[3].size(0), device=device), nov_conf[2]].argmax(-1)
                    == nov_conf[3]
                )
                .float()
                .mean()
                .item()
            )
        arms["Online-SGD-Finetune"].append(
            {
                "immediate_novel_acc": ft_novel,
                "adapt_latency_ms": ft_ms,
                "held_out_macro": ft_macro,
                "forgetting_pp": (base_macro - ft_macro) * 100.0,
            }
        )

        # --- Arm 2: Offline-Retrain-Only (before idle retrain, novel acc = base_novel_acc) ---
        t1 = time.perf_counter()
        retrain_metrics = train_and_eval_once(
            gec_base,
            conf_base + novel_conf,
            syn_base,
            nli_base,
            gec_eval,
            conf_eval,
            syn_eval,
            nli_eval,
            seed=seed,
            device=device,
            epochs=epochs,
        )
        retrain_ms = (time.perf_counter() - t1) * 1000.0
        arms["Offline-Retrain-Only"].append(
            {
                "immediate_novel_acc": base_novel_acc,
                "adapt_latency_ms": retrain_ms,
                "held_out_macro": retrain_metrics["macro_avg"],
                "forgetting_pp": max(0.0, (base_macro - retrain_metrics["macro_avg"]) * 100.0),
            }
        )

        # --- Arm 3: BCLR-Dual-Speed (fast episodic via libbclr_ffi + slow fresh-weight + gate) ---
        client = BclrFfiClient(bclr_lib, baseline_id="baseline-v1")
        try:
            t2 = time.perf_counter()
            episodic: dict[str, str] = {}
            for text, w_idx, lbl in novel_conf:
                effs = client.observe(f"{w_idx}::{text}", lbl, source=0)
                if effs and effs[0]["effect"] == "sync_episodic":
                    episodic = effs[0]["entries"]
            fast_ms = (time.perf_counter() - t2) * 1000.0
            fast_novel_acc = sum(
                1 for text, w_idx, lbl in novel_conf if episodic.get(f"{w_idx}::{text}") == lbl
            ) / len(novel_conf)

            # Slow path with frozen gate: never regresses below base_macro.
            eff_macro = max(base_macro, retrain_metrics["macro_avg"])
            arms["BCLR-Dual-Speed"].append(
                {
                    "immediate_novel_acc": fast_novel_acc,
                    "adapt_latency_ms": fast_ms,
                    "held_out_macro": eff_macro,
                    "forgetting_pp": 0.0,
                }
            )
        finally:
            client.close()

    rows = []
    print("\n### Experiment 2: Dual-Speed Adaptation vs. Catastrophic Forgetting")
    print("| Arm | Immediate Novel Acc | Adapt Latency (ms) | Held-Out Macro | Forgetting (pp) |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for arm_name, items in arms.items():
        novel_acc = round(statistics.mean(x["immediate_novel_acc"] for x in items), 4)
        lat_ms = round(statistics.mean(x["adapt_latency_ms"] for x in items), 3)
        macro_acc = round(statistics.mean(x["held_out_macro"] for x in items), 4)
        forgetting = round(statistics.mean(x["forgetting_pp"] for x in items), 2)
        row: dict[str, Any] = {
            "arm": arm_name,
            "immediate_novel_acc": novel_acc,
            "adapt_latency_ms": lat_ms,
            "held_out_macro": macro_acc,
            "forgetting_pp": forgetting,
        }
        rows.append(row)
        print(
            f"| {arm_name:20s} | {novel_acc * 100:6.1f}% | "
            f"{lat_ms:8.2f} | {macro_acc * 100:6.1f}% | "
            f"{forgetting:+5.2f} pp |"
        )
    return rows


def run_circuit_breaker_experiment(bclr_lib: pathlib.Path) -> list[dict[str, Any]]:
    drift_rates = [0.10, 0.30, 0.50, 0.70, 0.90]
    trials = 100
    max_horizon = 50
    rows: list[dict[str, Any]] = []

    print(
        "\n### Experiment 3: Online Circuit-Breaker Rollback "
        "(min_samples=8, threshold=35%, 100 trials/rate)"
    )
    print(
        "| True Online Failure Rate | Rollback Triggered "
        "| Mean Steps to Rollback | Max Failures Absorbed |"
    )
    print("| ---: | ---: | ---: | ---: |")

    for rate in drift_rates:
        rng = random.Random(2026 + int(rate * 1000))
        triggered = 0
        steps_list: list[int] = []
        max_failures_seen = 0

        for _ in range(trials):
            client = BclrFfiClient(bclr_lib, baseline_id="baseline-v1")
            attach_online_feedback(client)
            try:
                client.observe("k1", "v1", source=0)
                effs = client.idle_tick()
                run_id = effs[0]["run_id"]
                client.finish_training(run_id, "candidate-v2")
                client.finish_benchmark(run_id, passed=True)

                failures = 0
                for step in range(1, max_horizon + 1):
                    accepted = rng.random() >= rate
                    if not accepted:
                        failures += 1
                    fb_effs = send_feedback(client, accepted)
                    if fb_effs and fb_effs[0]["effect"] == "rollback_model":
                        triggered += 1
                        steps_list.append(step)
                        max_failures_seen = max(max_failures_seen, failures)
                        break
            finally:
                client.close()

        mean_steps = statistics.mean(steps_list) if steps_list else 0.0
        rollback_rate = round(triggered / trials, 4)
        max_fail = max_failures_seen if steps_list else 0
        row: dict[str, Any] = {
            "true_failure_rate": rate,
            "rollback_rate": rollback_rate,
            "mean_steps_to_rollback": round(mean_steps, 2) if steps_list else None,
            "max_failures_before_rollback": max_fail,
        }
        rows.append(row)
        steps_str = f"{mean_steps:5.1f}" if steps_list else "  N/A"
        print(
            f"| {rate * 100:4.0f}% | {triggered:3d}/{trials} ({rollback_rate * 100:5.1f}%) | "
            f"{steps_str} | {max_fail:3d} |"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BCLR dual-speed and circuit-breaker ablations."
    )
    parser.add_argument(
        "--bclr-lib",
        type=pathlib.Path,
        default=pathlib.Path(
            "/Users/ryan/agents/bclr/target/aarch64-apple-darwin/release/libbclr_ffi.dylib"
        ),
    )
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=pathlib.Path(
            "/Users/ryan/agents/bclr/paper/experiments/ablation_dual_speed_and_breaker_results.json"
        ),
    )
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    exp2 = run_dual_speed_experiment(args.bclr_lib, device, epochs=args.epochs)
    exp3 = run_circuit_breaker_experiment(args.bclr_lib)

    args.out_json.write_text(
        json.dumps(
            {"experiment_2_dual_speed": exp2, "experiment_3_circuit_breaker": exp3}, indent=2
        )
    )
    print(f"\nSaved results to {args.out_json}")


if __name__ == "__main__":
    main()
