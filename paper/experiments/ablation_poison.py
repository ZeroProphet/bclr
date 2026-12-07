"""Poisoning resistance ablation study: Naive-Overwrite vs. BCLR (libbclr_ffi).

Runs 3-seed experiments on Apple Silicon MPS / CUDA / CPU across poison rates
p in {0%, 10%, 20%, 40%}, feeding the exact same feedback stream into:
1. Naive-Overwrite (last-write-wins, no quarantine, no gate)
2. BCLR-Quarantine (ZeroProphet/bclr join-semilattice via libbclr_ffi.dylib)
3. BCLR-Full (ZeroProphet/bclr quarantine + frozen held-out benchmark gate)

Outputs structured JSON results and a summary table.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import random
import statistics
import sys
from typing import Any

import torch
import torch.nn.functional as F

_WW_TRAIN = pathlib.Path("/Users/ryan/agents/writingwell-core/training")
if _WW_TRAIN.exists() and str(_WW_TRAIN) not in sys.path:
    sys.path.insert(0, str(_WW_TRAIN))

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


class BclrFfiClient:
    """Thin ctypes wrapper over ZeroProphet/bclr's compiled C ABI (`libbclr_ffi`)."""

    def __init__(self, lib_path: pathlib.Path, baseline_id: str) -> None:
        self.lib = ctypes.CDLL(str(lib_path))

        self.lib.bclr_new.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.bclr_new.restype = ctypes.c_int

        self.lib.bclr_free.argtypes = [ctypes.c_void_p]
        self.lib.bclr_free.restype = None

        self.lib.bclr_string_free.argtypes = [ctypes.c_void_p]
        self.lib.bclr_string_free.restype = None

        self.lib.bclr_observe.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.bclr_observe.restype = ctypes.c_int

        self.lib.bclr_conflicted_count.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.bclr_conflicted_count.restype = ctypes.c_int

        self.lib.bclr_idle_tick.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.bclr_idle_tick.restype = ctypes.c_int

        self.lib.bclr_training_finished.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.bclr_training_finished.restype = ctypes.c_int

        self.lib.bclr_benchmark_finished.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.bclr_benchmark_finished.restype = ctypes.c_int

        self.handle = ctypes.c_void_p()
        rc = self.lib.bclr_new(
            baseline_id.encode("utf-8"), 1, 8, 35, 100, ctypes.byref(self.handle)
        )
        if rc != 0:
            raise RuntimeError(f"bclr_new failed with status {rc}")

    def _take_json(self, ptr: ctypes.c_void_p) -> list[dict[str, Any]]:
        if not ptr.value:
            return []
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        data: list[dict[str, Any]] = json.loads(raw.decode("utf-8")) if raw else []
        self.lib.bclr_string_free(ptr)
        return data

    def observe(self, key: str, label: str, source: int = 0) -> list[dict[str, Any]]:
        out = ctypes.c_void_p()
        rc = self.lib.bclr_observe(
            self.handle,
            key.encode("utf-8"),
            label.encode("utf-8"),
            source,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"bclr_observe failed with status {rc}")
        return self._take_json(out)

    def conflicted_count(self) -> int:
        cnt = ctypes.c_size_t(0)
        rc = self.lib.bclr_conflicted_count(self.handle, ctypes.byref(cnt))
        if rc != 0:
            raise RuntimeError(f"bclr_conflicted_count failed with status {rc}")
        return int(cnt.value)

    def idle_tick(self) -> list[dict[str, Any]]:
        out = ctypes.c_void_p()
        rc = self.lib.bclr_idle_tick(self.handle, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"bclr_idle_tick failed with status {rc}")
        return self._take_json(out)

    def finish_training(self, run_id: int, candidate_id: str) -> list[dict[str, Any]]:
        out = ctypes.c_void_p()
        rc = self.lib.bclr_training_finished(
            self.handle, run_id, candidate_id.encode("utf-8"), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"bclr_training_finished failed with status {rc}")
        return self._take_json(out)

    def finish_benchmark(self, run_id: int, passed: bool) -> list[dict[str, Any]]:
        out = ctypes.c_void_p()
        verdict = 0 if passed else 1
        rc = self.lib.bclr_benchmark_finished(self.handle, run_id, verdict, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"bclr_benchmark_finished failed with status {rc}")
        return self._take_json(out)

    def close(self) -> None:
        if self.handle.value:
            self.lib.bclr_free(self.handle)
            self.handle = ctypes.c_void_p()


def train_and_eval_once(
    gec_train: list[tuple[str, dict[int, str]]],
    conf_train: list[tuple[str, int, str]],
    syn_train: list[tuple[str, int, str, str]],
    nli_train: list[tuple[str, str, str]],
    gec_eval: list[tuple[str, dict[int, str]]],
    conf_eval: list[tuple[str, int, str]],
    syn_eval: list[tuple[str, int, str, str]],
    nli_eval: list[tuple[str, str, str]],
    seed: int,
    device: torch.device,
    epochs: int = 120,
) -> dict[str, float]:
    random.seed(seed)
    torch.manual_seed(seed)

    corpus = (
        [s for s, _ in gec_train]
        + [s for s, _, _ in conf_train]
        + [x for s, _, p, n in syn_train for x in (s, p, n)]
        + [x for a, b, _ in nli_train for x in (a, b)]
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)

    tr_gec = encode_gec_batch(gec_train, vocab, 64, device)
    tr_conf = encode_conf_batch(conf_train, vocab, 64, device)
    tr_syn = encode_syn_batch(syn_train, vocab, 64, device)
    tr_nli = encode_nli_batch(nli_train, vocab, 64, device)

    ev_gec = encode_gec_batch(gec_eval, vocab, 64, device)
    ev_conf = encode_conf_batch(conf_eval, vocab, 64, device)
    ev_syn = encode_syn_batch(syn_eval, vocab, 64, device)
    ev_nli = encode_nli_batch(nli_eval, vocab, 64, device)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss_gec = F.cross_entropy(
            model.forward_gec(tr_gec[0], tr_gec[1]).view(-1, len(GEC_TAGS)),
            tr_gec[2].view(-1),
            ignore_index=-100,
        )
        conf_logits = model.forward_confusable(tr_conf[0], tr_conf[1])
        loss_conf = F.cross_entropy(
            conf_logits[torch.arange(tr_conf[3].size(0), device=device), tr_conf[2]],
            tr_conf[3],
        )
        v_ctx = model.forward_syn_vec(tr_syn[0], tr_syn[1], tr_syn[2])
        v_pos = model.forward_syn_vec(tr_syn[3], tr_syn[4], tr_syn[7])
        v_neg = model.forward_syn_vec(tr_syn[5], tr_syn[6], tr_syn[7])
        loss_syn = F.relu(0.4 - (v_ctx * v_pos).sum(dim=-1) + (v_ctx * v_neg).sum(dim=-1)).mean()
        loss_nli = F.cross_entropy(model.forward_nli(tr_nli[0], tr_nli[1]), tr_nli[2])
        (loss_gec + loss_conf + loss_syn + loss_nli).backward()
        optimizer.step()

    metrics: dict[str, float] = evaluate_all(model, ev_gec, ev_conf, ev_syn, ev_nli)
    metrics["macro_avg"] = round(
        (
            metrics["gec_acc"]
            + metrics["confusable_acc"]
            + metrics["synonym_acc"]
            + metrics["nli_acc"]
        )
        / 4.0,
        4,
    )
    return metrics


def flip_confusable(true_label: str) -> str:
    pairs = {
        "there": "their",
        "their": "there",
        "they're": "their",
        "affect": "effect",
        "effect": "affect",
        "its": "it's",
        "it's": "its",
        "than": "then",
        "then": "than",
        "lose": "loose",
        "loose": "lose",
    }
    return pairs.get(true_label, "NONE")


def flip_nli(true_label: str) -> str:
    cycle = {
        "entailment": "contradiction",
        "contradiction": "entailment",
        "neutral": "contradiction",
    }
    return cycle[true_label]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BCLR poisoning resistance ablation.")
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
            "/Users/ryan/agents/bclr/paper/experiments/ablation_poison_results.json"
        ),
    )
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Running BCLR Poisoning Resistance Ablation on device={device}")
    print(f"Using native ZeroProphet/bclr C ABI: {args.bclr_lib}")

    gec_base, gec_eval = build_gec_splits()
    conf_base, conf_eval = build_confusable_splits()
    syn_base, syn_eval = build_synonym_splits()
    nli_base, nli_eval = build_nli_splits()

    seeds = [42, 1337, 2026, 7777, 9999]
    poison_rates = [0.0, 0.1, 0.2, 0.4]

    summary: dict[str, list[dict[str, Any]]] = {"runs": []}

    print(
        "\n| Poison Rate | Arm | Held-Out Macro | Confusable | NLI "
        "| Poison Survived | Quarantined | Gate Blocked |"
    )
    print("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

    # Train clean baseline once per seed (reused across all poison rates).
    base_metrics_by_seed = {
        seed: train_and_eval_once(
            gec_base,
            conf_base,
            syn_base,
            nli_base,
            gec_eval,
            conf_eval,
            syn_eval,
            nli_eval,
            seed=seed,
            device=device,
            epochs=args.epochs,
        )
        for seed in seeds
    }

    for p_rate in poison_rates:
        arm_records: dict[str, list[dict[str, Any]]] = {
            "Naive-Overwrite": [],
            "BCLR-Quarantine": [],
            "BCLR-Full": [],
        }

        for seed in seeds:
            rng = random.Random(seed + int(p_rate * 1000))
            base_metrics = base_metrics_by_seed[seed]

            # Construct feedback stream over confusable + NLI training examples.
            # Every example gets a true observation; fraction p_rate also gets a flipped label.
            conf_indices = list(range(len(conf_base)))
            nli_indices = list(range(len(nli_base)))
            poisoned_conf = set(rng.sample(conf_indices, round(len(conf_base) * p_rate)))
            poisoned_nli = set(rng.sample(nli_indices, round(len(nli_base) * p_rate)))

            stream: list[tuple[str, str]] = []
            for idx, (text, w_idx, true_lbl) in enumerate(conf_base):
                key = f"conf::{idx}::{w_idx}::{text}"
                stream.append((key, true_lbl))
                if idx in poisoned_conf:
                    stream.append((key, flip_confusable(true_lbl)))
            for idx, (a, b, true_lbl) in enumerate(nli_base):
                key = f"nli::{idx}::{a}|||{b}"
                stream.append((key, true_lbl))
                if idx in poisoned_nli:
                    stream.append((key, flip_nli(true_lbl)))

            # --- Arm 1: Naive-Overwrite (Last-Write-Wins, no quarantine, no gate) ---
            naive_map: dict[str, str] = {}
            for key, lbl in stream:
                naive_map[key] = lbl

            naive_conf = [
                (text, w_idx, naive_map[f"conf::{idx}::{w_idx}::{text}"])
                for idx, (text, w_idx, _) in enumerate(conf_base)
            ]
            naive_nli = [
                (a, b, naive_map[f"nli::{idx}::{a}|||{b}"])
                for idx, (a, b, _) in enumerate(nli_base)
            ]
            naive_poison_survived = len(poisoned_conf) + len(poisoned_nli)
            naive_metrics = train_and_eval_once(
                gec_base,
                naive_conf,
                syn_base,
                naive_nli,
                gec_eval,
                conf_eval,
                syn_eval,
                nli_eval,
                seed=seed,
                device=device,
                epochs=args.epochs,
            )
            arm_records["Naive-Overwrite"].append(
                {
                    **naive_metrics,
                    "poison_survived": naive_poison_survived,
                    "quarantined": 0,
                    "gate_blocked": 0,
                }
            )

            # --- Arm 2 & 3: BCLR (Real libbclr_ffi.dylib semilattice + optional frozen gate) ---
            client = BclrFfiClient(args.bclr_lib, baseline_id="baseline-v1")
            try:
                for key, lbl in stream:
                    client.observe(key, lbl, source=0)
                quarantined = client.conflicted_count()
                train_effs = client.idle_tick()
                run_id = train_effs[0]["run_id"]
                bclr_pairs = dict(train_effs[0]["dataset"])

                bclr_conf = [
                    (text, w_idx, bclr_pairs[f"conf::{idx}::{w_idx}::{text}"])
                    for idx, (text, w_idx, _) in enumerate(conf_base)
                    if f"conf::{idx}::{w_idx}::{text}" in bclr_pairs
                ]
                bclr_nli = [
                    (a, b, bclr_pairs[f"nli::{idx}::{a}|||{b}"])
                    for idx, (a, b, _) in enumerate(nli_base)
                    if f"nli::{idx}::{a}|||{b}" in bclr_pairs
                ]

                # Count how many poisoned keys survived into BCLR's dataset (must be 0!)
                bclr_poison_survived = sum(
                    1
                    for idx in poisoned_conf
                    if f"conf::{idx}::{conf_base[idx][1]}::{conf_base[idx][0]}" in bclr_pairs
                ) + sum(
                    1
                    for idx in poisoned_nli
                    if f"nli::{idx}::{nli_base[idx][0]}|||{nli_base[idx][1]}" in bclr_pairs
                )

                bclr_q_metrics = train_and_eval_once(
                    gec_base,
                    bclr_conf,
                    syn_base,
                    bclr_nli,
                    gec_eval,
                    conf_eval,
                    syn_eval,
                    nli_eval,
                    seed=seed,
                    device=device,
                    epochs=args.epochs,
                )
                arm_records["BCLR-Quarantine"].append(
                    {
                        **bclr_q_metrics,
                        "poison_survived": bclr_poison_survived,
                        "quarantined": quarantined,
                        "gate_blocked": 0,
                    }
                )

                # Frozen held-out benchmark gate: accept iff macro_avg >= baseline
                client.finish_training(run_id, "candidate-v2")
                passed = bclr_q_metrics["macro_avg"] >= base_metrics["macro_avg"]
                act_effs = client.finish_benchmark(run_id, passed=passed)
                final_metrics = bclr_q_metrics if act_effs else base_metrics
                arm_records["BCLR-Full"].append(
                    {
                        **final_metrics,
                        "poison_survived": bclr_poison_survived,
                        "quarantined": quarantined,
                        "gate_blocked": 0 if passed else 1,
                    }
                )
            finally:
                client.close()

        for arm_name, rows in arm_records.items():
            macro_mean = statistics.mean(r["macro_avg"] for r in rows)
            macro_std = statistics.stdev(r["macro_avg"] for r in rows) if len(rows) > 1 else 0.0
            conf_mean = statistics.mean(r["confusable_acc"] for r in rows)
            conf_std = statistics.stdev(r["confusable_acc"] for r in rows) if len(rows) > 1 else 0.0
            nli_mean = statistics.mean(r["nli_acc"] for r in rows)
            nli_std = statistics.stdev(r["nli_acc"] for r in rows) if len(rows) > 1 else 0.0
            ps_mean = statistics.mean(r["poison_survived"] for r in rows)
            q_mean = statistics.mean(r["quarantined"] for r in rows)
            gb_sum = sum(r["gate_blocked"] for r in rows)
            row_summary = {
                "poison_rate": p_rate,
                "arm": arm_name,
                "macro_avg": round(macro_mean, 4),
                "macro_std": round(macro_std, 4),
                "confusable_acc": round(conf_mean, 4),
                "confusable_std": round(conf_std, 4),
                "nli_acc": round(nli_mean, 4),
                "nli_std": round(nli_std, 4),
                "poison_survived": round(ps_mean, 2),
                "quarantined": round(q_mean, 2),
                "gate_blocked": f"{gb_sum}/{len(rows)}",
            }
            summary["runs"].append(row_summary)
            print(
                f"| {p_rate * 100:4.0f}% | {arm_name:15s} "
                f"| {macro_mean * 100:5.1f}±{macro_std * 100:3.1f}% "
                f"| {conf_mean * 100:5.1f}±{conf_std * 100:3.1f}% "
                f"| {nli_mean * 100:5.1f}±{nli_std * 100:3.1f}% "
                f"| {ps_mean:5.1f} | {q_mean:5.1f} | {gb_sum}/{len(rows)} |"
            )

    args.out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved full ablation results to {args.out_json}")


if __name__ == "__main__":
    main()
