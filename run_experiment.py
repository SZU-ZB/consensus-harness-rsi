"""A bounded RSI loop that improves a crowdsourcing consensus-decision harness.

The mutable state is the consensus harness configuration (reliability-weight
exponent gamma, low-reliability filter threshold rho, abstention threshold tau)
together with the inherited proposal radius.  Diagnostic thresholds, move
templates, the acceptance rule and the stopping round are fixed in advance by
the experiment designer.  This is a bounded operational RSI loop on a simulated
crowdsourcing platform; it makes no claim of open-ended self-modifying AI.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

CLASSES = 10
WORKERS = 24
VOTES = 7
ABSTAIN_LOSS = float(np.log(2.0))

GOLD_SIZE = 300
FEEDBACK_SIZE = 600
TEST_SIZE = 897
SPLIT_SEED = 2026

# (count, low, high) of worker true accuracy drawn uniformly per simulated crowd.
WORKER_ARCHETYPES = (
    (4, 0.84, 0.93),   # experts
    (5, 0.66, 0.80),   # good workers
    (6, 0.48, 0.64),   # fair workers
    (5, 0.25, 0.42),   # poor workers
    (4, 0.05, 0.15),   # near-random workers
)

PRIOR_STRENGTH = 2.0
PRIOR_ACCURACY = 0.5

GAMMA_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
RHO_GRID = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60)
TAU_GRID = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

GAMMA_STEP = 0.8
RHO_STEP = 0.15
TAU_STEP = 0.30
GAMMA_MAX = 6.0
RHO_MAX = 0.6
TAU_MAX = 0.95

COVERAGE_LOW = 0.72
COVERAGE_HIGH = 0.98
PLATEAU_GAIN = 0.01

RADIUS_START = 1.0
RADIUS_MIN = 0.25
RADIUS_MAX = 2.0
RADIUS_GROW = 1.1
RADIUS_SHRINK = 0.5
GAIN_THRESHOLD = 0.01
ACCEPT_EPS = 1e-9

DEFAULT_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
DEFAULT_ROUNDS = 8
CANDIDATES = 3
RANDOM_BUDGET_SIZE = DEFAULT_ROUNDS * CANDIDATES

LOOP_METHODS = ["feedback", "random_search", "no_diagnosis", "fixed_radius",
                "no_feedback", "no_rollback"]
BUDGET_METHODS = ["feedback", "random_search", "no_diagnosis", "fixed_radius",
                  "no_feedback", "random_budget"]
ALL_METHODS = ["initial"] + LOOP_METHODS + ["random_budget", "grid_feedback"]

DIAGNOSIS_ZH = {
    "over_abstain": "弃权过多",
    "no_abstain": "未启用弃权",
    "plateau": "平台",
    "progress": "进展",
}


@dataclass(frozen=True)
class HarnessConfig:
    """Consensus harness configuration: weight exponent, filter, abstention."""

    gamma: float = 0.0
    rho: float = 0.0
    tau: float = 0.0


def state_hash(config):
    text = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_split():
    dataset = load_digits()
    labels = dataset.target.astype(np.int64)
    features = (dataset.data / 16.0).astype(np.float64)
    indices = np.arange(len(labels))
    rest, test = train_test_split(
        indices, test_size=TEST_SIZE, stratify=labels, random_state=SPLIT_SEED,
    )
    gold, feedback = train_test_split(
        rest, test_size=FEEDBACK_SIZE, stratify=labels[rest], random_state=SPLIT_SEED,
    )
    splits = {"gold": gold, "feedback": feedback, "test": test}
    manifest = {
        "dataset": "sklearn.datasets.load_digits",
        "n_samples": len(labels),
        "n_classes": CLASSES,
        "features_sha256": array_hash(features),
        "labels_sha256": array_hash(labels),
        "split_seed": SPLIT_SEED,
        "splits": {
            name: {"size": len(index), "indices": index.tolist(),
                   "indices_sha256": array_hash(index)}
            for name, index in splits.items()
        },
        "preprocessing": "pixel / 16, float64, no fitted preprocessing",
    }
    return features, labels, splits, manifest


def make_crowd(seed, labels, features):
    """Simulate 24 crowd workers with heterogeneous accuracy and confusion."""
    rng = np.random.default_rng(seed)
    true_accuracy = np.concatenate(
        [rng.uniform(low, high, count) for count, low, high in WORKER_ARCHETYPES]
    )
    true_accuracy = rng.permutation(true_accuracy)
    centroids = np.stack([features[labels == c].mean(axis=0) for c in range(CLASSES)])
    distance = np.sqrt(((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(-1))
    kernel = np.exp(-distance / (np.median(distance[distance > 0]) * 0.6))
    np.fill_diagonal(kernel, 0.0)
    kernel /= kernel.sum(axis=1, keepdims=True)
    confusion = np.zeros((WORKERS, CLASSES, CLASSES))
    for worker in range(WORKERS):
        off = kernel * rng.gamma(2.0, 1.0, size=(CLASSES, CLASSES))
        np.fill_diagonal(off, 0.0)
        off /= off.sum(axis=1, keepdims=True)
        confusion[worker] = true_accuracy[worker] * np.eye(CLASSES) + (1 - true_accuracy[worker]) * off
    n_items = len(labels)
    workers = rng.random((n_items, WORKERS)).argpartition(VOTES, axis=1)[:, :VOTES].astype(np.int64)
    probabilities = confusion[workers, labels[:, None]]
    uniform = rng.random((n_items, VOTES, 1))
    answers = (probabilities.cumsum(-1) < uniform).sum(-1).astype(np.int64)
    return {"answers": answers, "workers": workers,
            "confusion": confusion, "true_accuracy": true_accuracy}


def crowd_digest(crowd):
    digest = hashlib.sha256()
    digest.update(crowd["answers"].astype(np.int8).tobytes())
    digest.update(crowd["workers"].astype(np.int8).tobytes())
    return digest.hexdigest()


def estimate_reliability(crowd, labels, gold):
    """Smoothed gold-question accuracy estimate for every worker."""
    worker_ids = crowd["workers"][gold].ravel()
    correct_flags = (crowd["answers"][gold] == labels[gold, None]).ravel()
    correct = np.bincount(worker_ids, weights=correct_flags, minlength=WORKERS)
    total = np.bincount(worker_ids, minlength=WORKERS).astype(np.float64)
    reliability = (correct + PRIOR_STRENGTH * PRIOR_ACCURACY) / (total + PRIOR_STRENGTH)
    return reliability, total, correct


def evaluate(crowd, reliability, labels, items, config):
    """Run the consensus harness on the given items and compute feedback metrics."""
    weight_by_worker = np.where(reliability < config.rho, 0.0, reliability ** config.gamma)
    answers = crowd["answers"][items]
    workers = crowd["workers"][items]
    response_weight = weight_by_worker[workers]
    n_items = len(items)
    votes = np.zeros((n_items, CLASSES))
    np.add.at(votes, (np.repeat(np.arange(n_items), VOTES), answers.ravel()),
              response_weight.ravel())
    total = votes.sum(axis=1)
    top = votes.max(axis=1)
    probabilities = np.divide(votes, total[:, None], out=np.full((n_items, CLASSES), 1.0 / CLASSES),
                              where=total[:, None] > 0)
    confidence = np.divide(top, total, out=np.zeros(n_items), where=total > 0)
    true_class_probability = probabilities[np.arange(n_items), labels[items]]
    decided = (total > 0) & (confidence >= config.tau)
    prediction = votes.argmax(axis=1)
    correct = decided & (prediction == labels[items])
    item_loss = np.where(decided, -np.log(np.maximum(true_class_probability, 1e-12)), ABSTAIN_LOSS)
    n_decided = int(decided.sum())
    return {
        "loss": float(item_loss.mean()),
        "coverage": float(decided.mean()),
        "abstain_rate": float(1.0 - decided.mean()),
        "selective_accuracy": float(correct.sum() / n_decided) if n_decided else 0.0,
        "mean_confidence_on_decided": float(confidence[decided].mean()) if n_decided else 0.0,
    }


def diagnose(metrics, previous_gain):
    """Ordered diagnosis from feedback-set observables only."""
    if metrics["coverage"] < COVERAGE_LOW:
        return "over_abstain"
    if metrics["coverage"] > COVERAGE_HIGH:
        return "no_abstain"
    if previous_gain < PLATEAU_GAIN:
        return "plateau"
    return "progress"


def clip(value, low, high):
    return float(min(high, max(low, value)))


def propose(config, diagnosis, scale):
    """Incumbent plus two diagnosis-conditioned moves scaled by the radius."""
    gamma, rho, tau = config.gamma, config.rho, config.tau
    moves = {
        "sharpen": HarnessConfig(clip(gamma + GAMMA_STEP * scale, 0.0, GAMMA_MAX), rho, tau),
        "soften": HarnessConfig(clip(gamma - GAMMA_STEP * scale, 0.0, GAMMA_MAX), rho, tau),
        "filter_up": HarnessConfig(gamma, clip(rho + RHO_STEP * scale, 0.0, RHO_MAX), tau),
        "filter_down": HarnessConfig(gamma, clip(rho - RHO_STEP * scale, 0.0, RHO_MAX), tau),
        "abstain_up": HarnessConfig(gamma, rho, clip(tau + TAU_STEP * scale, 0.0, TAU_MAX)),
        "abstain_down": HarnessConfig(gamma, rho, clip(tau - TAU_STEP * scale, 0.0, TAU_MAX)),
    }
    template = {
        "no_abstain": ("abstain_up", "sharpen"),
        "over_abstain": ("abstain_down", "sharpen"),
        "plateau": ("filter_up", "abstain_up"),
        "progress": ("sharpen", "abstain_up"),
    }[diagnosis]
    return [("keep", config)] + [(name, moves[name]) for name in template]


def sample_random_config(rng):
    return HarnessConfig(float(rng.choice(GAMMA_GRID)), float(rng.choice(RHO_GRID)),
                         float(rng.choice(TAU_GRID)))


def grid_configs():
    return [HarnessConfig(g, r, t) for g in GAMMA_GRID for r in RHO_GRID for t in TAU_GRID]


def run_search(method, seed, crowd, reliability, labels, feedback, rounds, output):
    """Run one feedback loop variant and append every round to iterations.jsonl."""
    config = HarnessConfig()
    scale = RADIUS_START
    previous_gain = 1.0
    logs = []
    method_dir = output / "runs" / f"seed_{seed}" / method
    method_dir.mkdir(parents=True, exist_ok=True)
    log_path = method_dir / "iterations.jsonl"
    for round_index in range(1, rounds + 1):
        before = evaluate(crowd, reliability, labels, feedback, config)
        diagnosis = diagnose(before, previous_gain)
        parent_hash = state_hash(config)
        if method == "random_search":
            rng = np.random.default_rng(seed * 100000 + 7000 + round_index)
            proposals = [(f"random_{slot}", sample_random_config(rng)) for slot in range(CANDIDATES)]
        elif method == "no_feedback":
            # combined ablation: progress template AND fixed radius 1.0
            proposals = propose(config, "progress", 1.0)
        elif method == "no_diagnosis":
            # removes diagnosis-conditioned templates, keeps adaptive radius
            proposals = propose(config, "progress", scale)
        else:
            proposals = propose(config, diagnosis, scale)
        if method == "no_rollback":
            proposals = proposals[1:]
        candidate_records, candidate_states = [], []
        for slot, (move, candidate_config) in enumerate(proposals):
            metrics = evaluate(crowd, reliability, labels, feedback, candidate_config)
            candidate_states.append(candidate_config)
            candidate_records.append({
                "slot": slot, "move": move, "config": asdict(candidate_config),
                "feedback": metrics, "state_sha256": state_hash(candidate_config),
            })
        winner = min(range(len(proposals)),
                     key=lambda index: (candidate_records[index]["feedback"]["loss"], index))
        best_loss = candidate_records[winner]["feedback"]["loss"]
        accepted = method == "no_rollback" or best_loss < before["loss"] - ACCEPT_EPS
        gain = before["loss"] - best_loss
        old_config, old_scale = config, scale
        if accepted:
            config = candidate_states[winner]
        if method in ("feedback", "no_rollback", "no_diagnosis"):
            if accepted and gain > GAIN_THRESHOLD:
                scale = min(RADIUS_MAX, scale * RADIUS_GROW)
            else:
                scale = max(RADIUS_MIN, scale * RADIUS_SHRINK)
        after = evaluate(crowd, reliability, labels, feedback, config)
        record = {
            "method": method, "seed": seed, "round": round_index, "diagnosis": diagnosis,
            "feedback_before": before, "parent_state_sha256": parent_hash,
            "config_before": asdict(old_config), "proposal_scale_before": old_scale,
            "candidates": candidate_records, "winner_slot": winner, "accepted": accepted,
            "candidate_gain": gain, "config_after": asdict(config),
            "proposal_scale_after": scale, "state_sha256": state_hash(config),
            "feedback_after": after,
            "feedback_evaluations_cumulative": len(proposals) * round_index,
        }
        logs.append(record)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        previous_gain = gain
    return config, logs


def run_random_budget(seed, crowd, reliability, labels, feedback, output):
    """Same number of feedback evaluations spent on one-shot random configs."""
    rng = np.random.default_rng(seed * 100000 + 9000)
    configs = [sample_random_config(rng) for _ in range(RANDOM_BUDGET_SIZE)]
    records = []
    for slot, config in enumerate(configs):
        records.append({"slot": slot, "config": asdict(config),
                        "feedback": evaluate(crowd, reliability, labels, feedback, config),
                        "state_sha256": state_hash(config)})
    winner = min(range(len(configs)), key=lambda i: (records[i]["feedback"]["loss"], i))
    run_dir = output / "runs" / f"seed_{seed}" / "random_budget"
    write_json(run_dir / "selection.json", {
        "method": "random_budget", "seed": seed, "budget": RANDOM_BUDGET_SIZE,
        "candidates": records, "winner_slot": winner,
        "chosen_config": asdict(configs[winner]),
        "chosen_state_sha256": state_hash(configs[winner]),
    })
    return configs[winner]


def run_grid_feedback(seed, crowd, reliability, labels, feedback, output):
    """Exhaustive grid search on the feedback set (reference, larger budget)."""
    configs = grid_configs()
    losses = []
    best_index, best_loss = 0, None
    for index, config in enumerate(configs):
        loss = evaluate(crowd, reliability, labels, feedback, config)["loss"]
        losses.append(loss)
        if best_loss is None or loss < best_loss:
            best_index, best_loss = index, loss
    best = configs[best_index]
    run_dir = output / "runs" / f"seed_{seed}" / "grid_feedback"
    write_json(run_dir / "selection.json", {
        "method": "grid_feedback", "seed": seed, "n_configs": len(configs),
        "winner_slot": best_index, "chosen_config": asdict(best),
        "chosen_feedback": evaluate(crowd, reliability, labels, feedback, best),
        "grid_losses": losses,
        "config_order": "gamma outer, rho middle, tau inner",
    })
    return best


def summarize(rows):
    output = {}
    methods = [m for m in ALL_METHODS if any(row["method"] == m for row in rows)]
    for method in methods:
        group = [row for row in rows if row["method"] == method]
        values = np.array([row["test_loss"] for row in group])
        output[method] = {
            "n_seeds": len(group),
            "test_loss_mean": float(values.mean()),
            "test_loss_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "test_selective_accuracy_mean": float(np.mean([row["test_selective_accuracy"] for row in group])),
            "test_coverage_mean": float(np.mean([row["test_coverage"] for row in group])),
            "feedback_loss_mean": float(np.mean([row["feedback_loss"] for row in group])),
            "feedback_evaluations": sorted({row["feedback_evaluations"] for row in group}),
            "accepted_rounds_mean": float(np.mean([row["accepted_rounds"] for row in group])),
        }
    feedback = {row["seed"]: row["test_loss"] for row in rows if row["method"] == "feedback"}
    for method in methods:
        comparator = {row["seed"]: row["test_loss"] for row in rows if row["method"] == method}
        differences = np.array([feedback[seed] - comparator[seed] for seed in sorted(feedback)])
        bootstrap_rng = np.random.default_rng(2026)
        resamples = bootstrap_rng.choice(differences, size=(10000, len(differences)),
                                         replace=True).mean(axis=1)
        output[method]["feedback_minus_method_mean"] = float(differences.mean())
        output[method]["paired_seed_bootstrap_95_interval"] = np.quantile(
            resamples, [0.025, 0.975]).tolist()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty to prevent mixing separate runs")
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    features, labels, splits, manifest = load_split()
    write_json(args.output / "data_manifest.json", manifest)
    protocol = {
        "seeds": args.seeds, "rounds": args.rounds, "candidates_per_round": CANDIDATES,
        "budget_feedback_evaluations": args.rounds * CANDIDATES,
        "random_budget_size": RANDOM_BUDGET_SIZE,
        "methods": ALL_METHODS,
        "loop_methods": LOOP_METHODS,
        "budget_methods": BUDGET_METHODS,
        "no_rollback_evaluations": args.rounds * 2,
        "method_descriptions": {
            "initial": "default rule: uniform majority vote, no filter, no abstention",
            "feedback": "diagnosis-conditioned candidates + adaptive radius + selection + rollback",
            "random_search": "three iid grid configs per round, same selection and rollback",
            "no_diagnosis": "progress-template candidates (no diagnosis) + adaptive radius",
            "fixed_radius": "diagnosis-conditioned candidates + fixed radius 1.0",
            "no_feedback": "progress-template candidates + fixed radius 1.0 (combined ablation)",
            "no_rollback": "full proposals, always accepts the better of two modified branches",
            "random_budget": "one-shot 24 random grid configs, pick best on feedback",
            "grid_feedback": "exhaustive 504-config grid on feedback (reference, larger budget)",
        },
        "initial_config": asdict(HarnessConfig()),
        "acceptance": "accept iff best candidate feedback loss < parent feedback loss - 1e-9; "
                      "no_rollback always accepts the better of its two modified branches",
        "selection": "minimum feedback referral loss, deterministic slot tie break",
        "test_access": "Only after every search for a seed is complete. Sealed test metrics never "
                       "enter proposal, diagnosis or acceptance.",
        "crowd": {
            "workers": WORKERS, "votes_per_item": VOTES,
            "archetypes_count_low_high": WORKER_ARCHETYPES,
            "gold_prior_strength": PRIOR_STRENGTH, "gold_prior_accuracy": PRIOR_ACCURACY,
            "abstain_loss": ABSTAIN_LOSS,
            "simulation": "worker accuracy drawn uniformly per archetype; confusion matrix off-diagonal "
                          "mass proportional to class-centroid similarity times Gamma(2,1) noise; "
                          "each item receives 7 distinct workers sampled uniformly without replacement",
        },
        "splits": {"gold": GOLD_SIZE, "feedback": FEEDBACK_SIZE, "test": TEST_SIZE, "seed": SPLIT_SEED},
        "diagnosis": {"coverage_low": COVERAGE_LOW, "coverage_high": COVERAGE_HIGH,
                      "plateau_gain": PLATEAU_GAIN,
                      "order": ["over_abstain if coverage < coverage_low",
                                "no_abstain if coverage > coverage_high",
                                "plateau if previous_gain < plateau_gain", "progress otherwise"]},
        "moves": {"gamma_step": GAMMA_STEP, "rho_step": RHO_STEP, "tau_step": TAU_STEP,
                  "gamma_max": GAMMA_MAX, "rho_max": RHO_MAX, "tau_max": TAU_MAX},
        "radius": {"start": RADIUS_START, "min": RADIUS_MIN, "max": RADIUS_MAX,
                   "grow": RADIUS_GROW, "shrink": RADIUS_SHRINK, "gain_threshold": GAIN_THRESHOLD},
        "random_grid": {"gamma": GAMMA_GRID, "rho": RHO_GRID, "tau": TAU_GRID},
        "scope": "Bounded consensus-harness RSI on a simulated crowdsourcing platform. Diagnostic "
                 "and update rules are fixed by the experiment designer.",
    }
    write_json(args.output / "protocol.json", protocol)
    rows = []
    worker_rows = []
    for seed in args.seeds:
        crowd = make_crowd(seed, labels, features)
        reliability, gold_counts, gold_correct = estimate_reliability(crowd, labels, splits["gold"])
        crowd_dir = args.output / "crowds" / f"seed_{seed}"
        crowd_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(crowd_dir / "crowd.npz", answers=crowd["answers"].astype(np.int8),
                            workers=crowd["workers"].astype(np.int8))
        correlation = float(np.corrcoef(reliability, crowd["true_accuracy"])[0, 1])
        write_json(crowd_dir / "worker_summary.json", {
            "seed": seed, "crowd_sha256": crowd_digest(crowd),
            "true_accuracy": crowd["true_accuracy"].tolist(),
            "gold_estimated_accuracy": reliability.tolist(),
            "gold_responses": gold_counts.tolist(),
            "gold_correct": gold_correct.tolist(),
            "pearson_estimate_vs_true": correlation,
        })
        worker_rows.append({"seed": seed, "pearson": correlation,
                            "true_min": float(crowd["true_accuracy"].min()),
                            "true_max": float(crowd["true_accuracy"].max()),
                            "true_mean": float(crowd["true_accuracy"].mean())})
        final_states = {"initial": (HarnessConfig(), 0, 0)}
        for method in LOOP_METHODS:
            config, logs = run_search(method, seed, crowd, reliability, labels,
                                      splits["feedback"], args.rounds, args.output)
            final_states[method] = (config, sum(len(record["candidates"]) for record in logs),
                                    sum(record["accepted"] for record in logs))
        final_states["random_budget"] = (
            run_random_budget(seed, crowd, reliability, labels, splits["feedback"], args.output),
            RANDOM_BUDGET_SIZE, 0)
        final_states["grid_feedback"] = (
            run_grid_feedback(seed, crowd, reliability, labels, splits["feedback"], args.output),
            len(grid_configs()), 0)
        for method in ALL_METHODS:
            config, evaluations, accepted = final_states[method]
            test_metrics = evaluate(crowd, reliability, labels, splits["test"], config)
            feedback_metrics = evaluate(crowd, reliability, labels, splits["feedback"], config)
            rows.append({
                "seed": seed, "method": method,
                "test_loss": test_metrics["loss"], "test_coverage": test_metrics["coverage"],
                "test_selective_accuracy": test_metrics["selective_accuracy"],
                "test_mean_confidence": test_metrics["mean_confidence_on_decided"],
                "feedback_loss": feedback_metrics["loss"],
                "feedback_coverage": feedback_metrics["coverage"],
                "feedback_evaluations": evaluations, "accepted_rounds": accepted,
                "final_config": asdict(config), "state_sha256": state_hash(config),
            })
        row = next(r for r in rows if r["seed"] == seed and r["method"] == "feedback")
        print(f"seed {seed} complete: estimate corr {correlation:.3f}, "
              f"feedback test loss {row['test_loss']:.4f}, "
              f"initial {next(r for r in rows if r['seed'] == seed and r['method'] == 'initial')['test_loss']:.4f}",
              flush=True)
    write_json(args.output / "metrics.json", rows)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "worker_check.json", worker_rows)
    write_json(args.output / "environment.json", {
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "numpy": np.__version__,
        "sklearn": sklearn.__version__, "elapsed_seconds": time.perf_counter() - started,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })


if __name__ == "__main__":
    main()
