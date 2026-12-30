"""Verify split isolation, equal evaluation budgets, state lineage, recomputation and reproduction."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from run_experiment import (
    ACCEPT_EPS, BUDGET_METHODS, CANDIDATES, GAIN_THRESHOLD, LOOP_METHODS, RADIUS_GROW,
    RADIUS_MAX, RADIUS_MIN, RADIUS_SHRINK, HarnessConfig, crowd_digest, estimate_reliability,
    evaluate, grid_configs, load_split, make_crowd, state_hash, summarize,
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(left, right, tolerance=1e-12):
    return abs(left - right) <= tolerance


def compare_values(stored, recomputed, tolerance=1e-9, path="summary"):
    if isinstance(stored, dict):
        assert set(stored) == set(recomputed), f"Key mismatch at {path}"
        for key in stored:
            compare_values(stored[key], recomputed[key], tolerance, f"{path}.{key}")
    elif isinstance(stored, list):
        assert len(stored) == len(recomputed), f"Length mismatch at {path}"
        for index, (left, right) in enumerate(zip(stored, recomputed)):
            compare_values(left, right, tolerance, f"{path}[{index}]")
    elif isinstance(stored, float) or isinstance(recomputed, float):
        assert close(float(stored), float(recomputed), tolerance), f"Value mismatch at {path}"
    else:
        assert stored == recomputed, f"Value mismatch at {path}"


def verify(output):
    manifest = read_json(output / "data_manifest.json")
    protocol = read_json(output / "protocol.json")
    rows = read_json(output / "metrics.json")
    seeds, rounds = protocol["seeds"], protocol["rounds"]
    features, labels, splits, recomputed_manifest = load_split()
    manifest_splits = [set(part["indices"]) for part in manifest["splits"].values()]
    assert len(set().union(*manifest_splits)) == manifest["n_samples"], "Split coverage mismatch"
    for left in range(len(manifest_splits)):
        for right in range(left + 1, len(manifest_splits)):
            assert manifest_splits[left].isdisjoint(manifest_splits[right]), "Data split overlap"
    assert recomputed_manifest["splits"] == manifest["splits"], "Stored split differs from seed 2026 split"

    crowds, reliability = {}, {}
    for seed in seeds:
        crowd = make_crowd(seed, labels, features)
        run_dir = output / "crowds" / f"seed_{seed}"
        stored = np.load(run_dir / "crowd.npz")
        assert np.array_equal(stored["answers"], crowd["answers"].astype(np.int8)), "Stored answers differ"
        assert np.array_equal(stored["workers"], crowd["workers"].astype(np.int8)), "Stored workers differ"
        summary = read_json(run_dir / "worker_summary.json")
        assert summary["crowd_sha256"] == crowd_digest(crowd), "Crowd hash mismatch"
        rel, counts, correct = estimate_reliability(crowd, labels, splits["gold"])
        assert np.allclose(rel, summary["gold_estimated_accuracy"], rtol=0.0, atol=1e-15)
        assert np.array_equal(counts.astype(np.int64), np.array(summary["gold_responses"]))
        crowds[seed], reliability[seed] = crowd, rel

    iterations_checked = candidates_recomputed = 0
    accepted_total = rejected_total = 0
    for method in LOOP_METHODS:
        for seed in seeds:
            path = output / "runs" / f"seed_{seed}" / method / "iterations.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert len(records) == rounds, "Unexpected number of rounds"
            prev_hash, prev_config, prev_scale = state_hash(HarnessConfig()), asdict(HarnessConfig()), 1.0
            for record in records:
                assert record["method"] == method and record["seed"] == seed
                assert record["parent_state_sha256"] == prev_hash, "Parent state hash broken"
                assert record["config_before"] == prev_config, "Config lineage broken"
                assert record["proposal_scale_before"] == prev_scale, "Radius lineage broken"
                before = evaluate(crowds[seed], reliability[seed], labels, splits["feedback"],
                                  HarnessConfig(**prev_config))
                assert close(record["feedback_before"]["loss"], before["loss"])
                assert close(record["feedback_before"]["coverage"], before["coverage"])
                losses = []
                for candidate in record["candidates"]:
                    config = HarnessConfig(**candidate["config"])
                    metrics = evaluate(crowds[seed], reliability[seed], labels, splits["feedback"], config)
                    assert close(metrics["loss"], candidate["feedback"]["loss"]), "Candidate loss differs"
                    assert close(metrics["coverage"], candidate["feedback"]["coverage"])
                    assert close(metrics["selective_accuracy"], candidate["feedback"]["selective_accuracy"])
                    assert candidate["state_sha256"] == state_hash(config), "Candidate state hash broken"
                    losses.append(metrics["loss"])
                    candidates_recomputed += 1
                winner = min(range(len(losses)), key=lambda index: (losses[index], index))
                assert record["winner_slot"] == winner, "Winner slot is not the argmin"
                assert close(record["candidate_gain"], before["loss"] - losses[winner])
                if method == "no_rollback":
                    assert len(record["candidates"]) == 2 and record["accepted"] is True
                else:
                    assert len(record["candidates"]) == CANDIDATES
                    assert record["accepted"] == (losses[winner] < before["loss"] - ACCEPT_EPS)
                if record["accepted"]:
                    assert record["config_after"] == record["candidates"][winner]["config"]
                    accepted_total += 1
                else:
                    assert record["config_after"] == record["config_before"]
                    rejected_total += 1
                assert record["state_sha256"] == state_hash(HarnessConfig(**record["config_after"]))
                if method in ("feedback", "no_rollback", "no_diagnosis"):
                    if record["accepted"] and record["candidate_gain"] > GAIN_THRESHOLD:
                        expected_scale = min(RADIUS_MAX, prev_scale * RADIUS_GROW)
                    else:
                        expected_scale = max(RADIUS_MIN, prev_scale * RADIUS_SHRINK)
                else:
                    expected_scale = 1.0
                assert close(record["proposal_scale_after"], expected_scale), "Radius update broken"
                assert record["feedback_evaluations_cumulative"] == len(record["candidates"]) * record["round"]
                after = evaluate(crowds[seed], reliability[seed], labels, splits["feedback"],
                                 HarnessConfig(**record["config_after"]))
                assert close(record["feedback_after"]["loss"], after["loss"])
                prev_hash, prev_config, prev_scale = (
                    record["state_sha256"], record["config_after"], record["proposal_scale_after"])
                iterations_checked += 1

    random_budget_checked = grid_checked = 0
    for seed in seeds:
        selection = read_json(output / "runs" / f"seed_{seed}" / "random_budget" / "selection.json")
        assert len(selection["candidates"]) == protocol["random_budget_size"], "Random budget size mismatch"
        losses = []
        for candidate in selection["candidates"]:
            config = HarnessConfig(**candidate["config"])
            metrics = evaluate(crowds[seed], reliability[seed], labels, splits["feedback"], config)
            assert close(metrics["loss"], candidate["feedback"]["loss"])
            assert candidate["state_sha256"] == state_hash(config)
            losses.append(metrics["loss"])
            random_budget_checked += 1
        winner = min(range(len(losses)), key=lambda index: (losses[index], index))
        assert selection["winner_slot"] == winner
        assert selection["chosen_config"] == selection["candidates"][winner]["config"]
        assert selection["chosen_state_sha256"] == state_hash(HarnessConfig(**selection["chosen_config"]))

        grid = read_json(output / "runs" / f"seed_{seed}" / "grid_feedback" / "selection.json")
        configs = grid_configs()
        assert len(grid["grid_losses"]) == len(configs) == grid["n_configs"], "Grid size mismatch"
        best_index = min(range(len(configs)), key=lambda index: (grid["grid_losses"][index], index))
        assert grid["winner_slot"] == best_index
        best_metrics = evaluate(crowds[seed], reliability[seed], labels, splits["feedback"], configs[best_index])
        assert close(best_metrics["loss"], grid["grid_losses"][best_index])
        assert grid["chosen_config"] == asdict(configs[best_index])
        grid_checked += 1

    for row in rows:
        seed, config = row["seed"], HarnessConfig(**row["final_config"])
        test_metrics = evaluate(crowds[seed], reliability[seed], labels, splits["test"], config)
        feedback_metrics = evaluate(crowds[seed], reliability[seed], labels, splits["feedback"], config)
        assert close(test_metrics["loss"], row["test_loss"]), "Test loss differs"
        assert close(test_metrics["coverage"], row["test_coverage"])
        assert close(test_metrics["selective_accuracy"], row["test_selective_accuracy"])
        assert close(feedback_metrics["loss"], row["feedback_loss"])
        assert row["state_sha256"] == state_hash(config)
    for seed in seeds:
        methods = {row["method"] for row in rows if row["seed"] == seed}
        assert methods == set(protocol["methods"]), "Missing method rows"
    budgets = {row["feedback_evaluations"] for row in rows if row["method"] in BUDGET_METHODS}
    assert budgets == {rounds * CANDIDATES}, "Unequal feedback evaluation budgets"
    for row in rows:
        if row["method"] == "no_rollback":
            assert row["feedback_evaluations"] == rounds * 2
        if row["method"] == "grid_feedback":
            assert row["feedback_evaluations"] == len(grid_configs())
    compare_values(read_json(output / "summary.json"), summarize(rows))
    return {
        "split_disjoint": True,
        "crowd_regenerated_exactly": True,
        "crowds_verified": len(seeds),
        "equal_feedback_evaluations": rounds * CANDIDATES,
        "budget_methods": BUDGET_METHODS,
        "verified_iteration_records": iterations_checked,
        "recomputed_candidates": candidates_recomputed,
        "accepted_rounds_total": accepted_total,
        "rejected_rounds_total": rejected_total,
        "random_budget_candidates_verified": random_budget_checked,
        "grid_selections_verified": grid_checked,
        "final_metric_rows_verified": len(rows),
        "summary_recomputed": True,
    }


def compare_reproduction(original, reproduction):
    first = read_json(original / "metrics.json")
    second = read_json(reproduction / "metrics.json")
    selected = {(row["seed"], row["method"]): row for row in first}
    for row in second:
        assert row == selected[(row["seed"], row["method"])], "Reproduction metrics differ"
    seeds = sorted({row["seed"] for row in second})
    for path in (reproduction / "runs").glob("seed_*/*/iterations.jsonl"):
        other_path = original / path.relative_to(reproduction)
        assert path.read_bytes() == other_path.read_bytes(), "Reproduction iteration log differs"
    for path in (reproduction / "runs").glob("seed_*/*/selection.json"):
        other_path = original / path.relative_to(reproduction)
        assert path.read_bytes() == other_path.read_bytes(), "Reproduction selection differs"
    for seed in seeds:
        left = read_json(original / "crowds" / f"seed_{seed}" / "worker_summary.json")["crowd_sha256"]
        right = read_json(reproduction / "crowds" / f"seed_{seed}" / "worker_summary.json")["crowd_sha256"]
        assert left == right, "Reproduction crowd differs"
    return {"exact_metrics_and_hashes": True, "exact_iteration_logs": True, "reproduced_seeds": seeds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--reproduction", type=Path)
    args = parser.parse_args()
    result = verify(args.results)
    if args.reproduction:
        result["reproduction"] = compare_reproduction(args.results, args.reproduction)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    (args.results / "verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
