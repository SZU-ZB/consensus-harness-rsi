"""Post-experiment mechanism audit using gold and feedback data only (no test access).

Re-runs the feedback loop of one seed for more rounds in a fresh directory,
asserts that the primary rounds are reproduced exactly, and records what the
state machine does after rejected proposals.
"""

import argparse
import json
from pathlib import Path

from run_experiment import estimate_reliability, load_split, make_crowd, run_search, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("diagnostic_extension"))
    parser.add_argument("--primary", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Use an empty output directory")
    features, labels, splits, _ = load_split()
    crowd = make_crowd(args.seed, labels, features)
    reliability, _, _ = estimate_reliability(crowd, labels, splits["gold"])
    _, logs = run_search("feedback", args.seed, crowd, reliability, labels, splits["feedback"],
                         args.rounds, args.output)
    primary_path = args.primary / "runs" / f"seed_{args.seed}" / "feedback" / "iterations.jsonl"
    primary = [json.loads(line) for line in primary_path.read_text(encoding="utf-8").splitlines()]
    assert logs[:len(primary)] == primary, "Audit must reproduce all primary rounds"
    n = len(primary)
    following = logs[n]
    report = {
        "purpose": "事后机制审计：在只用金标与反馈集数据的前提下延长种子 "
                   f"{args.seed} 的反馈闭环，检验主实验轮次可逐条复现以及拒绝候选后的状态继承。"
                   "主实验十种子八轮协议与结果保持原值。",
        "seed": args.seed, "primary_rounds": n, "audit_rounds": args.rounds,
        "primary_rounds_exact_match": True, "test_evaluations": 0,
        "primary_rejected_rounds": [r["round"] for r in primary if not r["accepted"]],
        "last_primary_round": {
            "round": primary[-1]["round"], "accepted": primary[-1]["accepted"],
            "diagnosis": primary[-1]["diagnosis"],
            "feedback_before_loss": primary[-1]["feedback_before"]["loss"],
            "feedback_after_loss": primary[-1]["feedback_after"]["loss"],
            "config_before": primary[-1]["config_before"], "config_after": primary[-1]["config_after"],
            "state_sha256": primary[-1]["state_sha256"],
            "proposal_scale_before": primary[-1]["proposal_scale_before"],
            "proposal_scale_after": primary[-1]["proposal_scale_after"],
        },
        "first_audit_round": {
            "round": following["round"], "diagnosis": following["diagnosis"],
            "inherited_state_matches_previous": following["parent_state_sha256"] == primary[-1]["state_sha256"],
            "inherited_scale_matches_previous": following["proposal_scale_before"] == primary[-1]["proposal_scale_after"],
            "accepted": following["accepted"],
            "feedback_before_loss": following["feedback_before"]["loss"],
            "feedback_after_loss": following["feedback_after"]["loss"],
            "candidates": [{"slot": c["slot"], "move": c["move"], "config": c["config"],
                            "feedback_loss": c["feedback"]["loss"]} for c in following["candidates"]],
            "config_after": following["config_after"], "proposal_scale_after": following["proposal_scale_after"],
        },
        "later_audit_rounds": [
            {"round": r["round"], "diagnosis": r["diagnosis"], "accepted": r["accepted"],
             "feedback_before_loss": r["feedback_before"]["loss"],
             "feedback_after_loss": r["feedback_after"]["loss"],
             "config_after": r["config_after"], "proposal_scale_after": r["proposal_scale_after"]}
            for r in logs[n + 1:]
        ],
    }
    write_json(args.output / "audit_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
