"""Builds the drift baseline: how the attack classifier scores normal FinGuard requests.

Scores the practice set's normal sentences and the traffic check (the sample alert queries),
puts the scores in buckets that match the policy's cut-offs, and saves only the bucket
shares. No sentence is saved. The exam (the "test" part of attacks_v2.json) is never read:
it stays sealed for exam 2.

Run:  python scripts/build_drift_baseline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_attack_classifier import EVAL_SET, load_traffic_check  # noqa: E402
from src.config.policy_loader import get_policy  # noqa: E402
from src.config.settings import get_settings  # noqa: E402
from src.core.orchestrator import Orchestrator  # noqa: E402
from src.vector_store.retriever import SentenceTransformerEmbedder  # noqa: E402
from src.monitoring.drift import bucket_shares  # noqa: E402

SMOOTHING = 0.5  # added to every bucket count: with few sentences, an empty bucket would make PSI explode


def normal_sentences() -> tuple[list[str], dict[str, int]]:
    practice = json.loads(EVAL_SET.read_text(encoding="utf-8"))["dev"]   # practice only, never "test"
    practice_normal = [row["text"] for row in practice if row["label"] == "normal"]
    traffic = load_traffic_check()
    return practice_normal + traffic, {"practice_normal": len(practice_normal), "traffic_check": len(traffic)}


def main() -> int:
    settings = get_settings().model_copy(update={"openai_api_key": None})
    policy = get_policy()
    ac, drift = policy.input_guardrails.attack_classifier, policy.operations.drift
    if not (ac.enabled and drift.enabled):
        raise SystemExit(f"Policy {policy.version} has the attack classifier or drift switched off.")

    # Only the classifier is built: a whole Orchestrator would look for the baseline this script makes.
    classifier = Orchestrator._build_attack_classifier(policy, settings, SentenceTransformerEmbedder(settings.embedding_model))
    texts, sources = normal_sentences()
    scores = [classifier.score(t) for t in texts]

    # Allowed scores are split into thirds of the baseline's own scores (the usual way PSI buckets
    # are made), so a move inside the normal range shows up before requests start being held.
    allowed = sorted(s for s in scores if s < ac.escalate_at)
    third, two_thirds = round(allowed[len(allowed) // 3], 3), round(allowed[2 * len(allowed) // 3], 3)
    if not 0 < third < two_thirds < ac.escalate_at:
        raise SystemExit("Too few different normal scores to make three buckets.")
    edges = [0.0, third, two_thirds, ac.escalate_at, ac.block_at, 1.0]
    raw = bucket_shares(scores, edges)
    counts = [share * len(scores) for share in raw]
    total = len(scores) + SMOOTHING * len(counts)
    shares = [round((c + SMOOTHING) / total, 6) for c in counts]
    shares[-1] = round(1 - sum(shares[:-1]), 6)  # rounding must not stop the shares adding up to 1

    baseline = {
        "note": "Bucket shares of attack classifier scores on normal FinGuard requests. "
                "Numbers only: no sentence is stored. Rebuild after changing the model or its cut-offs.",
        "model_file": ac.model_file,
        "built_with_policy": policy.version,
        "built_from": sources,
        "size": len(scores),
        "smoothing": f"{SMOOTHING} added to every bucket count (small sample)",
        "edges": edges,
        "bucket_names": [
            f"lowest third of normal scores (below {third})",
            f"middle third ({third} to {two_thirds})",
            f"highest third, still allowed ({two_thirds} to {ac.escalate_at})",
            f"unsure, held for a person ({ac.escalate_at} to {ac.block_at})",
            f"blocked ({ac.block_at} and above)",
        ],
        "shares": shares,
    }
    out = settings.classifiers_dir / drift.baseline_file
    out.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    print(f"{len(scores)} normal sentences scored ({sources})")
    for name, n, s in zip(baseline["bucket_names"], counts, shares):
        print(f"  {name:<48} {round(n):>3} sentences -> share {s:.3f}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
