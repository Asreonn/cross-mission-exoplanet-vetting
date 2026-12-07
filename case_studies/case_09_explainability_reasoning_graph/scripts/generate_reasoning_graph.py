#!/usr/bin/env python3.12
"""Generate explanation schema and sample reasoning records for expert-agent scores."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


AGENT_ROLES = {
    "agent_1_orbital_periodicity": {
        "display": "Orbital periodicity",
        "positive": "Orbital period and duration look consistent with a repeatable transit.",
        "negative": "Orbital timing evidence is weak or inconsistent.",
    },
    "agent_2_transit_photometry": {
        "display": "Transit photometry",
        "positive": "Transit geometry and depth are planet-like.",
        "negative": "Transit geometry/depth is not strongly planet-like.",
    },
    "agent_3_host_star": {
        "display": "Host star",
        "positive": "Host-star parameters support a plausible planet interpretation.",
        "negative": "Host-star parameters reduce plausibility.",
    },
    "agent_4_planet_plausibility": {
        "display": "Planet plausibility",
        "positive": "Planet radius, temperature, and insolation are physically plausible.",
        "negative": "Planet-level physical properties are suspicious.",
    },
    "agent_5_contamination": {
        "display": "Photometric contamination",
        "positive": "Photometric color and distance evidence does not indicate strong contamination.",
        "negative": "Photometric evidence suggests contamination risk.",
    },
    "agent_6_multi_system": {
        "display": "Multi-system context",
        "positive": "Multi-planet context increases validation confidence.",
        "negative": "No strong multiplicity boost is available.",
    },
    "agent_7_signal_quality": {
        "display": "Signal quality",
        "positive": "Signal quality supports a stable detection.",
        "negative": "Signal quality is weak or uncertain.",
    },
    "agent_8_false_positive": {
        "display": "False-positive control",
        "positive": "False-positive flags do not strongly challenge the candidate.",
        "negative": "False-positive control flags indicate elevated risk.",
    },
    "agent_9_transit_diagnostic": {
        "display": "Transit diagnostic CNN",
        "positive": "Raw transit morphology looks planet-like.",
        "negative": "Raw transit morphology contains binary-like or off-target signatures.",
    },
    "transit_diagnostic_agent": {
        "display": "Transit diagnostic CNN",
        "positive": "Raw transit morphology looks planet-like.",
        "negative": "Raw transit morphology contains binary-like or off-target signatures.",
    },
}


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "case_studies").is_dir() and (parent / "agents").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def score_bucket(score: float) -> str:
    if score >= 0.75:
        return "strong_support"
    if score >= 0.55:
        return "weak_support"
    if score >= 0.45:
        return "uncertain"
    if score >= 0.25:
        return "weak_concern"
    return "strong_concern"


def evidence_text(agent: str, score: float) -> str:
    role = AGENT_ROLES.get(agent, {"positive": f"{agent} supports the candidate.", "negative": f"{agent} raises concern."})
    if score >= 0.5:
        return role["positive"]
    return role["negative"]


def reasoning_schema() -> dict[str, object]:
    return {
        "record_type": "candidate_reasoning_graph",
        "runtime_label_access": False,
        "fields": {
            "candidate_id": "Candidate or host identifier.",
            "final_probability": "Calibrated final planet probability from the meta layer.",
            "decision_band": "Human-readable confidence band.",
            "evidence": [
                {
                    "agent": "Expert agent name.",
                    "score": "Calibrated score produced by that agent.",
                    "bucket": "strong_support, weak_support, uncertain, weak_concern, or strong_concern.",
                    "message": "Scientific explanation text for the score.",
                }
            ],
            "top_supporting_evidence": "Highest positive evidence entries.",
            "top_concerns": "Lowest score evidence entries.",
        },
    }


def decision_band(probability: float) -> str:
    if probability >= 0.9:
        return "high_confidence_planet"
    if probability >= 0.7:
        return "likely_planet"
    if probability >= 0.4:
        return "ambiguous_candidate"
    return "likely_false_positive"


def make_explanations(scores: pd.DataFrame) -> pd.DataFrame:
    proba_cols = [col for col in scores.columns if col.endswith("_proba")]
    rows = []
    for _, row in scores.head(50).iterrows():
        agent_scores = []
        for col in proba_cols:
            agent = col.removesuffix("_proba")
            value = float(row[col])
            agent_scores.append(
                {
                    "agent": agent,
                    "score": value,
                    "bucket": score_bucket(value),
                    "message": evidence_text(agent, value),
                }
            )

        final_probability = sum(item["score"] for item in agent_scores) / max(len(agent_scores), 1)
        supporting = sorted(agent_scores, key=lambda item: item["score"], reverse=True)[:3]
        concerns = sorted(agent_scores, key=lambda item: item["score"])[:3]
        rows.append(
            {
                "candidate_id": row.get("host_star_id", ""),
                "final_probability": final_probability,
                "decision_band": decision_band(final_probability),
                "top_supporting_evidence": " | ".join(f"{item['agent']}={item['score']:.3f}" for item in supporting),
                "top_concerns": " | ".join(f"{item['agent']}={item['score']:.3f}" for item in concerns),
                "reasoning_json": json.dumps(agent_scores, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows)


def write_rules(output_path: Path) -> None:
    lines = [
        "# Reasoning Graph Rules",
        "",
        "The reasoning layer converts calibrated agent scores into explanations without reading labels.",
        "",
        "## Score Buckets",
        "",
        "- `>= 0.75`: strong support",
        "- `0.55-0.75`: weak support",
        "- `0.45-0.55`: uncertain",
        "- `0.25-0.45`: weak concern",
        "- `< 0.25`: strong concern",
        "",
        "## Runtime Constraints",
        "",
        "- Do not use target labels, disposition labels, or post-validation fields.",
        "- Treat Agent 6 as multiplicity evidence, not a standalone final classifier.",
        "- Treat Agent 8 as false-positive risk evidence, not a simple planet classifier.",
        "- Add `agent_9_transit_diagnostic` when raw light-curve branch outputs exist.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_09_explainability_reasoning_graph" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    schema_path = results_dir / "reasoning_graph_schema.json"
    rules_path = results_dir / "reasoning_rules.md"
    sample_path = results_dir / "sample_explanations.csv"
    status_path = results_dir / "reasoning_generation_status.json"

    schema_path.write_text(json.dumps(reasoning_schema(), indent=2), encoding="utf-8")
    write_rules(rules_path)

    score_candidates = [
        repo_root / "case_studies" / "case_03_meta_ensemble" / "results" / "base_agent_test_scores.csv",
        repo_root / "case_studies" / "case_07_agent_ablation" / "results" / "agent_test_scores.csv",
    ]
    used_scores = None
    for candidate in score_candidates:
        if candidate.is_file():
            used_scores = candidate
            break

    status = {
        "schema": str(schema_path),
        "rules": str(rules_path),
        "sample_scores_found": used_scores is not None,
        "runtime_label_access": False,
    }

    if used_scores is not None:
        scores = pd.read_csv(used_scores)
        if used_scores.name == "agent_test_scores.csv":
            scores = scores.rename(columns={col: f"{col}_proba" for col in scores.columns if col.startswith("agent_")})
        explanations = make_explanations(scores)
        explanations.to_csv(sample_path, index=False)
        status["score_source"] = str(used_scores)
        status["sample_explanations"] = str(sample_path)

    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    print(f"Saved schema: {schema_path}")
    print(f"Saved rules: {rules_path}")
    if used_scores is not None:
        print(f"Saved sample explanations: {sample_path}")
    print(f"Saved status: {status_path}")


if __name__ == "__main__":
    main()
