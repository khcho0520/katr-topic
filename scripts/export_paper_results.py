"""논문의 추가 실험 결과를 공개용 형식으로 내보낸다.

runs/ 의 원기록에서 문서별 배정(assignments)을 제거해 results/additional_runs/ 에 저장하고,
배정이 있어야 계산되는 값(시드 간 안정성, 40개 분류 기준 외재적 지표)은 미리 계산해 함께 저장한다.
기사 제목은 어떤 출력에도 포함하지 않는다.

실행: .venv/bin/python scripts/export_paper_results.py --corpus-hash 5e4387964021
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import RUNS_DIR  # noqa: E402
from core.data.corpus_store import load_corpus  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "additional_runs"
MAIN_EXPERIMENT_SUFFIX = "5e438797"
ALPHA03_EXPERIMENT_SUFFIX = "5e438796"

DIRECT_LABELS = {
    "bertopic_kmeans_llm": "BERTopic-KMeans",
    "bertopic_full_centroid_recomputed": "BERTopic-full, words recomputed",
    "bertopic_full_reduce_ctfidf": "BERTopic-full, reduce_outliers (c-TF-IDF)",
    "bertopic_full_reduce_embeddings": "BERTopic-full, reduce_outliers (embeddings)",
    "katr_anchor_uniform_a06": "KATR, random anchor documents (alpha=0.6)",
    "katr_anchor_boundary_a06": "KATR, boundary anchor documents (alpha=0.6)",
}
RUN_FOLDERS = {
    "rev_extra_seeds": "seeds_47_61",
    "rev_k10": "k10",
    "rev_k40": "k40",
    "rev_qualit_budget": "qualit_budget",
}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def english_label(record: dict) -> str:
    c, name = record["config"], record["model_name"]
    if name == "bertopic":
        return "BERTopic-full" if c.get("assign_outliers") else "BERTopic"
    if name == "qualit":
        return "QualIT-combined" if c.get("representation") == "joint" else "QualIT"
    if name == "katr":
        if c.get("keyword_core_fraction", 1.0) < 1.0:
            return "KATR-core"
        return f"KATR (alpha={c['alpha']:g})"
    return name.upper()


def pair_stability(by_seed: dict[int, np.ndarray]) -> dict:
    """두 실행 모두에서 배정된 문서만 비교한 시드 쌍별 ARI."""
    values = []
    for a, b in itertools.combinations(sorted(by_seed), 2):
        x, y = by_seed[a], by_seed[b]
        mask = (x >= 0) & (y >= 0)
        values.append(float(adjusted_rand_score(x[mask], y[mask])))
    return {"mean": round(float(np.mean(values)), 4), "sd": round(float(np.std(values, ddof=1)), 4),
            "n_pairs": len(values), "pairs": [round(v, 4) for v in values]}


def majority(values) -> object:
    return Counter(values).most_common(1)[0][0]


def level2_metrics(assign: np.ndarray, level2: np.ndarray, top: np.ndarray, listed: list[set]) -> dict:
    idx = np.where(assign >= 0)[0]
    a = assign[idx]
    pure = lenient = 0
    for t in np.unique(a):
        members = idx[a == t]
        pure += Counter(level2[members]).most_common(1)[0][1]
        major = majority(top[members])
        lenient += sum(major in listed[i] for i in members)
    return {"nmi2": round(float(normalized_mutual_info_score(level2[idx], a)), 4),
            "ari2": round(float(adjusted_rand_score(level2[idx], a)), 4),
            "pur2": round(pure / len(idx), 4), "lpur": round(lenient / len(idx), 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-hash", required=True)
    args = parser.parse_args()

    corpus = load_corpus(args.corpus_hash)
    paths = [[p.strip().split(">") for p in str(d.meta.get("category") or "").split("|") if p.strip()]
             for d in corpus.docs]
    top = np.array([p[0][0].strip() for p in paths])
    level2 = np.array([">".join(s.strip() for s in p[0][:2]) for p in paths])
    listed = [{q[0].strip() for q in p} for p in paths]
    print(f"문서 {len(paths):,}건, 대분류 {len(set(top))}종, 중분류 {len(set(level2))}종")

    stability: dict[str, dict] = {}
    extrinsic: dict[str, list] = {}

    direct = defaultdict(dict)
    for path in sorted((RUNS_DIR / "review_experiments").glob("*_s*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("name") in DIRECT_LABELS:
            label = DIRECT_LABELS[record["name"]]
            assign = np.array(record.pop("assignments"))
            direct[label][record["seed"]] = assign
            extrinsic.setdefault(label, []).append({"seed": record["seed"], **level2_metrics(assign, level2, top, listed)})
            record["paper_label"] = label
        write_json(OUT / "direct" / path.name, record)
    for label, runs in direct.items():
        stability[label] = pair_stability(runs)
    write_json(OUT / "direct" / "stability_decomp.json",
               json.loads((RUNS_DIR / "review_experiments" / "stability_decomp.json").read_text(encoding="utf-8")))

    main_runs = defaultdict(dict)
    for suffix in (MAIN_EXPERIMENT_SUFFIX, ALPHA03_EXPERIMENT_SUFFIX):
        folder = next(RUNS_DIR.glob(f"exp_*_{suffix}"))
        published = {p.name for p in (RESULTS / "runs").glob("*.json")}
        for path in folder.glob("*.json"):
            if path.name not in published:
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("assignments"):
                main_runs[english_label(record)].setdefault(record["seed"], np.array(record["assignments"]))

    for source, target in RUN_FOLDERS.items():
        groups = defaultdict(dict)
        for path in sorted((RUNS_DIR / source).glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            label = english_label(record)
            assign = np.array(record.pop("assignments"))
            key = f"{label}, LLM budget {record['config']['max_llm_docs']}" if source == "rev_qualit_budget" else label
            groups[key][record["seed"]] = assign
            record["paper_label"] = key
            write_json(OUT / target / path.name, record)
        for key, runs in groups.items():
            stability[f"{key} [{target}]"] = pair_stability(runs)
            if source == "rev_extra_seeds" and key in main_runs:
                stability[f"{key} [20 seeds]"] = pair_stability({**main_runs[key], **runs})

    write_json(RESULTS / "stability_additional.json", {
        "note": "ARI between the document assignments of seed pairs, on documents assigned in both runs.",
        "settings": stability})

    # 기존 10개 설정의 공개 값과 같은 방식으로 계산되는지 확인한 뒤 새 설정을 추가한다
    level2_path = RESULTS / "extrinsic_level2.json"
    table = json.loads(level2_path.read_text(encoding="utf-8"))
    mismatches = 0
    for label, rows in table["settings"].items():
        runs = main_runs.get(label.replace("(a=", "(alpha="))
        if runs is None:
            continue
        for row in rows:
            got = level2_metrics(runs[row["seed"]], level2, top, listed)
            mismatches += any(abs(got[k] - row[k]) > 2e-4 for k in got)
    print(f"기존 extrinsic_level2 값과의 불일치: {mismatches}건")
    if mismatches:
        raise SystemExit("계산 방식이 기존 값과 달라 저장하지 않습니다.")
    table["settings"].update(extrinsic)
    write_json(level2_path, table)
    print("저장 완료:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
