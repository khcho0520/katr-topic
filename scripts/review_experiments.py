"""심사 대응 추가 실험 일괄 실행기 (논문 v12 기준).

모든 실험을 Mac mini에서 순차 실행하며, 완료된 단위는 건너뛴다(재개 가능).
결과는 runs/review_experiments/ (직접 계산 실험) 와 runs/rev_* (run_experiment 기반 실험) 에 저장되고,
`--summarize` 로 요약 표(results/review_summary.md)를 만든다.

실험 목록 (기본 순서 = 실행 시간이 짧은 것부터):
  anchor_diag        (M3)  토픽별 cos(anchor, centroid), α별·반복별 재배정 문서 수, 검증 통과율
  anchor_alt         (M3)  앵커 설계 대안: uniform(토픽 내 무작위 15건) / boundary(중심에서 먼 15건) 로 α=0.6 재실행
  bertopic_kmeans    (M1)  BERTopic(UMAP 동일 + KMeans K=20 + c-TF-IDF + LLM 한 문장 설명)
  bertopic_full_fix  (M4)  BERTopic-full 재배정 후 c-TF-IDF 재계산 + reduce_outliers 전략(embeddings, c-tf-idf)
  stability_decomp   (M7)  UMAP 시드 고정 vs 클러스터러 시드 고정 2×2 분해 (KATR-core, BERTopic)
  k_sensitivity      (M11) K ∈ {10, 40}: KATR-core, BERTopic, BERTopic-full, QualIT
  extra_seeds        (M8)  시드 47~61 추가 실행: 논문 10개 설정 전부 (LLM 캐시 재사용)
  qualit_budget      (M5)  QualIT LLM 예산 5,000 / 20,000 (--qualit-all 시 전 문서)

실행 (프로젝트 루트, Ollama 실행 중):
  nohup .venv/bin/python scripts/review_experiments.py --corpus-hash 5e4387964021 --exp all \
        > runs/review_experiments.log 2>&1 &
  tail -f runs/review_experiments.log
요약:
  .venv/bin/python scripts/review_experiments.py --corpus-hash 5e4387964021 --summarize
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DEFAULT_LLM_MODEL, RUNS_DIR  # noqa: E402
from core.data.corpus_store import load_corpus  # noqa: E402
from core.data.prepare import get_corpus_embeddings  # noqa: E402
from core.metrics.suite import evaluate  # noqa: E402
from core.types import TopicResult  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("review")

OUT = RUNS_DIR / "review_experiments"
OUT.mkdir(parents=True, exist_ok=True)
K = 20
TOP = 10
ALL_EXPS = ["anchor_diag", "anchor_alt", "bertopic_kmeans", "bertopic_full_fix", "stability_decomp",
            "k_sensitivity", "extra_seeds", "qualit_budget"]


# ====================================================================== helpers
def _normalize(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def _vectorizer(corpus):
    from sklearn.feature_extraction.text import CountVectorizer

    token_map = {t: toks for t, toks in zip(corpus.texts, corpus.tokenized)}

    def analyzer(doc):
        if doc in token_map:
            return token_map[doc]
        from core.data.tokenize_ko import tokenize
        return tokenize(doc)

    return CountVectorizer(analyzer=analyzer, lowercase=False)


def _umap(seed, n):
    from umap import UMAP
    return UMAP(n_neighbors=min(15, max(2, n - 1)), n_components=min(5, max(2, n - 2)),
                min_dist=0.0, metric="cosine", random_state=seed)


def _hdbscan(n):
    from hdbscan import HDBSCAN
    return HDBSCAN(min_cluster_size=150 if n > 3000 else max(3, n // 20), metric="euclidean",
                   cluster_selection_method="eom", prediction_data=False)


def _keywords_from(topic_model, assignments):
    kws = {}
    for tid in sorted(set(int(t) for t in assignments)):
        if tid < 0:
            continue
        terms = topic_model.get_topic(tid) or []
        kws[tid] = [str(w) for w, _ in terms[:TOP] if str(w).strip()]
    return kws


def _llm_labels(corpus, assignments, keywords):
    """BERTopic representation_model=LLM 에 해당: c-TF-IDF 키워드 + 샘플 헤드라인으로 한 문장 요약."""
    from core.llm.ollama_client import get_default_client
    from core.models.qualit import labeling

    llm = get_default_client()
    texts = corpus.texts
    sizes = {t: int(np.sum(assignments == t)) for t in keywords}
    labels, acc = {}, []
    for tid in sorted(keywords, key=lambda t: -sizes[t]):
        sample = [texts[i] for i in np.where(assignments == tid)[0][:2]]
        theme = labeling.distill_theme(keywords[tid][:TOP], sample, llm, DEFAULT_LLM_MODEL, other_themes=acc)
        labels[tid] = theme or ", ".join(keywords[tid][:4])
        acc.append(labels[tid])
    return labels


def _done(name, seed):
    return (OUT / f"{name}_s{seed}.json").exists()


def _record(name, seed, corpus, emb, assignments, keywords, labels, extra=None):
    res = TopicResult(model_name=name, config_hash=name, seed=seed, assignments=np.asarray(assignments, dtype=int),
                      topic_keywords=keywords, topic_labels=labels)
    rep = evaluate(res, corpus, emb)
    topics = {str(t): {"label": labels.get(t, ""), "keywords": keywords.get(t, [])[:TOP], "size": int(np.sum(res.assignments == t))}
              for t in res.topic_ids}
    rec = {"name": name, "seed": seed, "metrics": {k: float(v) for k, v in rep.scalars.items()},
           "topics": topics, "assignments": [int(a) for a in res.assignments], "extra": extra or {}}
    (OUT / f"{name}_s{seed}.json").write_text(json.dumps(rec, ensure_ascii=False))
    m = rec["metrics"]
    log.info("%-34s s%d: coh=%.3f npmi=%.3f div=%.3f nmi=%.3f ari=%.3f pur=%.3f cov=%.3f K=%d maxshare=%.1f%%",
             name, seed, m.get("coherence_emb", 0), m.get("npmi", 0), m.get("diversity", 0), m.get("nmi", 0),
             m.get("ari", 0), m.get("purity", 0), m.get("coverage", 0), int(m.get("n_topics_found", 0)),
             m.get("topic_size_max", 0) / len(corpus) * 100)
    return rec


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    a = np.asarray(a); b = np.asarray(b); m = (a >= 0) & (b >= 0)
    return float(adjusted_rand_score(a[m], b[m]))


# ====================================================================== KATR internals (shared)
def _katr_parts(corpus, emb, seed, umap_seed=None, kmeans_seed=None, k=K):
    """KATR 1단계를 UMAP 시드와 K-means 시드를 분리해 실행. 반환: 초기 할당."""
    from sklearn.cluster import KMeans

    umap_seed = seed if umap_seed is None else umap_seed
    kmeans_seed = seed if kmeans_seed is None else kmeans_seed
    n = len(emb)
    space = np.asarray(_umap(umap_seed, n).fit_transform(emb), dtype=np.float32) if n > 20 else emb
    kk = max(2, min(int(k), n - 1))
    return KMeans(n_clusters=kk, random_state=kmeans_seed, n_init=10).fit_predict(space).astype(int)


def _centroid_refine(emb_norm, init, iters=3):
    """α = 1 재배정(중심점만) — KATR-core의 배정과 동일."""
    from core.models import katr_model as km
    cfg = km.KATRConfig(n_topics=K, alpha=1.0, refine_iters=iters)
    model = km.KATRModel(cfg)
    tids = sorted(set(int(a) for a in init if a >= 0))
    dummy = {t: _normalize(emb_norm[init == t].mean(axis=0, keepdims=True))[0] for t in tids}
    assign, logs = model._anchor_refinement(emb_norm, init, dummy, cfg)
    return assign, logs


def _build_anchors_mode(model, corpus, emb, emb_norm, assignments, cfg, mode="nearest", seed=0):
    """katr_model._build_anchors 와 동일하되 대표 문서 선택 방식(mode)을 바꾼다.
    nearest: 중심점 최근접 15건(원 방식) / uniform: 풀 소속 멤버 중 무작위 15건 / boundary: 중심점에서 가장 먼 15건."""
    from core.models.qualit import hallucination, labeling
    from core.models.qualit.candidates import select_candidate_indices
    from core.models.qualit.keyphrase import extract_keyphrases

    rng = np.random.default_rng(seed)
    texts = corpus.texts
    pool = select_candidate_indices(emb, cfg.anchor_pool_size)
    pool_set = set(pool)
    topic_ids = sorted(set(int(a) for a in assignments if a >= 0))
    anchor_doc_indices, docs_by_topic = [], {}
    for tid in topic_ids:
        member = np.where(assignments == tid)[0]
        member_in_pool = [i for i in member if i in pool_set]
        if not member_in_pool:
            member_in_pool = member.tolist()[: cfg.anchor_docs_per_topic]
        centroid = _normalize(emb[member].mean(axis=0, keepdims=True))
        sims = (emb_norm[member_in_pool] @ centroid.T).ravel()
        if mode == "nearest":
            ranked = [member_in_pool[i] for i in np.argsort(-sims)]
        elif mode == "boundary":
            ranked = [member_in_pool[i] for i in np.argsort(sims)]
        elif mode == "uniform":
            ranked = list(rng.permutation(member_in_pool))
        else:
            raise ValueError(mode)
        chosen = [int(i) for i in ranked[: cfg.anchor_docs_per_topic]]
        docs_by_topic[tid] = chosen
        anchor_doc_indices.extend(chosen)
    anchor_doc_indices = sorted(set(anchor_doc_indices))
    kps_all = extract_keyphrases(texts, model.llm, cfg.keyphrase_model, max_per_doc=cfg.keyphrases_per_doc,
                                 candidate_indices=anchor_doc_indices)
    unique = sorted({kp for kps in kps_all for kp in kps})
    kp_matrix = model.embedder.embed_texts(unique) if unique else np.zeros((0, emb.shape[1]), dtype=np.float32)
    lookup = {kp: kp_matrix[i] for i, kp in enumerate(unique)}
    stats = {}
    if cfg.hallucination_filter != "none":
        kps_all, stats = hallucination.filter_keyphrases(cfg.hallucination_filter, kps_all, emb, lookup,
                                                         threshold=cfg.hallucination_threshold)
    anchors, anchor_kps = {}, {}
    for tid in topic_ids:
        vecs, kps = [], []
        for di in docs_by_topic[tid]:
            for kp in kps_all[di]:
                v = lookup.get(kp)
                if v is not None:
                    vecs.append(v); kps.append(kp)
        a = np.mean(np.stack(vecs), axis=0) if vecs else emb[assignments == tid].mean(axis=0)
        anchors[tid] = a / max(float(np.linalg.norm(a)), 1e-9)
        anchor_kps[tid] = labeling.keyphrase_keywords(kps, top_k=15)
    return anchors, anchor_kps, len(anchor_doc_indices), {k: float(v) for k, v in stats.items()}


def _katr_finish(model, corpus, emb, emb_norm, assignments, anchor_kps, cfg, core_fraction=1.0):
    """4단계: c-TF-IDF 키워드(+코어 문서) 와 LLM 주제문."""
    from core.models.qualit import labeling
    topic_ids = sorted(set(int(a) for a in assignments if a >= 0))
    topic_token_docs = {}
    for tid in topic_ids:
        member = np.where(assignments == tid)[0]
        if core_fraction < 1.0 and len(member) > 3:
            centroid = _normalize(emb[member].mean(axis=0, keepdims=True))
            sims = (emb_norm[member] @ centroid.T).ravel()
            n_core = max(3, int(np.ceil(len(member) * core_fraction)))
            member = member[np.argsort(-sims)[:n_core]]
        topic_token_docs[tid] = [corpus.tokenized[i] for i in member]
    keywords = labeling.ctfidf_keywords(topic_token_docs)
    labels = model._build_labels(corpus, assignments, topic_ids, keywords, anchor_kps, cfg)
    return keywords, labels


# ====================================================================== (M3) anchor_diag
def exp_anchor_diag(corpus, emb, seed):
    if (OUT / f"anchor_diag_s{seed}.json").exists():
        log.info("anchor_diag s%d exists — skip", seed); return
    from core.models import katr_model as km
    cfg = km.KATRConfig(n_topics=K)
    model = km.KATRModel(cfg)
    emb = np.asarray(emb, dtype=np.float32); emb_norm = _normalize(emb)
    init = model._initial_clustering(emb, seed, cfg)
    anchors, anchor_kps, n_llm, stats = _build_anchors_mode(model, corpus, emb, emb_norm, init, cfg, "nearest", seed)
    cos = {}
    for tid, a in anchors.items():
        c = _normalize(emb_norm[init == tid].mean(axis=0, keepdims=True))[0]
        cos[int(tid)] = float(np.dot(a, c))
    cv = np.array(list(cos.values()))
    # 앵커 간 유사도 (앵커가 서로 구분되는가) 와 중심점 간 유사도
    A = np.stack([anchors[t] for t in sorted(anchors)]); C = np.stack([_normalize(emb_norm[init == t].mean(axis=0, keepdims=True))[0] for t in sorted(anchors)])
    off = ~np.eye(len(A), dtype=bool)
    per_alpha, final = {}, {}
    for alpha in (0.3, 0.6, 1.0):
        assign, logs = model._anchor_refinement(emb_norm, init, anchors, dataclasses.replace(cfg, alpha=alpha))
        final[alpha] = assign
        per_alpha[str(alpha)] = {"reassigned_per_iter": [int(x) for x in logs],
                                 "changed_vs_initial_pct": float(np.mean(assign != init) * 100),
                                 "ari_vs_initial": _ari(init, assign)}
    rec = {"seed": seed, "n_llm_docs": int(n_llm), "keyphrase_filter_stats": stats,
           "cos_anchor_centroid": cos,
           "cos_summary": {"mean": float(cv.mean()), "min": float(cv.min()), "max": float(cv.max())},
           "mean_offdiag_cos_anchor_anchor": float((A @ A.T)[off].mean()),
           "mean_offdiag_cos_centroid_centroid": float((C @ C.T)[off].mean()),
           "per_alpha": per_alpha,
           "docs_differing_alpha06_vs_alpha1_pct": float(np.mean(final[0.6] != final[1.0]) * 100),
           "docs_differing_alpha03_vs_alpha1_pct": float(np.mean(final[0.3] != final[1.0]) * 100),
           "ari_alpha06_vs_alpha1": _ari(final[0.6], final[1.0]), "ari_alpha03_vs_alpha1": _ari(final[0.3], final[1.0])}
    (OUT / f"anchor_diag_s{seed}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    log.info("anchor_diag s%d: LLM docs=%d filter=%s cos(anchor,centroid) mean=%.3f [%.3f, %.3f]; anchor-anchor=%.3f centroid-centroid=%.3f",
             seed, n_llm, stats, cv.mean(), cv.min(), cv.max(), rec["mean_offdiag_cos_anchor_anchor"], rec["mean_offdiag_cos_centroid_centroid"])
    for k, v in per_alpha.items():
        log.info("   alpha=%s reassigned/iter=%s changed_vs_init=%.2f%% ARI(init)=%.3f", k, v["reassigned_per_iter"], v["changed_vs_initial_pct"], v["ari_vs_initial"])
    log.info("   alpha0.6 vs 1: %.2f%% differ (ARI %.3f); alpha0.3 vs 1: %.2f%% (ARI %.3f)",
             rec["docs_differing_alpha06_vs_alpha1_pct"], rec["ari_alpha06_vs_alpha1"], rec["docs_differing_alpha03_vs_alpha1_pct"], rec["ari_alpha03_vs_alpha1"])


# ====================================================================== (M3) anchor_alt
def exp_anchor_alt(corpus, emb, seed):
    from core.models import katr_model as km
    emb = np.asarray(emb, dtype=np.float32); emb_norm = _normalize(emb)
    for mode in ("uniform", "boundary"):
        name = f"katr_anchor_{mode}_a06"
        if _done(name, seed):
            log.info("%s s%d exists — skip", name, seed); continue
        cfg = km.KATRConfig(n_topics=K, alpha=0.6)
        model = km.KATRModel(cfg)
        init = model._initial_clustering(emb, seed, cfg)
        anchors, anchor_kps, n_llm, stats = _build_anchors_mode(model, corpus, emb, emb_norm, init, cfg, mode, seed)
        c = np.array([float(np.dot(anchors[t], _normalize(emb_norm[init == t].mean(axis=0, keepdims=True))[0])) for t in anchors])
        assign, logs = model._anchor_refinement(emb_norm, init, anchors, cfg)
        a1, _ = model._anchor_refinement(emb_norm, init, anchors, dataclasses.replace(cfg, alpha=1.0))
        keywords, labels = _katr_finish(model, corpus, emb, emb_norm, assign, anchor_kps, cfg, core_fraction=1.0)
        _record(name, seed, corpus, emb, assign, keywords, labels,
                {"anchor_mode": mode, "n_llm_docs": int(n_llm), "filter_stats": stats,
                 "cos_anchor_centroid_mean": float(c.mean()), "reassigned_per_iter": [int(x) for x in logs],
                 "docs_differing_vs_alpha1_pct": float(np.mean(assign != a1) * 100), "ari_vs_alpha1": _ari(assign, a1)})


# ====================================================================== (M1) bertopic_kmeans
def exp_bertopic_kmeans(corpus, emb, seed, use_llm=True):
    name = "bertopic_kmeans_llm"
    if _done(name, seed):
        log.info("%s s%d exists — skip", name, seed); return
    from bertopic import BERTopic
    from sklearn.cluster import KMeans

    t0 = time.perf_counter()
    tm = BERTopic(language="multilingual", embedding_model=None, umap_model=_umap(seed, len(corpus)),
                  hdbscan_model=KMeans(n_clusters=K, random_state=seed, n_init=10),
                  vectorizer_model=_vectorizer(corpus), verbose=False)
    topics, _ = tm.fit_transform(corpus.texts, embeddings=np.asarray(emb, dtype=np.float64))
    a = np.array(topics, dtype=int)
    kws = _keywords_from(tm, a)
    labels = _llm_labels(corpus, a, kws) if use_llm else {t: ", ".join(k[:4]) for t, k in kws.items()}
    _record(name, seed, corpus, emb, a, kws, labels, {"runtime_sec": time.perf_counter() - t0})


# ====================================================================== (M4) bertopic_full_fix
def exp_bertopic_full_fix(corpus, emb, seed):
    names = ["bertopic_full_centroid_recomputed", "bertopic_full_reduce_embeddings", "bertopic_full_reduce_ctfidf"]
    if all(_done(n, seed) for n in names):
        log.info("bertopic_full_fix s%d exists — skip", seed); return
    from bertopic import BERTopic

    texts = corpus.texts
    emb64 = np.asarray(emb, dtype=np.float64)

    def fit_basic():
        tm = BERTopic(language="multilingual", embedding_model=None, umap_model=_umap(seed, len(corpus)),
                      hdbscan_model=_hdbscan(len(corpus)), vectorizer_model=_vectorizer(corpus), nr_topics=K, verbose=False)
        tp, _ = tm.fit_transform(texts, embeddings=emb64)
        return tm, np.array(tp, dtype=int)

    if not _done(names[0], seed):
        tm, base = fit_basic()
        n_out = int(np.sum(base == -1))
        log.info("basic BERTopic s%d: outliers %d (%.1f%%), topics %d", seed, n_out, n_out / len(base) * 100, len(set(base)) - 1)
        a = base.copy()
        tids = sorted(t for t in set(a) if t >= 0)
        cent = _normalize(np.stack([emb[a == t].mean(axis=0) for t in tids]))
        oi = np.where(a == -1)[0]
        if len(oi):
            a[oi] = np.array(tids)[np.argmax(_normalize(emb[oi]) @ cent.T, axis=1)]
        tm.update_topics(texts, topics=a.tolist(), vectorizer_model=_vectorizer(corpus))
        kws = _keywords_from(tm, a)
        _record(names[0], seed, corpus, emb, a, kws, {t: ", ".join(k[:4]) for t, k in kws.items()}, {"n_outliers_before": n_out})
    for name, strategy in ((names[1], "embeddings"), (names[2], "c-tf-idf")):
        if _done(name, seed):
            continue
        tm, base = fit_basic()
        kw = {"embeddings": emb64} if strategy == "embeddings" else {}
        new = tm.reduce_outliers(texts, base.tolist(), strategy=strategy, threshold=0.0, **kw)
        a2 = np.array(new, dtype=int)
        tm.update_topics(texts, topics=a2.tolist(), vectorizer_model=_vectorizer(corpus))
        kws2 = _keywords_from(tm, a2)
        _record(name, seed, corpus, emb, a2, kws2, {t: ", ".join(k[:4]) for t, k in kws2.items()},
                {"strategy": strategy, "n_outliers_before": int(np.sum(base == -1)), "n_unassigned_after": int(np.sum(a2 == -1))})


# ====================================================================== (M7) stability_decomp
def exp_stability_decomp(corpus, emb, seeds):
    path = OUT / "stability_decomp.json"
    if path.exists():
        log.info("stability_decomp exists — skip"); return
    from bertopic import BERTopic

    emb = np.asarray(emb, dtype=np.float32); emb_norm = _normalize(emb); emb64 = emb.astype(np.float64)
    base_seed = seeds[0]
    res = {"seeds": seeds, "katr_core": {}, "bertopic": {}}

    # KATR-core: (a) UMAP 고정, K-means 시드 변화  (b) K-means 고정, UMAP 시드 변화  (c) 둘 다 변화(논문 조건)
    def katr_assign(us, ks):
        init = _katr_parts(corpus, emb, seed=ks, umap_seed=us, kmeans_seed=ks)
        return _centroid_refine(emb_norm, init)[0]
    conds = {"umap_fixed_kmeans_varies": [(base_seed, s) for s in seeds],
             "kmeans_fixed_umap_varies": [(s, base_seed) for s in seeds],
             "both_vary": [(s, s) for s in seeds]}
    for cname, pairs in conds.items():
        assigns = [katr_assign(us, ks) for us, ks in pairs]
        vals = [_ari(x, y) for x, y in itertools.combinations(assigns, 2)]
        res["katr_core"][cname] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "pairs": [round(v, 4) for v in vals]}
        log.info("stability_decomp KATR-core %s: %.3f (SD %.3f)", cname, np.mean(vals), np.std(vals, ddof=1))

    # BERTopic (HDBSCAN은 비확률적): UMAP 시드 변화만 의미 있음; 고정 시 동일 결과여야 함(확인)
    def bt_assign(us):
        tm = BERTopic(language="multilingual", embedding_model=None, umap_model=_umap(us, len(corpus)),
                      hdbscan_model=_hdbscan(len(corpus)), vectorizer_model=_vectorizer(corpus), nr_topics=K, verbose=False)
        tp, _ = tm.fit_transform(corpus.texts, embeddings=emb64)
        return np.array(tp, dtype=int)
    varies = [bt_assign(s) for s in seeds]
    vals = [_ari(x, y) for x, y in itertools.combinations(varies, 2)]
    res["bertopic"]["umap_varies"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "pairs": [round(v, 4) for v in vals]}
    rep = [bt_assign(base_seed) for _ in range(2)]
    res["bertopic"]["umap_fixed_repeat_ari"] = _ari(rep[0], rep[1])
    log.info("stability_decomp BERTopic umap_varies: %.3f (SD %.3f); same-seed repeat ARI=%.3f",
             np.mean(vals), np.std(vals, ddof=1), res["bertopic"]["umap_fixed_repeat_ari"])
    path.write_text(json.dumps(res, indent=1))


# ====================================================================== run_experiment 기반
def _grid(corpus, emb, configs, seeds, experiment_id):
    from core.experiments.runner import run_experiment
    for rec in run_experiment(corpus, emb, configs, seeds, experiment_id, resume=True):
        m = rec.metrics or {}
        log.info("[%s] %-40s s%d %s coh=%.3f npmi=%.3f nmi=%.3f ari=%.3f pur=%.3f cov=%.3f", experiment_id,
                 rec.config.get("display_name", rec.model_name), rec.seed, rec.status, m.get("coherence_emb", 0),
                 m.get("npmi", 0), m.get("nmi", 0), m.get("ari", 0), m.get("purity", 0), m.get("coverage", 0))


def _paper_configs(k=K, mcs=150, llm_docs=1000, subset=None):
    from core.models.configs import PRESETS, apply_common_conditions
    keys = subset or ["lda", "nmf", "bertopic", "bertopic_full", "qualit_paper", "qualit_joint",
                      "katr_alpha03", "katr", "katr_noanchor", "katr_core"]
    return apply_common_conditions([PRESETS[k_] for k_ in keys], n_topics=k, bertopic_min_cluster_size=mcs, qualit_max_llm_docs=llm_docs)


def exp_k_sensitivity(corpus, emb, seeds, k_values):
    n = len(corpus)
    for k in k_values:
        mcs = max(10, int(n / (k * 20)))
        _grid(corpus, emb, _paper_configs(k=k, mcs=mcs, subset=["bertopic", "bertopic_full", "qualit_paper", "katr_core"]),
              seeds, f"rev_k{k}")


def exp_extra_seeds(corpus, emb, extra_seeds):
    _grid(corpus, emb, _paper_configs(), extra_seeds, "rev_extra_seeds")


def exp_qualit_budget(corpus, emb, seeds, budgets, include_all):
    from core.models.configs import PRESETS
    cfgs = []
    for b in budgets:
        cfgs.append(dataclasses.replace(PRESETS["qualit_paper"], n_topics=K, max_topics=K, max_llm_docs=b,
                                        display_name=f"QualIT (K=20, llm≤{b})"))
    if include_all:
        cfgs.append(dataclasses.replace(PRESETS["qualit_paper"], n_topics=K, max_topics=K, max_llm_docs=0,
                                        display_name="QualIT (K=20, all documents)"))
    _grid(corpus, emb, cfgs, seeds, "rev_qualit_budget")


# ====================================================================== summary
def summarize(corpus_hash):
    import pandas as pd
    from core.experiments.store import load_experiment_runs

    lines = ["# Review experiments — summary", ""]
    # direct experiments
    recs = []
    for f in sorted(OUT.glob("*_s*.json")):
        d = json.loads(f.read_text())
        if "metrics" in d:
            m = d["metrics"]; e = d.get("extra", {})
            recs.append({"name": d["name"], "seed": d["seed"], **{k: m.get(k) for k in
                         ["coherence_emb", "npmi", "diversity", "silhouette", "separation", "nmi", "ari", "purity", "coverage", "n_topics_found", "topic_size_max"]},
                         **{f"x_{k}": v for k, v in e.items() if not isinstance(v, (list, dict))}})
    if recs:
        df = pd.DataFrame(recs)
        cols = ["coherence_emb", "npmi", "diversity", "nmi", "ari", "purity", "coverage", "n_topics_found", "topic_size_max"]
        rows = []
        for name, g in df.groupby("name"):
            row = {"name": name, "n": len(g)}
            for c in cols:
                row[c] = f"{g[c].mean():.3f} ({g[c].std():.3f})" if len(g) > 1 else f"{g[c].mean():.3f}"
            for c in [x for x in g.columns if x.startswith("x_") and pd.api.types.is_numeric_dtype(g[x])]:
                row[c[2:]] = f"{g[c].mean():.3f}"
            rows.append(row)
        lines += ["## Direct experiments (mean (SD) over seeds; topic_size_max in documents)", "", pd.DataFrame(rows).to_markdown(index=False), ""]
        # stability among seeds per name
        for name, g in df.groupby("name"):
            assigns = []
            for s in sorted(g.seed):
                assigns.append(np.array(json.loads((OUT / f"{name}_s{s}.json").read_text())["assignments"]))
            if len(assigns) > 1:
                vals = [_ari(x, y) for x, y in itertools.combinations(assigns, 2)]
                lines.append(f"- stability ARI {name}: {np.mean(vals):.3f} (SD {np.std(vals, ddof=1):.3f}, {len(vals)} pairs)")
        lines.append("")
    for f in ("stability_decomp.json",):
        if (OUT / f).exists():
            lines += [f"## {f}", "", "```", (OUT / f).read_text(), "```", ""]
    diag = sorted(OUT.glob("anchor_diag_s*.json"))
    if diag:
        lines += ["## anchor_diag", ""]
        for f in diag:
            d = json.loads(f.read_text())
            lines.append(f"- seed {d['seed']}: cos(anchor,centroid) mean {d['cos_summary']['mean']:.3f} "
                         f"[{d['cos_summary']['min']:.3f}, {d['cos_summary']['max']:.3f}]; anchor-anchor {d['mean_offdiag_cos_anchor_anchor']:.3f}, "
                         f"centroid-centroid {d['mean_offdiag_cos_centroid_centroid']:.3f}; filter {d['keyphrase_filter_stats']}; "
                         + "; ".join(f"α={k}: iters {v['reassigned_per_iter']} changed {v['changed_vs_initial_pct']:.2f}%" for k, v in d["per_alpha"].items())
                         + f"; α0.6 vs 1 differ {d['docs_differing_alpha06_vs_alpha1_pct']:.2f}%, α0.3 vs 1 {d['docs_differing_alpha03_vs_alpha1_pct']:.2f}%")
        lines.append("")
    for exp_id in sorted(p.name for p in RUNS_DIR.glob("rev_*") if p.is_dir()):
        runs = [r for r in load_experiment_runs(exp_id) if r.status == "done" and r.corpus_hash == corpus_hash]
        if not runs:
            continue
        df = pd.DataFrame([{"model": r.config.get("display_name", r.model_name), "seed": r.seed,
                            **{k: r.metrics.get(k) for k in ["coherence_emb", "npmi", "diversity", "nmi", "ari", "purity", "coverage", "n_topics_found"]}} for r in runs])
        lines += [f"## {exp_id} (n runs = {len(runs)})", "", df.groupby("model").agg(["mean", "std", "count"]).round(3).to_markdown(), ""]
        by_model: Dict[str, List[np.ndarray]] = {}
        for r in runs:
            if r.assignments:
                by_model.setdefault(r.config.get("display_name", r.model_name), []).append(np.array(r.assignments))
        for mname, assigns in by_model.items():
            if len(assigns) > 1:
                vals = [_ari(x, y) for x, y in itertools.combinations(assigns, 2)]
                lines.append(f"- stability ARI {mname}: {np.mean(vals):.3f} (SD {np.std(vals, ddof=1):.3f}, {len(vals)} pairs)")
        lines.append("")
    out = ROOT / "results" / "review_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)); print(f"\nwritten → {out}")


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-hash", required=True)
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--exp", default="all", help="all 또는 쉼표 목록: " + ",".join(ALL_EXPS))
    ap.add_argument("--extra-seeds", default="47-61")
    ap.add_argument("--k-values", default="10,40")
    ap.add_argument("--qualit-budgets", default="5000,20000")
    ap.add_argument("--qualit-all", action="store_true", help="QualIT 전 문서 LLM 적용까지 실행 (수 시간~)")
    ap.add_argument("--no-llm-labels", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    if args.summarize:
        summarize(args.corpus_hash); return

    corpus = load_corpus(args.corpus_hash)
    emb = get_corpus_embeddings(corpus)
    seeds = [int(s) for s in args.seeds.split(",")]
    exps = ALL_EXPS if args.exp == "all" else args.exp.split(",")
    lo, hi = args.extra_seeds.split("-"); extra = list(range(int(lo), int(hi) + 1))
    log.info("corpus %s: %d docs, emb %s; experiments: %s", corpus.name, len(corpus), emb.shape, exps)
    t_all = time.perf_counter()
    for exp in exps:
        t0 = time.perf_counter(); log.info("===== %s =====", exp)
        try:
            if exp == "anchor_diag":
                for s in seeds: exp_anchor_diag(corpus, emb, s)
            elif exp == "anchor_alt":
                for s in seeds: exp_anchor_alt(corpus, emb, s)
            elif exp == "bertopic_kmeans":
                for s in seeds: exp_bertopic_kmeans(corpus, emb, s, use_llm=not args.no_llm_labels)
            elif exp == "bertopic_full_fix":
                for s in seeds: exp_bertopic_full_fix(corpus, emb, s)
            elif exp == "stability_decomp":
                exp_stability_decomp(corpus, emb, seeds)
            elif exp == "k_sensitivity":
                exp_k_sensitivity(corpus, emb, seeds, [int(k) for k in args.k_values.split(",")])
            elif exp == "extra_seeds":
                exp_extra_seeds(corpus, emb, extra)
            elif exp == "qualit_budget":
                exp_qualit_budget(corpus, emb, seeds, [int(b) for b in args.qualit_budgets.split(",")], args.qualit_all)
            else:
                log.warning("unknown experiment %s", exp)
        except Exception:
            log.exception("experiment %s failed — continuing with the next one", exp)
        log.info("===== %s done in %.1f min =====", exp, (time.perf_counter() - t0) / 60)
    log.info("all done in %.1f h", (time.perf_counter() - t_all) / 3600)
    summarize(args.corpus_hash)


if __name__ == "__main__":
    main()
