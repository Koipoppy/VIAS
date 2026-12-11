# -*- coding: utf-8 -*-
"""Hierarchical Bayesian posterior analysis on the audio multimodal set.

Model
-----
evidence layer   : text / face / audio probability vectors
attribute layer  : joint (gender, age_bucket) state, 8 combinations
target layer     : candidate identities scored by attribute compatibility

Likelihoods are estimated from calib confusion matrices (with Laplace
smoothing), not from hand-set credibility weights. The prior is the empirical
fit-set joint distribution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "audio"
GENDERS = ["male", "female"]
BUCKETS = ["18-24", "25-29", "30-34", "35-40"]
CENTERS = np.array([21.0, 27.0, 32.0, 37.5])
MODS = ["text", "face", "audio"]
ALPHA = 1.0


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(y, p, bins=10):
    conf = np.maximum(p, 1 - p); pred = (p >= .5).astype(int); acc = (pred == y).astype(float)
    total = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(total)


def load_cases() -> pd.DataFrame:
    d = pd.read_csv(OUT / "audio_multimodal_cases.csv")
    h = pd.read_csv(OUT / "audio_age_head_predictions.csv", encoding="utf-8-sig")
    cols = ["case_id", "audio_head_age", "face_head_age"]
    cols += [f"audio_head_p_{b}" for b in BUCKETS] + [f"face_head_p_{b}" for b in BUCKETS]
    d = d.merge(h[cols], on="case_id", how="left")
    return d


def vectors(d: pd.DataFrame):
    out = {}
    for m in MODS:
        if m == "text":
            pg = np.column_stack([1 - d.text_p_female, d.text_p_female])
            pa = d[[f"text_age_{b}" for b in BUCKETS]].to_numpy(float)
        elif m == "face":
            pg = np.column_stack([1 - d.face_p_female, d.face_p_female])
            pa = d[[f"face_head_p_{b}" for b in BUCKETS]].to_numpy(float)
        else:
            pg = np.column_stack([1 - d.audio_p_female, d.audio_p_female])
            pa = d[[f"audio_head_p_{b}" for b in BUCKETS]].to_numpy(float)
        out[m] = (pg.astype(float), pa.astype(float))
    return out


def confusion(y_true, y_pred, k):
    c = np.zeros((k, k), dtype=float)
    for t, p in zip(y_true, y_pred):
        c[int(t), int(p)] += 1
    return (c + ALPHA) / (c.sum(1, keepdims=True) + ALPHA * k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    d = load_cases()
    split = d.split.to_numpy(); fit = split == "fit"; cal = split == "calib"; test = split == "test"
    yg = (d.gender == "female").astype(int).to_numpy()
    ya = np.array([BUCKETS.index(b) for b in d.age_bucket])
    age = d.age.to_numpy(float)
    vec = vectors(d)
    soft = {}
    # Confusion matrices on calib (hard predictions from probability vectors).
    for m in MODS:
        pg, pa = vec[m]
        cg = confusion(yg[cal], pg[cal].argmax(1), 2)
        ca = confusion(ya[cal], pa[cal].argmax(1), 4)
        soft[m] = {"cg": cg, "ca": ca}
    # Joint prior from fit.
    prior_counts = np.zeros((2, 4), dtype=float)
    for g, a in zip(yg[fit], ya[fit]):
        prior_counts[g, a] += 1
    prior = (prior_counts + ALPHA) / (prior_counts.sum() + ALPHA * 8)

    def posterior(idx=None, mods=MODS):
        idx = np.arange(len(d)) if idx is None else idx
        lp = np.log(prior)[None, :, :].repeat(len(idx), axis=0)
        for m in mods:
            pg, pa = vec[m]
            Lg = pg[idx] @ soft[m]["cg"].T  # [n, true_gender]
            La = pa[idx] @ soft[m]["ca"].T  # [n, true_age]
            lp += np.log(np.clip(Lg, 1e-9, 1))[:, :, None]
            lp += np.log(np.clip(La, 1e-9, 1))[:, None, :]
        lp -= lp.max(axis=(1, 2), keepdims=True)
        p = np.exp(lp)
        p /= p.sum(axis=(1, 2), keepdims=True)
        return p

    P = posterior()
    pg_post = P.sum(axis=2)       # [n,2]
    pa_post = P.sum(axis=1)       # [n,4]
    g_pred = pg_post.argmax(1)
    a_pred = pa_post.argmax(1)
    age_mean = pa_post @ CENTERS
    entropy = -(P * np.log(np.clip(P, 1e-12, 1))).sum(axis=(1, 2)) / np.log(8)

    def gender_metrics(mask, p):
        y, q = yg[mask], p[mask]
        return {"n": int(mask.sum()), "accuracy": float(accuracy_score(y, q >= .5)),
                "auc": float(roc_auc_score(y, q)),
                "log_loss": float(log_loss(y, np.clip(q, 1e-9, 1 - 1e-9), labels=[0, 1])),
                "brier": float(np.mean((q - y) ** 2)), "ece": ece(y, q)}

    def age_metrics(mask, pred_b, pred_age):
        yb, yy = ya[mask], age[mask]
        return {"n": int(mask.sum()), "mae": float(np.mean(np.abs(pred_age[mask] - yy))),
                "bias": float(np.mean(pred_age[mask] - yy)),
                "bucket_accuracy": float(accuracy_score(yb, pred_b[mask])),
                "pm1": float(np.mean([abs(int(a) - int(b)) <= 1 for a, b in zip(yb, pred_b[mask])]))}

    # Current one-layer weighted log-opinion pool (no learned confusion).
    lp = np.log(np.full((len(d), 2), 0.5))
    lpa = np.log(np.full((len(d), 4), 0.25))
    for m in MODS:
        pg, pa = vec[m]
        lp += np.log(np.clip(pg, 1e-9, 1))
        lpa += np.log(np.clip(pa, 1e-9, 1))
    pg_pool = np.exp(lp - lp.max(1, keepdims=True)); pg_pool /= pg_pool.sum(1, keepdims=True)
    pa_pool = np.exp(lpa - lpa.max(1, keepdims=True)); pa_pool /= pa_pool.sum(1, keepdims=True)

    def age_prob_metrics(mask, p):
        y = np.zeros((int(mask.sum()), 4)); y[np.arange(int(mask.sum())), ya[mask]] = 1
        q = np.clip(p[mask], 1e-9, 1)
        return {"brier": float(np.mean(np.sum((q - y) ** 2, axis=1))),
                "log_loss": float(-np.mean(np.log(q[np.arange(len(y)), ya[mask]])))}

    results = {
        "hierarchical": {"gender": gender_metrics(test, pg_post[:, 1]),
                         "age": age_metrics(test, a_pred, age_mean),
                         "age_probs": age_prob_metrics(test, pa_post),
                         "entropy_mean": float(entropy[test].mean())},
        "one_layer_pool": {"gender": gender_metrics(test, pg_pool[:, 1]),
                           "age": age_metrics(test, pa_pool.argmax(1), pa_pool @ CENTERS),
                           "age_probs": age_prob_metrics(test, pa_pool)},
    }

    # LOO: KL(full || without modality), and change in true joint probability.
    loo = {}
    for m in MODS:
        Pm = posterior(mods=[x for x in MODS if x != m])
        kl = np.sum(P * np.log(np.clip(P, 1e-12, 1) / np.clip(Pm, 1e-12, 1)), axis=(1, 2))
        true_joint = P[np.arange(len(d)), yg, ya]
        loo[m] = {
            "mean_kl": float(kl[test].mean()),
            "mean_delta_true_joint": float((Pm[np.arange(len(d)), yg, ya] - true_joint)[test].mean()),
        }

    # Conflict: max pairwise TV between modality age marginals.
    tv = np.zeros(len(d))
    for i in range(3):
        for j in range(i + 1, 3):
            pa = vec[MODS[i]][1]; pb = vec[MODS[j]][1]
            tv = np.maximum(tv, 0.5 * np.abs(pa - pb).sum(1))
    err = (a_pred != ya).astype(int)
    conflict_hi = tv >= np.median(tv[test])
    conflict_stats = {
        "median_tv": float(np.median(tv[test])),
        "age_error_low_conflict": float(err[test & ~conflict_hi].mean()),
        "age_error_high_conflict": float(err[test & conflict_hi].mean()),
        "entropy_error_corr": float(np.corrcoef(entropy[test], err[test])[0, 1]),
    }

    # Per-case posterior table: choose informative examples.
    base = d[["case_id", "split", "gender", "age", "age_bucket"]].copy()
    for i, g in enumerate(GENDERS):
        base[f"p_{g}"] = P[:, i, :].sum(1)
    for i, b in enumerate(BUCKETS):
        base[f"p_age_{b}"] = P[:, :, i].sum(1)
    base["p_female"] = pg_post[:, 1]
    base["age_mean"] = age_mean
    base["age_pred_bucket"] = [BUCKETS[i] for i in a_pred]
    base["entropy"] = entropy
    base["conflict_tv"] = tv
    for m in MODS:
        base[f"loo_kl_{m}"] = np.nan
    for m in MODS:
        Pm = posterior(mods=[x for x in MODS if x != m])
        base[f"loo_kl_{m}"] = np.sum(P * np.log(np.clip(P, 1e-12, 1) / np.clip(Pm, 1e-12, 1)),
                                     axis=(1, 2))
    base.to_csv(Path(args.out) / "audio_hierarchical_cases.csv", index=False, encoding="utf-8-sig")

    t = base[base.split == "test"].copy()
    examples = []
    picks = []
    correct = (t.age_pred_bucket == t.age_bucket)
    picks.append(t[correct & (t.entropy < t.entropy.quantile(.25))].head(1))
    picks.append(t[~correct & (t.entropy > t.entropy.quantile(.75))].head(1))
    picks.append(t[t.conflict_tv > t.conflict_tv.quantile(.8)].head(1))
    picks.append(t[(t.gender == "female")].head(1))
    picks.append(t[(t.gender == "male")].head(1))
    seen = set()
    for frame in picks:
        for _, row in frame.iterrows():
            if row.case_id in seen:
                continue
            seen.add(row.case_id)
            examples.append({
                "case_id": row.case_id, "true_gender": row.gender,
                "true_age": int(row.age), "true_bucket": row.age_bucket,
                "p_female": round(float(row.p_female), 4),
                **{f"p_age_{b}": round(float(row[f"p_age_{b}"]), 4) for b in BUCKETS},
                "age_mean": round(float(row.age_mean), 2),
                "age_pred": row.age_pred_bucket,
                "entropy": round(float(row.entropy), 4),
                "conflict_tv": round(float(row.conflict_tv), 4),
                "loo_kl": {m: round(float(row[f"loo_kl_{m}"]), 4) for m in MODS},
            })
    results["examples"] = examples
    results["loo"] = loo
    results["conflict"] = conflict_stats
    results["prior_joint"] = prior.tolist()
    results["confusion"] = {m: {"gender": soft[m]["cg"].tolist(), "age": soft[m]["ca"].tolist()}
                            for m in MODS}

    # Synthetic candidate layer: eight attribute profiles, equal prior.
    cands = [(f"c_{g}_{b}", g, b) for g in GENDERS for b in BUCKETS]
    cand_rows = []
    top1 = top3 = 0
    true_ranks = []
    for i, row in d[d.split == "test"].iterrows():
        scores = []
        for cid, g, b in cands:
            scores.append((cid, float(P[i, GENDERS.index(g), BUCKETS.index(b)])))
        ssum = sum(v for _, v in scores)
        ranked = sorted(((cid, v / ssum) for cid, v in scores), key=lambda x: -x[1])
        true_cid = f"c_{row.gender}_{row.age_bucket}"
        rank = [cid for cid, _ in ranked].index(true_cid) + 1
        true_ranks.append(rank)
        top1 += int(rank == 1); top3 += int(rank <= 3)
        if len(cand_rows) < 5:
            cand_rows.append({"case_id": row.case_id,
                              "true_profile": f"{row.gender}/{row.age_bucket}",
                              "ranking": [{"candidate_id": cid, "probability": round(v, 4)} for cid, v in ranked[:4]]})
    results["candidate_demo"] = cand_rows
    results["candidate_layer"] = {
        "n": int((d.split == "test").sum()), "n_candidates": len(cands),
        "top1": float(top1 / max(1, len(true_ranks))),
        "top3": float(top3 / max(1, len(true_ranks))),
        "mean_true_rank": float(np.mean(true_ranks)),
    }

    (Path(args.out) / "audio_hierarchical_bayes.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: results[k] for k in ["hierarchical", "one_layer_pool", "loo", "conflict"]},
                     ensure_ascii=False, indent=2))
    print("examples", len(examples))


if __name__ == "__main__":
    main()
