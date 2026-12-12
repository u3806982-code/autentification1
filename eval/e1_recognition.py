"""E1. Точность распознавания и выбор базового порога tau0.

Протокол:
  1. Личности LFW случайно (seed) делятся на две непересекающиеся половины:
     "подбор" (calib) — только для выбора tau0; "проверка" (test) — для
     итоговых FAR/FRR. Так порог не подбирается на тех же данных, на которых
     измеряется точность.
  2. Пары "свой": все пары изображений одного человека. Пары "чужой": все
     пары изображений разных людей внутри половины (~10^7 пар).
  3. tau0 = min{tau : FAR_calib(tau) <= FAR_target}.
  4. На test: FAR(tau0), FRR(tau0), EER, ROC и DET. Разброс оценок —
     повторными подвыборками 50% личностей (пары внутри выборки зависимы,
     поэтому выборка ведётся по людям, а не по парам).
  5. Протокол с шаблоном: для людей с >= K+1 изображениями эталон строится
     усреднением K эмбеддингов (как в сервисе), остальные — попытки входа.

Результат: eval/results/e1_*.json, e1_roc.png, e1_det.png, e1_hist.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.decision.similarity import build_template
from eval.metrics import eer, far_at, frr_at, min_pairs_for_far, roc, tau_for_far


def split_ids(names: np.ndarray, seed: int) -> tuple[set[str], set[str]]:
    ids = np.unique(names)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    half = len(ids) // 2
    return set(ids[:half]), set(ids[half:])


def pair_scores(emb: np.ndarray, labels: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Все пары i<j: возвращает (genuine, impostor) косинусные сходства."""
    n = len(emb)
    gen, imp = [], []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sims = emb[s:e] @ emb.T
        li = labels[s:e][:, None]
        same = li == labels[None, :]
        rows = np.arange(s, e)[:, None]
        upper = np.arange(n)[None, :] > rows
        gen.append(sims[same & upper])
        imp.append(sims[~same & upper].astype(np.float32))
    return np.concatenate(gen), np.concatenate(imp)


def template_protocol(emb, labels, k: int, seed: int):
    rng = np.random.default_rng(seed)
    templates, t_ids, probes, p_ids = [], [], [], []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        if len(idx) < k + 1:
            continue
        rng.shuffle(idx)
        e_ref, _, _ = build_template(list(emb[idx[:k]]))
        templates.append(e_ref); t_ids.append(lab)
        for j in idx[k:]:
            probes.append(emb[j]); p_ids.append(lab)
    if not templates:
        return None
    T, P = np.stack(templates), np.stack(probes)
    S = P @ T.T
    same = np.array(p_ids)[:, None] == np.array(t_ids)[None, :]
    return S[same], S[~same], len(templates), len(probes)


def subsample_by_identity(emb, labels, tau, n_rep, seed):
    rng = np.random.default_rng(seed)
    ids = np.unique(labels)
    fars, frrs = [], []
    for _ in range(n_rep):
        pick = rng.choice(ids, size=len(ids) // 2, replace=False)
        sel = np.isin(labels, pick)
        g, i = pair_scores(emb[sel], labels[sel])
        fars.append(far_at(i, tau)); frrs.append(frr_at(g, tau))
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    return q(fars), q(frrs)


def plots(gen, imp, tau0, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    taus, far, frr = roc(gen, imp)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(imp, bins=200, density=True, alpha=.6, label="чужие")
    ax.hist(gen, bins=200, density=True, alpha=.6, label="свои")
    ax.axvline(tau0, color="k", ls="--", label=f"τ0 = {tau0:.3f}")
    ax.set_xlabel("косинусное сходство s"); ax.set_ylabel("плотность"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "e1_hist.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    m = far > 0
    ax.loglog(far[m], frr[m] + 1e-6)
    ax.set_xlabel("FAR"); ax.set_ylabel("FRR"); ax.set_title("DET (тестовая половина)")
    ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "e1_det.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.semilogx(far[m], 1 - frr[m])
    ax.set_xlabel("FAR"); ax.set_ylabel("TAR = 1 − FRR"); ax.set_title("ROC (тестовая половина)")
    ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "e1_roc.png", dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=Path, default=Path("eval/results/lfw_embeddings.npz"))
    ap.add_argument("--far-target", type=float, default=1e-5)
    ap.add_argument("--k", type=int, default=5, help="кадров в шаблоне (протокол 5)")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--subsamples", type=int, default=0, help="число подвыборок 50%% личностей для разброса")
    ap.add_argument("--out", type=Path, default=Path("eval/results"))
    a = ap.parse_args()
    d = np.load(a.emb)
    names, emb = d["names"], d["emb"]
    calib_ids, test_ids = split_ids(names, a.seed)
    mc, mt = np.isin(names, list(calib_ids)), np.isin(names, list(test_ids))

    g_c, i_c = pair_scores(emb[mc], names[mc])
    need = min_pairs_for_far(a.far_target)
    tau0 = tau_for_far(i_c, a.far_target)
    g_t, i_t = pair_scores(emb[mt], names[mt])
    e, tau_eer = eer(g_t, i_t)
    res = {
        "model_version": str(d["model_version"]),
        "images": int(len(names)), "identities": int(len(np.unique(names))), "fta_images": int(len(d["fta"])),
        "seed": a.seed, "far_target": a.far_target,
        "calib": {"identities": len(calib_ids), "genuine_pairs": int(g_c.size), "impostor_pairs": int(i_c.size)},
        "test": {"identities": len(test_ids), "genuine_pairs": int(g_t.size), "impostor_pairs": int(i_t.size)},
        "min_impostor_pairs_rule_of_three": need,
        "enough_pairs": bool(i_c.size >= need and i_t.size >= need),
        "tau0": round(tau0, 4),
        "test_at_tau0": {"FAR": far_at(i_t, tau0), "FRR": frr_at(g_t, tau0)},
        "test_EER": {"EER": e, "tau": round(tau_eer, 4)},
        "test_genuine_quantiles": {q: float(np.quantile(g_t, q)) for q in (0.01, 0.05, 0.5)},
        "test_impostor_max": float(i_t.max()),
    }
    tp = template_protocol(emb[mt], names[mt], a.k, a.seed)
    if tp:
        g, i, nt, npb = tp
        res["template_protocol"] = {"k": a.k, "templates": nt, "probes": npb,
                                    "FRR_at_tau0": frr_at(g, tau0), "FAR_at_tau0": far_at(i, tau0),
                                    "impostor_comparisons": int(i.size)}
    if a.subsamples:
        r_far, r_frr = subsample_by_identity(emb[mt], names[mt], tau0, a.subsamples, a.seed)
        res["test_at_tau0"]["FAR_range_2.5_97.5"] = r_far
        res["test_at_tau0"]["FRR_range_2.5_97.5"] = r_frr
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e1_recognition.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    # распределения для E3
    np.savez_compressed(a.out / "e1_scores_test.npz", genuine=g_t.astype(np.float32),
                        impostor=np.random.default_rng(a.seed).choice(i_t, size=min(i_t.size, 2_000_000), replace=False))
    plots(g_t, i_t, tau0, a.out)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nВпишите tau0 = {tau0:.4f} в config/params.yaml (decision.tau0).")


if __name__ == "__main__":
    main()
