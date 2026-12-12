"""E3 (главный). Адаптивный порог против фиксированных порогов.

Синтетический поток попыток входа. Сходство s берётся из распределений E1
(тестовая половина LFW): легитимный пользователь — из пар "свой", атакующий —
из пар "чужой". Отдельно моделируется "похожий" атакующий: верхний 1%
распределения "чужой" (двойник, удачная маска, мастер-лицо). Предполагается,
что атакующий знает пароль и проходит проверку живости (худший случай для
биометрии), т.е. исход определяется только сравнением s с порогом.

Контекст и риск считаются той же функцией login_risk, что и в сервисе, по
синтетической истории пользователя (30 успешных входов в рабочие часы с
известной станции).

Режимы: fixed_tau0 (tau = tau0), fixed_hard (tau = min(tau0 + k, tau_max),
т.е. порог при r = 1 всегда), adaptive (tau = min(tau0 + k*r, tau_max)).
Метрики: доля допусков по каждому сценарию. Цель: адаптивный режим снижает
приём атак в рискованном контексте, не повышая отказы в обычном.

Результат: eval/results/e3_adaptive.json, e3_adaptive.png.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import load_params
from app.decision.risk import ContextObservation, HistoryEntry, RiskWeightsT, login_risk
from app.decision.threshold import adaptive_threshold


@dataclass
class Scenario:
    key: str
    title: str
    legit: bool
    source: str          # genuine | impostor | lookalike
    ip: str
    station: str
    hour: int
    weekday: int
    failures: int = 0


SCENARIOS = [
    Scenario("normal_legit", "Свой, обычный контекст", True, "genuine", "10.1.1.20", "ws-01", 10, 2),
    Scenario("night_legit", "Свой, новая станция ночью", True, "genuine", "10.7.7.7", "ws-new", 2, 5),
    Scenario("after_fail_legit", "Свой после 3 неудач", True, "genuine", "10.1.1.20", "ws-01", 10, 2, 3),
    Scenario("insider_attack", "Атака: похожий, обычный контекст", False, "lookalike", "10.1.1.20", "ws-01", 10, 2),
    Scenario("risky_attack", "Атака: чужой, новая станция ночью", False, "impostor", "10.7.7.7", "ws-new", 2, 5),
    Scenario("risky_lookalike", "Атака: похожий, новая станция ночью", False, "lookalike", "10.7.7.7", "ws-new", 2, 5),
    Scenario("brute_lookalike", "Атака: похожий после 4 неудач, ночью", False, "lookalike", "10.7.7.7", "ws-new", 3, 6, 4),
]


def history(n: int = 30, seed: int = 0) -> list[HistoryEntry]:
    rng = np.random.default_rng(seed)
    return [HistoryEntry("10.1.1.0/24", "ws-01", int(rng.integers(8, 18)), int(rng.integers(0, 5)), True)
            for _ in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=Path("eval/results/e1_scores_test.npz"))
    ap.add_argument("--tau0", type=float, default=None,
                    help="по умолчанию из eval/results/e1_recognition.json, иначе из config/params.yaml")
    ap.add_argument("--n", type=int, default=200_000, help="попыток на сценарий")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out", type=Path, default=Path("eval/results"))
    a = ap.parse_args()
    p = load_params()
    e1 = a.scores.parent / "e1_recognition.json"
    if a.tau0 is not None:
        tau0 = a.tau0
    elif e1.exists():
        tau0 = json.loads(e1.read_text(encoding="utf-8"))["tau0"]
    else:
        tau0 = p.decision.tau0
    k, tau_max = p.decision.k, p.decision.tau_max
    d = np.load(a.scores)
    gen, imp = d["genuine"], d["impostor"]
    look = np.sort(imp)[-max(1, imp.size // 100):]
    rng = np.random.default_rng(a.seed)
    w = RiskWeightsT(**p.risk.weights.model_dump())
    hist = history(seed=a.seed)
    modes = {
        "fixed_tau0": lambda r: tau0,
        "fixed_hard": lambda r: min(tau0 + k, tau_max),
        "adaptive": lambda r: adaptive_threshold(tau0, r, k, tau_max),
    }
    rows = []
    for sc in SCENARIOS:
        obs = ContextObservation(sc.ip, sc.station, sc.hour, sc.weekday)
        rb = login_risk(obs, hist, sc.failures, weights=w, work_hours=tuple(p.risk.work_hours),
                        cold_start_n=p.risk.cold_start_n, lockout_threshold=p.security.lockout_threshold,
                        ip_prefix=p.risk.ip_segment_prefix)
        src = {"genuine": gen, "impostor": imp, "lookalike": look}[sc.source]
        s = rng.choice(src, size=a.n, replace=True)
        row = {"scenario": sc.key, "title": sc.title, "legit": sc.legit, "risk": round(rb.r, 4),
               "risk_parts": rb.as_dict()}
        for m, f in modes.items():
            tau = f(rb.r)
            row[m] = {"tau": round(tau, 4), "accept_rate": float(np.mean(s >= tau))}
        rows.append(row)

    summary = {
        "params": {"tau0": tau0, "k": k, "tau_max": tau_max, "n_per_scenario": a.n, "seed": a.seed},
        "assumptions": [
            "атакующий знает пароль и проходит проверку живости",
            "s легитимного пользователя ~ распределение 'свой' LFW (test)",
            "s похожего атакующего ~ верхний 1% распределения 'чужой'",
        ],
        "rows": rows,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e3_adaptive.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"tau0={tau0} k={k} tau_max={tau_max}")
    print(f"{'сценарий':44s} {'r':>5s} | {'fixed τ0':>9s} {'fixed hard':>11s} {'adaptive':>9s}   (доля допусков)")
    for r in rows:
        print(f"{r['title']:44s} {r['risk']:5.2f} | {r['fixed_tau0']['accept_rate']:9.4f} "
              f"{r['fixed_hard']['accept_rate']:11.4f} {r['adaptive']['accept_rate']:9.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, legit, title in ((axes[0], True, "Легитимные: доля допусков (выше — лучше)"),
                             (axes[1], False, "Атаки: доля допусков (ниже — лучше)")):
        sub = [r for r in rows if r["legit"] == legit]
        x = np.arange(len(sub))
        for i, m in enumerate(modes):
            ax.bar(x + (i - 1) * 0.27, [r[m]["accept_rate"] for r in sub], 0.27, label=m)
        ax.set_xticks(x, [f"{r['title']}\nr={r['risk']:.2f}" for r in sub], fontsize=8)
        ax.set_title(title, fontsize=10)
        if not legit:
            ax.set_yscale("symlog", linthresh=1e-3)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(a.out / "e3_adaptive.png", dpi=150)


if __name__ == "__main__":
    main()
