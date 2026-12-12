"""E4. Задержка этапов конвейера и нагрузка на работающий сервис.

1. Этапы: детекция, качество, живость, эмбеддинг — по 50 прогонов на
   изображении из пакета insightface (медиана и p95, мс).
2. Нагрузка: N одновременных запросов /login (N = 1, 10, 50, 200) к сервису
   по --url. Каждый запрос — 4 кадра, как в интерфейсе. Пользователь
   регистрируется скриптом. Фиксируются p50/p95/max и доля ошибок.

Обязательно укажите в тексте характеристики машины (CPU, ядра, ОЗУ).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def stage_timings(runs: int) -> dict:
    from app.config import load_params
    from app.face.engine import InsightFaceEngine
    from app.face.quality import assess
    import smoke_real

    p = load_params()
    eng = InsightFaceEngine(p.model.name, p.model.version, "~/.insightface", p.model.det_size)
    img = smoke_real.crops(cv2.imread(smoke_real.IMG))[2]
    t = {"detect": [], "quality": [], "liveness": [], "embed": []}
    for _ in range(runs):
        s = time.perf_counter(); faces = eng.detect(img); t["detect"].append(time.perf_counter() - s)
        f = faces[0]
        s = time.perf_counter(); assess(img, f, p.quality); t["quality"].append(time.perf_counter() - s)
        s = time.perf_counter(); eng.live_score(img, f); t["liveness"].append(time.perf_counter() - s)
        s = time.perf_counter(); eng.embed(img, f); t["embed"].append(time.perf_counter() - s)
    return {k: {"median_ms": round(1000 * statistics.median(v), 1),
                "p95_ms": round(1000 * float(np.quantile(v, 0.95)), 1)} for k, v in t.items()}


def load(url: str, levels: list[int]) -> list[dict]:
    import smoke_real

    faces = smoke_real.crops(cv2.imread(smoke_real.IMG))
    c = httpx.Client(base_url=url, timeout=600)
    login, pwd = "load_" + secrets.token_hex(3), "Load-pass-123"
    r = c.post("/enroll", json={"login": login, "password": pwd, "frames": smoke_real.jitter(faces[2], 8),
                                "nonce": c.get("/nonce").json()["nonce"], "station": "ws-load", "scenario": "office_day"})
    r.raise_for_status()
    frames = smoke_real.jitter(faces[2], 4)

    def one(_):
        with httpx.Client(base_url=url, timeout=600) as cc:
            body = {"login": login, "password": pwd, "frames": frames, "nonce": cc.get("/nonce").json()["nonce"],
                    "station": "ws-load", "scenario": "office_day"}
            s = time.perf_counter()
            rr = cc.post("/login", json=body)
            return time.perf_counter() - s, rr.status_code

    out = []
    for n in levels:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            res = list(ex.map(one, range(n)))
        wall = time.perf_counter() - t0
        lat = [x[0] for x in res]
        ok = sum(1 for x in res if x[1] == 200)
        out.append({"concurrency": n, "ok": ok, "errors": n - ok,
                    "p50_s": round(statistics.median(lat), 2), "p95_s": round(float(np.quantile(lat, 0.95)), 2),
                    "max_s": round(max(lat), 2), "wall_s": round(wall, 2), "throughput_rps": round(n / wall, 2)})
        print(out[-1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--levels", default="1,10,50,200")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--skip-load", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("eval/results"))
    a = ap.parse_args()
    res = {"machine": {"platform": platform.platform(), "processor": platform.processor(),
                       "cpu_count": os.cpu_count()},
           "stages": stage_timings(a.runs)}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not a.skip_load:
        res["load"] = load(a.url, [int(x) for x in a.levels.split(",")])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e4_latency.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
