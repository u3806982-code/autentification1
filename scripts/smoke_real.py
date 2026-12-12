"""Сквозная проверка работающего сервиса на реальной модели.

Использует групповое фото из пакета insightface (t1.jpg, 6 человек): из него
вырезаются лица, серия кадров имитируется малыми сдвигами кадра. Проверяет:
регистрацию, вход владельца, отказ чужому лицу, отказ статичной серии,
отказ при повторе nonce, интроспекцию и отзыв.

Запуск: python scripts/smoke_real.py --url http://localhost:8000 --secret <CAD_CLIENT_SECRET>
"""

from __future__ import annotations

import argparse
import base64
import os
import secrets

import cv2
import httpx
import numpy as np

import insightface

IMG = os.path.join(os.path.dirname(insightface.__file__), "data", "images", "t1.jpg")


def crops(img: np.ndarray) -> list[np.ndarray]:
    from insightface.app import FaceAnalysis
    fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"])
    fa.prepare(ctx_id=-1, det_size=(640, 640))
    out = []
    for f in sorted(fa.get(img), key=lambda f: f.bbox[0]):
        x1, y1, x2, y2 = f.bbox.astype(int)
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        s = int(max(w, h) * 1.8)
        x0, y0 = max(0, cx - s // 2), max(0, cy - s // 2)
        c = img[y0:y0 + s, x0:x0 + s]
        out.append(cv2.resize(c, (320, 320), interpolation=cv2.INTER_CUBIC))
    return out


def jitter(face: np.ndarray, n: int, static: bool = False) -> list[str]:
    out = []
    for i in range(n):
        dx, dy = (0, 0) if static else (2 * i - n, i % 3 - 1)
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        f = cv2.warpAffine(face, m, (face.shape[1], face.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out.append(base64.b64encode(buf.tobytes()).decode())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--secret", required=True)
    a = ap.parse_args()
    c = httpx.Client(base_url=a.url, timeout=60)
    faces = crops(cv2.imread(IMG))
    me, other = faces[2], faces[3]
    login = "smoke_" + secrets.token_hex(3)
    pwd = "Smoke-pass-123"
    n = lambda: c.get("/nonce").json()["nonce"]
    results = []

    def check(name, cond, info=""):
        results.append(cond)
        print(("PASS " if cond else "FAIL ") + name, info)

    r = c.post("/enroll", json={"login": login, "password": pwd, "frames": jitter(me, 8), "nonce": n(),
                                "station": "ws-smoke", "scenario": "office_day"})
    check("enroll", r.status_code == 200, r.json().get("debug", {}).get("template_sim_mean"))

    body = {"login": login, "password": pwd, "frames": jitter(me, 4), "nonce": n(),
            "station": "ws-smoke", "scenario": "office_day"}
    r = c.post("/login", json=body)
    d = r.json().get("debug", {})
    check("login owner", r.status_code == 200, f"s={d.get('s')} s_live={d.get('s_live')} tau={d.get('tau')} t={d.get('series', {}).get('timings_ms')}")
    token = r.json().get("token")

    r = c.post("/login", json=body)
    check("replay rejected", r.status_code == 401 and r.json()["debug"]["reason"] == "NONCE_INVALID")

    r = c.post("/login", json={**body, "frames": jitter(other, 4), "nonce": n()})
    d = r.json().get("debug", {})
    check("other person denied", r.status_code == 401 and d.get("reason") == "SIMILARITY_LOW", f"s={d.get('s')}")

    r = c.post("/login", json={**body, "frames": jitter(me, 4, static=True), "nonce": n()})
    check("static series denied", r.json()["debug"]["reason"] == "STATIC_SERIES")

    r = c.post("/login", json={**body, "frames": jitter(me, 4), "nonce": n(), "scenario": "new_station_night"})
    d = r.json().get("debug", {})
    check("risky context raises tau", d.get("tau", 0) > 0.4, f"r={d.get('risk', {}).get('r')} tau={d.get('tau')} s={d.get('s')}")

    if token:
        h = {"X-Client-Secret": a.secret}
        check("introspect active", c.post("/introspect", json={"token": token}, headers=h).json()["active"] is True)
        c.post("/session/revoke", json={}, headers={"Authorization": f"Bearer {token}"})
        check("introspect after revoke", c.post("/introspect", json={"token": token}, headers=h).json()["active"] is False)

    print(f"{sum(results)}/{len(results)} checks passed")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
