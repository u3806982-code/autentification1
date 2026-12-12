"""E2. Проверка живости на собственных записях (наборов подделок нет).

Структура входных данных (видео .mp4/.avi или кадры .jpg/.png):
    eval/data/liveness/live/      — живое лицо перед камерой
    eval/data/liveness/print/     — распечатанное фото
    eval/data/liveness/replay/    — фото или видео на экране телефона/монитора
Из каждого видео берутся серии по 4 кадра (как при входе), из папки кадров —
каждый кадр отдельно. Считаются s_live, доли допуска при s_min и метрики в
терминах ISO/IEC 30107-3: APCER (доля атак, принятых как живые, по худшему
типу атаки), BPCER (доля живых, отклонённых), ACER = (APCER + BPCER) / 2.

Ограничение: малая выборка одного человека и одной камеры. Результат
показывает работоспособность модуля, а не его точность в общем случае.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.config import load_params
from app.face.engine import InsightFaceEngine
from app.face.liveness import aggregate_liveness, series_motion

VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE = {".jpg", ".jpeg", ".png", ".bmp"}


def series_from_video(path: Path, size: int = 4, step: int = 5) -> list[list[np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    frames, out = [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
            if len(frames) == size:
                out.append(frames)
                frames = []
        i += 1
    cap.release()
    return out


def score_series(eng, frames, min_motion) -> float | None:
    scores, crops = [], []
    for img in frames:
        faces = eng.detect(img)
        if len(faces) != 1:
            continue
        scores.append(eng.live_score(img, faces[0]))
        x1, y1, x2, y2 = (int(max(0, v)) for v in faces[0].bbox[:4])
        crops.append(cv2.resize(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (64, 64)))
    if not scores:
        return None
    return aggregate_liveness(scores, series_motion(crops) if len(crops) > 1 else 255.0, min_motion)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("eval/data/liveness"))
    ap.add_argument("--out", type=Path, default=Path("eval/results"))
    a = ap.parse_args()
    p = load_params()
    eng = InsightFaceEngine(p.model.name, p.model.version, "~/.insightface", p.model.det_size)
    res: dict[str, list[float]] = {}
    fta: dict[str, int] = {}
    for cls_dir in sorted(d for d in a.data.iterdir() if d.is_dir()):
        vals, miss = [], 0
        for f in sorted(cls_dir.iterdir()):
            groups = series_from_video(f) if f.suffix.lower() in VIDEO else (
                [[cv2.imread(str(f))]] if f.suffix.lower() in IMAGE else [])
            for g in groups:
                s = score_series(eng, g, p.login.min_motion)
                if s is None:
                    miss += 1
                else:
                    vals.append(s)
        res[cls_dir.name], fta[cls_dir.name] = vals, miss
    s_min = p.decision.s_min
    live = np.array(res.get("live", []))
    attacks = {k: np.array(v) for k, v in res.items() if k != "live"}
    bpcer = float(np.mean(live < s_min)) if live.size else None
    apcer_by = {k: float(np.mean(v >= s_min)) for k, v in attacks.items() if v.size}
    apcer = max(apcer_by.values()) if apcer_by else None
    out = {
        "s_min": s_min,
        "counts": {k: len(v) for k, v in res.items()}, "fta": fta,
        "s_live_median": {k: float(np.median(v)) if len(v) else None for k, v in res.items()},
        "BPCER": bpcer, "APCER_by_type": apcer_by, "APCER": apcer,
        "ACER": None if bpcer is None or apcer is None else (bpcer + apcer) / 2,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e2_liveness.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
