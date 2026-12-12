"""Шаг 0 экспериментов: эмбеддинги всех изображений LFW.

LFW (13 233 изображения, 5 749 человек) скачивается вручную или флагом
--download (архив lfw.tgz с figshare, зеркало scikit-learn). Изображения
250x250, лицо в центре: из найденных лиц берётся ближайшее к центру.
Отказы детекции фиксируются отдельно (FTA), а не выбрасываются молча.

Результат: eval/results/lfw_embeddings.npz (names, paths, emb[N,512], fta).
Пример:  python -m eval.lfw_embed --lfw-dir data/lfw
"""

from __future__ import annotations

import argparse
import tarfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from app.config import load_params
from app.face.engine import InsightFaceEngine

LFW_URL = "https://ndownloader.figshare.com/files/5976018"  # lfw.tgz


def download(dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    tgz = dst / "lfw.tgz"
    if not tgz.exists():
        print("downloading", LFW_URL)
        urllib.request.urlretrieve(LFW_URL, tgz)
    with tarfile.open(tgz) as tf:
        tf.extractall(dst, filter="data")
    return dst / "lfw"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw-dir", type=Path, default=Path("eval/data/lfw"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("eval/results/lfw_embeddings.npz"))
    ap.add_argument("--limit", type=int, default=0, help="для отладки: обработать первые N изображений")
    a = ap.parse_args()
    root = download(a.lfw_dir.parent) if a.download else a.lfw_dir
    files = sorted(root.glob("*/*.jpg"))
    if a.limit:
        files = files[: a.limit]
    if not files:
        raise SystemExit(f"no images under {root}")
    p = load_params()
    eng = InsightFaceEngine(p.model.name, p.model.version, "~/.insightface", p.model.det_size)
    names, paths, embs, fta = [], [], [], []
    t0 = time.time()
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        faces = eng.detect(img) if img is not None else []
        if not faces:
            fta.append(str(f.relative_to(root)))
            continue
        h, w = img.shape[:2]
        c = np.array([w / 2, h / 2])
        face = min(faces, key=lambda x: np.linalg.norm((x.bbox[:2] + x.bbox[2:4]) / 2 - c))
        embs.append(eng.embed(img, face))
        names.append(f.parent.name)
        paths.append(str(f.relative_to(root)))
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"{i + 1}/{len(files)}  {el:.0f}s  ~{el / (i + 1) * (len(files) - i - 1):.0f}s left")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, names=np.array(names), paths=np.array(paths),
                        emb=np.stack(embs).astype(np.float32), fta=np.array(fta),
                        model_version=p.model.version)
    print(f"saved {len(embs)} embeddings, FTA={len(fta)} ({len(fta) / len(files):.2%}) -> {a.out}")


if __name__ == "__main__":
    main()
