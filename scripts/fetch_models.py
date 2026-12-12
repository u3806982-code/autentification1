"""Загрузка моделей InsightFace (buffalo_l + liveness) в MODEL_ROOT.

Запускается при сборке Docker-образа, чтобы демонстрация работала без сети.
"""

import os

from insightface.app import FaceAnalysis

root = os.environ.get("MODEL_ROOT", "~/.insightface")
fa = FaceAnalysis(name="buffalo_l", root=root, allowed_modules=["detection", "recognition"],
                  addons=["liveness"], providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
print("models ready in", os.path.expanduser(root), list(fa.models), list(fa.addons))
