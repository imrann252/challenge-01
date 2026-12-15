"""Görüntü okuma ve modele hazırlama (ön işleme).

OpenCV (cv2) varsa onu kullanır; yoksa Pillow ile çalışır. İkisi de kartta genelde hazırdır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - kartta cv2 yoksa
    cv2 = None

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}


def oku(yol: str | Path) -> np.ndarray:
    """Görüntüyü BGR (H, W, 3) uint8 olarak okur."""
    if cv2 is not None:
        g = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if g is None:
            raise OSError(f"görüntü okunamadı: {yol}")
        return g
    from PIL import Image

    with Image.open(yol) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1])


def _boyutla(g: np.ndarray, gen: int, yuk: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(g, (gen, yuk), interpolation=cv2.INTER_LINEAR)
    from PIL import Image

    return np.asarray(Image.fromarray(g).resize((gen, yuk), Image.BILINEAR))


def kutulu_boyutla(g: np.ndarray, hedef_gen: int, hedef_yuk: int, dolgu: str = "sol_ust",
                   dolgu_rengi: int = 114) -> tuple[np.ndarray, float, float, float]:
    """En-boy oranını bozmadan küçültür, kalan yeri gri ile doldurur (letterbox).

    dolgu: "sol_ust" (YOLOX), "orta" (YOLO/ultralytics) ya da "yok" (oranı bozarak germe).
    Döndürür: (yeni görüntü, olcek, kaydirma_x, kaydirma_y). "yok" için olcek (sx, sy) demetidir.
    """
    h, w = g.shape[:2]
    if dolgu == "yok":
        return _boyutla(g, hedef_gen, hedef_yuk), (hedef_gen / w, hedef_yuk / h), 0.0, 0.0
    r = min(hedef_gen / w, hedef_yuk / h)
    yw, yh = int(round(w * r)), int(round(h * r))
    kucuk = _boyutla(g, yw, yh)
    tuval = np.full((hedef_yuk, hedef_gen, 3), dolgu_rengi, dtype=np.uint8)
    if dolgu == "orta":
        kx, ky = (hedef_gen - yw) // 2, (hedef_yuk - yh) // 2
    else:
        kx, ky = 0, 0
    tuval[ky:ky + yh, kx:kx + yw] = kucuk
    return tuval, r, float(kx), float(ky)


def klasordeki_goruntuler(klasor: str | Path) -> list[Path]:
    return sorted(p for p in Path(klasor).iterdir() if p.suffix.lower() in GORUNTU_UZANTILARI)
