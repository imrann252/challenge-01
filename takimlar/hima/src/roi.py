"""Yol bölgesi (ROI): yalnızca yol üzerindeki araçlar sayılır.

model/roi.json içinde her ad (klip1, klip2, klip3, canli ...) için bir ya da birkaç çokgen vardır.
Noktalar görüntü boyutuna oranla 0-1 arasıdır; böylece aynı çokgen 1920x1080 test resminde de
640x480 kamerada da çalışır. Bir tespit, kutusunun alt orta noktası (aracın yere değdiği yer)
çokgenlerden birinin içindeyse tutulur. Park halindeki ya da yol dışındaki araçlar böylece elenir.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def roi_oku(yol: str | Path) -> dict[str, list[np.ndarray]]:
    """roi.json'ı okur: {ad: [çokgen (K, 2) dizisi, ...]}. Dosya yoksa boş sözlük."""
    yol = Path(yol)
    if not yol.is_file():
        return {}
    veri = json.loads(yol.read_text(encoding="utf-8"))
    return {ad: [np.asarray(c, dtype=np.float64) for c in cokgenler]
            for ad, cokgenler in veri.items() if not ad.startswith("_")}


def noktalar_icinde(x: np.ndarray, y: np.ndarray, cokgen: np.ndarray) -> np.ndarray:
    """Noktaların (x, y) çokgenin içinde olup olmadığı (ışın atma yöntemi)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    icinde = np.zeros(x.shape, dtype=bool)
    n = len(cokgen)
    j = n - 1
    for i in range(n):
        xi, yi = cokgen[i]
        xj, yj = cokgen[j]
        kesiyor = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        icinde ^= kesiyor
        j = i
    return icinde


def roi_maskesi(kutular: np.ndarray, cokgenler: list[np.ndarray] | None, gen: int, yuk: int) -> np.ndarray:
    """kutular (N, >=4) [x1, y1, x2, y2, ...] piksel. Alt orta noktası ROI içinde olanlar True.

    cokgenler None ya da boşsa hepsi True (ROI yok = tüm görüntü).
    """
    kutular = np.asarray(kutular, dtype=np.float64)
    if kutular.size == 0:
        return np.zeros(0, dtype=bool)
    kutular = kutular.reshape(len(kutular), -1)
    if not cokgenler:
        return np.ones(len(kutular), dtype=bool)
    x = (kutular[:, 0] + kutular[:, 2]) / 2 / gen
    y = kutular[:, 3] / yuk
    m = np.zeros(len(kutular), dtype=bool)
    for c in cokgenler:
        m |= noktalar_icinde(x, y, c)
    return m


def roi_ciz(g: np.ndarray, cokgenler: list[np.ndarray] | None, renk=(255, 0, 255)) -> None:
    """Çokgenleri görüntünün üzerine çizer (yerinde)."""
    if not cokgenler:
        return
    import cv2  # type: ignore

    h, w = g.shape[:2]
    for c in cokgenler:
        p = (np.asarray(c) * [w, h]).astype(np.int32)
        cv2.polylines(g, [p], True, renk, max(1, round(h / 540)))
