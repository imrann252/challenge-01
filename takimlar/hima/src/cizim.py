"""Görüntü üzerine kutuları, iz numaralarını ve trafik durumunu çizer (OpenCV gerekir)."""

from __future__ import annotations

import numpy as np

import cv2  # type: ignore

DURUM_RENGI = {"AKICI": (60, 180, 60), "YOGUN": (0, 170, 255), "KILITLI": (40, 40, 220)}


def _iz_rengi(no: int) -> tuple[int, int, int]:
    r = np.random.default_rng(no * 7919)
    return tuple(int(c) for c in r.integers(60, 255, 3))


def ciz(g: np.ndarray, izler, yogunluk: dict | None = None, fps: float | None = None) -> np.ndarray:
    """izler: [(iz_no, x1, y1, x2, y2, guven), ...]. Görüntünün kopyasını döndürür."""
    out = g.copy()
    kal = max(1, round(g.shape[0] / 540))
    for no, x1, y1, x2, y2, guven in izler:
        renk = _iz_rengi(int(no))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, renk, kal)
        yazi = f"{int(no)}"
        (tw, th), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * kal, kal)
        cv2.rectangle(out, (p1[0], p1[1] - th - 4), (p1[0] + tw + 4, p1[1]), renk, -1)
        cv2.putText(out, yazi, (p1[0] + 2, p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * kal, (0, 0, 0), kal)

    if yogunluk is not None:
        durum = yogunluk["durum"]
        hiz = yogunluk["hiz"]
        satirlar = [f"DURUM: {durum}", f"Arac: {yogunluk['arac_sayisi']}",
                    f"Hiz: {hiz:.2f} boy/sn" if np.isfinite(hiz) else "Hiz: -",
                    f"Doluluk: %{100 * yogunluk['doluluk']:.0f}"]
        if fps:
            satirlar.append(f"FPS: {fps:.1f}")
        s = 0.7 * kal
        yuk = int(32 * kal)
        gen = int(300 * kal)
        cv2.rectangle(out, (0, 0), (gen, yuk * len(satirlar) + 10), (0, 0, 0), -1)
        cv2.rectangle(out, (0, 0), (gen, yuk + 6), DURUM_RENGI.get(durum, (128, 128, 128)), -1)
        for i, t in enumerate(satirlar):
            cv2.putText(out, t, (10, yuk * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), kal + 1)
    return out
