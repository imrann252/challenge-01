"""sonuc.json dosyasını Jüri Heyeti'nin beklediği biçimde yazar ve denetler.

Biçim (olcum/README.md, sablon/degerlendir.sh):
    {
      "metrik_adi": "mAP@0.5",            zorunlu, metin
      "metrik_degeri": 0.71,              zorunlu, sayı
      "fps": 24.3,                        isteğe bağlı
      "gecikme_ort_ms": 41.2,             isteğe bağlı
      "gecikme_p95_ms": 55.0,             isteğe bağlı
      "ornek_sayisi": 500,                isteğe bağlı
      "ek_metrikler": {"precision": 0.80} isteğe bağlı, metin -> sayı
    }
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ISTEGE_BAGLI = ("fps", "gecikme_ort_ms", "gecikme_p95_ms", "ornek_sayisi")


def _sayi_mi(d) -> bool:
    return isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d)


def _sayiya_cevir(d):
    if isinstance(d, np.generic):
        d = d.item()
    if isinstance(d, float):
        return round(d, 6)
    return d


def gecikme_ozeti(sureler_ms) -> dict:
    """Görüntü başına çıkarım sürelerinden (ms) fps, ortalama ve p95 gecikmeyi hesaplar."""
    s = np.asarray(list(sureler_ms), dtype=np.float64)
    if s.size == 0:
        return {}
    ort = float(s.mean())
    return {"fps": 1000.0 / ort if ort > 0 else 0.0,
            "gecikme_ort_ms": ort,
            "gecikme_p95_ms": float(np.percentile(s, 95))}


def sonuc_json_yaz(yol, metrik_adi: str, metrik_degeri: float, ek_metrikler: dict | None = None,
                   **istege_bagli) -> dict:
    """sonuc.json'u yazar; jürinin kontrolünden geçmeyecek bir değer varsa hata verir."""
    veri = {"metrik_adi": metrik_adi, "metrik_degeri": _sayiya_cevir(metrik_degeri)}
    for alan in ISTEGE_BAGLI:
        if istege_bagli.get(alan) is not None:
            veri[alan] = _sayiya_cevir(istege_bagli[alan])
    bilinmeyen = set(istege_bagli) - set(ISTEGE_BAGLI)
    if bilinmeyen:
        raise ValueError(f"bilinmeyen alan(lar): {sorted(bilinmeyen)}; ek_metrikler içine koyun")
    if ek_metrikler:
        ek = {str(k): _sayiya_cevir(v) for k, v in ek_metrikler.items()}
        veri["ek_metrikler"] = {k: v for k, v in ek.items() if _sayi_mi(v)}  # NaN vb. atılır

    hatalar = sonuc_denetle(veri)
    if hatalar:
        raise ValueError("sonuc.json geçersiz: " + "; ".join(hatalar))
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    Path(yol).write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return veri


def sonuc_denetle(veri: dict) -> list[str]:
    """olcum/calistir.py'deki sonucu_dogrula ile aynı kurallar. Boş liste = geçerli."""
    hatalar = []
    if not isinstance(veri.get("metrik_adi"), str) or not veri["metrik_adi"].strip():
        hatalar.append("metrik_adi boş olmayan bir metin olmalı")
    if not _sayi_mi(veri.get("metrik_degeri")):
        hatalar.append("metrik_degeri bir sayı olmalı")
    for alan in ISTEGE_BAGLI:
        if veri.get(alan) is not None and not _sayi_mi(veri[alan]):
            hatalar.append(f"{alan} bir sayı olmalı")
    ek = veri.get("ek_metrikler")
    if ek is not None and not (isinstance(ek, dict) and all(
            isinstance(k, str) and _sayi_mi(v) for k, v in ek.items())):
        hatalar.append("ek_metrikler, metrik adından sayıya bir eşleme olmalı")
    return hatalar
