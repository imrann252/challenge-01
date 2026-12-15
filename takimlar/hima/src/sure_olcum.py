#!/usr/bin/env python3
"""Kare başına aşama sürelerini ölçer: süre nereye gidiyor?

Boru hattı, canli.py / degerlendir.py ile aynı bileşenleri kullanır ama onlara dokunmaz:
  okuma -> (isteğe bağlı yeniden boyutlandırma) -> Dedektor [ön işlem, model, çözme, NMS, geri kalan]
        -> Takipci -> YogunlukOlcer -> çizim

Kullanım (takım klasöründe, kartta hızlandırıcı için sudo ile):
  sudo python3 src/sure_olcum.py                       # test setinin ilk 100 karesi, 1080p
  sudo python3 src/sure_olcum.py --boyut 640x480       # canlı kamera gibi: okunan kare 640x480'e küçültülür
  sudo python3 src/sure_olcum.py --model /yol/model --kare 200 --cikti sure.json

Not: ilk --isinma kare sayılmaz (TIDL ilk çağrıda ısınır). Kareler sırayla verilir (takipçi gerçekçi çalışsın).
Bu betik normal çalışmayı değiştirmez; yalnızca ölçüm içindir.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

BU = Path(__file__).resolve().parent
sys.path.insert(0, str(BU))

import cv2  # noqa: E402
import dedektor as dedektor_modulu  # noqa: E402
from cizim import ciz  # noqa: E402
from dedektor import Dedektor  # noqa: E402
from goruntu import oku  # noqa: E402
from takipci import Takipci, takip_ayarlari  # noqa: E402
from yogunluk import YogunlukOlcer  # noqa: E402

SURELER: dict[str, float] = defaultdict(float)


def zamanla(ad: str, f):
    def sarmal(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            SURELER[ad] += time.perf_counter() - t
    return sarmal


class OturumVekili:
    """onnxruntime oturumunun run() çağrısını ölçer, gerisini olduğu gibi iletir."""

    def __init__(self, oturum):
        self._o = oturum

    def run(self, *a, **k):
        t = time.perf_counter()
        try:
            return self._o.run(*a, **k)
        finally:
            SURELER["model"] += time.perf_counter() - t

    def __getattr__(self, ad):
        return getattr(self._o, ad)


def goruntuleri_bul(klasor: Path) -> list[Path]:
    uzantilar = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in klasor.rglob("*") if p.suffix.lower() in uzantilar)


def takipci_olustur(model: Path) -> Takipci:
    # takip_ayarlari'nın imzası sürümler arasında değişmiş olabilir (model_yolu[, parcali])
    n = len(inspect.signature(takip_ayarlari).parameters)
    ayar = takip_ayarlari(model) if n == 1 else takip_ayarlari(model, False)
    return Takipci(**ayar)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", type=Path, default=BU.parent / "model")
    a.add_argument("--goruntuler", type=Path, default=BU.parent / "test-seti" / "goruntuler")
    a.add_argument("--kare", type=int, default=100, help="ölçülecek kare sayısı (ısınma hariç)")
    a.add_argument("--isinma", type=int, default=10)
    a.add_argument("--cihaz", choices=["otomatik", "tidl", "cpu"], default="otomatik")
    a.add_argument("--boyut", help="GENxYUK, örn. 640x480: okunan kareyi bu boyuta küçült (canlı kamera gibi)")
    a.add_argument("--cikti", type=Path, help="sonucu JSON olarak yaz")
    ay = a.parse_args()

    yollar = goruntuleri_bul(ay.goruntuler)
    gerekli = ay.kare + ay.isinma
    if len(yollar) < gerekli:
        print(f"UYARI: {ay.goruntuler} içinde {len(yollar)} görüntü var, {gerekli} isteniyor; hepsi kullanılacak.")
        gerekli = len(yollar)
    yollar = yollar[:gerekli]
    hedef = None
    if ay.boyut:
        g, y = ay.boyut.lower().split("x")
        hedef = (int(g), int(y))

    d = Dedektor(ay.model, guven_esigi=0.1, cihaz=ay.cihaz)   # canli.py ile aynı eşik
    print(d.ozet(), flush=True)

    # aşama kronometreleri
    d.oturum = OturumVekili(d.oturum)
    d.on_isle = zamanla("on_isle", d.on_isle)
    d._son_isle = zamanla("cozme", d._son_isle)
    dedektor_modulu.nms = zamanla("nms", dedektor_modulu.nms)
    tespit_et = zamanla("dedektor_toplam", d.__call__)

    takipci = takipci_olustur(ay.model)
    olcer = YogunlukOlcer(fps=10.0)

    sayilan = 0
    toplam_t = 0.0
    for i, yol in enumerate(yollar):
        olc = i >= ay.isinma
        if i == ay.isinma:          # ısınma bitti: sayaçları sıfırla
            SURELER.clear()
            toplam_t = 0.0
        t0 = time.perf_counter()

        t = time.perf_counter()
        g = oku(yol)
        SURELER["okuma"] += time.perf_counter() - t

        if hedef:
            t = time.perf_counter()
            g = cv2.resize(g, hedef, interpolation=cv2.INTER_AREA)
            SURELER["yeniden_boyut"] += time.perf_counter() - t

        tespit = tespit_et(g)

        t = time.perf_counter()
        izler = takipci.guncelle(tespit)
        SURELER["takip"] += time.perf_counter() - t

        t = time.perf_counter()
        H, W = g.shape[:2]
        yog = olcer.olc(takipci.gorunen_izler(), W, H)
        SURELER["yogunluk"] += time.perf_counter() - t

        t = time.perf_counter()
        ciz(g, izler, yog, 10.0)
        SURELER["cizim"] += time.perf_counter() - t

        if olc:
            toplam_t += time.perf_counter() - t0
            sayilan += 1

    if not sayilan:
        print("Ölçülecek kare yok (isinma >= görüntü sayısı).")
        return 1

    # Dedektor toplamından alt aşamaları çıkar: "diğer" = kutu süzme, ölçek geri çevirme vb.
    sure = dict(SURELER)
    alt = sum(sure.get(k, 0.0) for k in ("on_isle", "model", "cozme", "nms"))
    sure["dedektor_diger"] = max(sure.get("dedektor_toplam", 0.0) - alt, 0.0)

    sirali = ["okuma", "yeniden_boyut", "on_isle", "model", "cozme", "nms", "dedektor_diger",
              "takip", "yogunluk", "cizim"]
    ortalama_ms = {k: 1000.0 * sure[k] / sayilan for k in sirali if k in sure}
    toplam_ms = 1000.0 * toplam_t / sayilan

    print(f"\n{sayilan} kare ölçüldü, cihaz={d.cihaz}, kare boyutu="
          f"{'%dx%d' % hedef if hedef else 'özgün'}")
    print(f"{'aşama':<18}{'ms/kare':>10}{'pay':>8}")
    for k, v in ortalama_ms.items():
        print(f"{k:<18}{v:>10.1f}{100 * v / toplam_ms:>7.0f}%")
    print(f"{'TOPLAM':<18}{toplam_ms:>10.1f}{'':>8}   -> {1000.0 / toplam_ms:.1f} FPS")
    if d.cihaz != "TIDL" and ay.cihaz != "cpu":
        print("\nUYARI: model hızlandırıcıda çalışmadı (CPU). Kartta sudo ile çalıştırın.")

    if ay.cikti:
        ay.cikti.write_text(json.dumps({
            "cihaz": d.cihaz, "kare": sayilan, "boyut": ay.boyut or "ozgun",
            "ortalama_ms": ortalama_ms, "toplam_ms": toplam_ms, "fps": 1000.0 / toplam_ms,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
