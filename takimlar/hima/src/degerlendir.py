#!/usr/bin/env python3
"""Test setindeki her görüntüde araç tespiti + takip + yoğunluk hesabı yapar.

Çıktılar (--cikti klasörüne):
  tahminler/<ad>.txt   YOLO biçiminde tespitler + güven (mAP için)
  takip.txt            takipçinin MOT biçimli çıktısı (MOTA/IDF1 için)
  sureler.txt          görüntü başına süre, ms (ön işleme + model + son işleme + takip)
  yogunluk.csv         her kare için araç sayısı, hız, doluluk, durum
  ek_metrikler.json    sonuc.json'a eklenecek ek sayılar (araç sayma hatası vb.)
  gorseller/           --gorsel verilirse çizilmiş görüntüler

Yol bölgesi: model/roi.json'da klip adıyla (klip1, klip2, ...) bir çokgen varsa, kutusunun alt orta
noktası bu çokgenin dışında kalan tespitler atılır (tahmin dosyasına da takipçiye de girmez).

Kareler test-seti/takip/kareler.txt sırasıyla işlenir. Takipçi her klibin başında sıfırlanır
(klip adı = dosya adındaki son "_" öncesi, ör. klip1_000006.jpg -> klip1).

Örnek:
  python3 src/degerlendir.py --test-seti test-seti --cikti cikti
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))

from goruntu import klasordeki_goruntuler, oku  # noqa: E402
from metrikler import mot_satiri, yolo_dosyasi_oku, yolo_tahmin_yaz  # noqa: E402
from roi import roi_maskesi, roi_oku  # noqa: E402
from takipci import Takipci, takip_ayarlari  # noqa: E402
from yogunluk import YogunlukOlcer  # noqa: E402


def kare_listesi(test_seti: Path) -> list[tuple[int, Path]]:
    """(kare_no, görüntü yolu) listesi. kare_no 1'den başlar, takip/gt.txt ile aynıdır."""
    goruntuler = test_seti / "goruntuler"
    kf = test_seti / "takip" / "kareler.txt"
    if kf.is_file():
        liste = []
        for satir in kf.read_text(encoding="utf-8").splitlines():
            if satir.strip():
                no, ad = satir.split(maxsplit=1)
                liste.append((int(no), goruntuler / ad.strip()))
        return liste
    return [(i + 1, p) for i, p in enumerate(klasordeki_goruntuler(goruntuler))]


def klip_adi(yol: Path) -> str:
    return yol.stem.rsplit("_", 1)[0] if "_" in yol.stem else ""


def gt_tespitleri(etiket: Path, W: int, H: int) -> np.ndarray:
    """Takipçiyi denemek için gerçek etiketleri tespit gibi verir (--gt-tespit)."""
    e = yolo_dosyasi_oku(etiket) if etiket.is_file() else np.zeros((0, 5))
    if len(e) == 0:
        return np.zeros((0, 6), np.float32)
    xc, yc, w, h = e[:, 1] * W, e[:, 2] * H, e[:, 3] * W, e[:, 4] * H
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2, np.ones_like(xc), np.zeros_like(xc)], 1)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--test-seti", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--model", type=Path, default=KOK.parent / "model", help="model klasörü ya da .onnx dosyası")
    a.add_argument("--parcali", action="store_true",
                   help="parçalı çıkarım: tam kare + izgara x izgara örtüşen parça (küçük araçlar için, daha yavaş)")
    a.add_argument("--izgara", type=int, default=2, help="parçalı çıkarımda parça sayısı (2 -> 2x2)")
    a.add_argument("--oran", type=float, default=0.6, help="parça boyu / görüntü boyu")
    a.add_argument("--cihaz", choices=["otomatik", "tidl", "cpu"], default="otomatik")
    a.add_argument("--fps", type=float, default=5.0,
                   help="test setindeki ardışık iki karenin arası (saniyede kare). Bizim set: 30 fps videodan her 6. kare = 5")
    a.add_argument("--guven", type=float, default=0.05, help="tahmin dosyalarına yazılacak en düşük güven")
    a.add_argument("--gorsel", type=int, default=0, help="çizilmiş görüntü kaydet: her N karede bir (0 = kapalı)")
    a.add_argument("--roi", type=Path, default=KOK.parent / "model" / "roi.json",
                   help="yol bölgeleri; klip adıyla eşleşen çokgen dışındaki tespitler atılır (dosya yoksa filtre yok)")
    a.add_argument("--gt-tespit", action="store_true", help="model yerine gerçek etiketleri kullan (takipçi denemesi)")
    ay = a.parse_args()

    ay.cikti.mkdir(parents=True, exist_ok=True)
    tahmin_dizini = ay.cikti / "tahminler"
    tahmin_dizini.mkdir(exist_ok=True)
    kareler = kare_listesi(ay.test_seti)
    if not kareler:
        print("test setinde görüntü yok", file=sys.stderr)
        return 1

    dedektor = None
    if not ay.gt_tespit:
        from dedektor import Dedektor

        dedektor = Dedektor(ay.model, guven_esigi=ay.guven, cihaz=ay.cihaz)
        if ay.parcali:  # küçük araçlar için parçalı çıkarım (model kare başına 1 + izgara² kez çalışır)
            from parcali_deney import ParcaliDedektor

            dedektor = ParcaliDedektor(dedektor, izgara=ay.izgara, oran=ay.oran)
        print(dedektor.ozet(), flush=True)
        ilk = oku(kareler[0][1])
        for _ in range(3):  # ısınma: ilk çalıştırmalar yavaş olur, süreye katılmaz
            dedektor(ilk)

    if ay.gorsel:
        import cv2  # çizim için OpenCV gerekir

        from cizim import ciz
        from roi import roi_ciz
        (ay.cikti / "gorseller").mkdir(exist_ok=True)

    roi = roi_oku(ay.roi)
    if roi:
        print(f"yol bölgesi (ROI): {', '.join(sorted(roi))}", flush=True)
    takipci = Takipci(**takip_ayarlari(ay.model, ay.parcali))
    olcer = YogunlukOlcer(fps=ay.fps)
    mot, sureler, yog_satirlar = [], [], []
    sayim_farki = []
    onceki_klip = None
    t_bas = time.perf_counter()
    for sira, (kare_no, yol) in enumerate(kareler):
        g = oku(yol)
        H, W = g.shape[:2]
        klip = klip_adi(yol)
        if klip != onceki_klip:
            takipci.sifirla()
            olcer.sifirla()
            onceki_klip = klip
        etiket = ay.test_seti / "etiketler" / (yol.stem + ".txt")

        t0 = time.perf_counter()
        tespit = gt_tespitleri(etiket, W, H) if ay.gt_tespit else dedektor(g)
        tespit = tespit[roi_maskesi(tespit, roi.get(klip), W, H)]  # yol dışındakiler sayılmaz
        izler = takipci.guncelle(tespit)
        yog = olcer.olc(takipci.gorunen_izler(), W, H)
        sureler.append((time.perf_counter() - t0) * 1000.0)

        yolo_tahmin_yaz(tahmin_dizini / (yol.stem + ".txt"),
                        [(0, *k[:4], k[4]) for k in tespit], W, H)
        for no, x1, y1, x2, y2, guven in izler:
            mot.append(mot_satiri(kare_no, no, x1, y1, x2, y2, guven, 0))
        yog_satirlar.append([kare_no, yol.name, yog["arac_sayisi"], f"{yog['hiz']:.3f}",
                             f"{yog['doluluk']:.3f}", yog["durum"]])
        if etiket.is_file():
            sayim_farki.append(abs(yog["arac_sayisi"] - len(yolo_dosyasi_oku(etiket))))

        if ay.gorsel and sira % ay.gorsel == 0:
            cizilmis = ciz(g, izler, yog)
            roi_ciz(cizilmis, roi.get(klip))
            cv2.imwrite(str(ay.cikti / "gorseller" / yol.name), cizilmis)
        if (sira + 1) % 50 == 0:
            print(f"{sira + 1}/{len(kareler)} kare, ortalama {np.mean(sureler):.1f} ms", flush=True)

    (ay.cikti / "takip.txt").write_text("\n".join(mot) + "\n", encoding="utf-8")
    (ay.cikti / "sureler.txt").write_text("\n".join(f"{s:.3f}" for s in sureler) + "\n", encoding="utf-8")
    with open(ay.cikti / "yogunluk.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kare", "goruntu", "arac_sayisi", "hiz_boy_sn", "doluluk", "durum"])
        w.writerows(yog_satirlar)

    ek = {}
    if sayim_farki:
        ek["arac_sayim_mae"] = round(float(np.mean(sayim_farki)), 4)
    if dedektor is not None:
        ek["tidl_hizlandirici"] = 1 if dedektor.cihaz == "TIDL" else 0
    durumlar = [s[5] for s in yog_satirlar]
    for d in ("AKICI", "YOGUN", "KILITLI"):
        ek[f"kare_orani_{d.lower()}"] = round(durumlar.count(d) / len(durumlar), 4)
    (ay.cikti / "ek_metrikler.json").write_text(json.dumps(ek, indent=2), encoding="utf-8")

    print(f"bitti: {len(kareler)} kare, {time.perf_counter() - t_bas:.1f} sn, "
          f"ortalama {np.mean(sureler):.1f} ms/kare", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
