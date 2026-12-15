#!/usr/bin/env python3
"""Canlı çalışma: kameradan, videodan ya da görüntü klasöründen araç takibi + trafik durumu.

Örnekler (takım klasöründen):
  python3 src/canli.py --kaynak /dev/video2 --goster       # USB kamera (kartta Logitech Brio: /dev/video2)
  python3 src/canli.py --kaynak /dev/video2 --cikis kamera.mp4   # ekran yoksa kaydet
  python3 src/canli.py --kaynak yol.mp4 --cikis sonuc.mp4  # videoyu işle, çizilmiş videoyu kaydet
  python3 src/canli.py --kaynak test-seti/goruntuler --fps 5 --cikis demo.mp4

Ekranda: her araç için kutu + numara, sol üstte DURUM (AKICI/YOGUN/KILITLI), araç sayısı,
hız (araç boyu/sn), doluluk ve FPS. --csv verilirse her karenin yoğunluk değerleri yazılır.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2  # type: ignore

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))

from cizim import ciz  # noqa: E402
from dedektor import Dedektor  # noqa: E402
from goruntu import klasordeki_goruntuler  # noqa: E402
from roi import roi_ciz, roi_maskesi, roi_oku  # noqa: E402
from takipci import Takipci, takip_ayarlari  # noqa: E402
from yogunluk import YogunlukOlcer  # noqa: E402


def kareler(kaynak: str, genislik: int | None = None, yukseklik: int | None = None):
    """(kare, video_fps) üretir."""
    p = Path(kaynak)
    if p.is_dir():
        for y in klasordeki_goruntuler(p):
            g = cv2.imread(str(y))
            if g is not None:
                yield g, None
        return
    if kaynak.isdigit():
        cap = cv2.VideoCapture(int(kaynak), cv2.CAP_V4L2)
    elif kaynak.startswith("/dev/video"):
        cap = cv2.VideoCapture(kaynak, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(kaynak)
    if genislik and yukseklik:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    if not cap.isOpened():
        raise SystemExit(f"kaynak açılamadı: {kaynak}")
    fps = cap.get(cv2.CAP_PROP_FPS) or None
    try:
        while True:
            ok, g = cap.read()
            if not ok:
                break
            yield g, fps
    finally:
        cap.release()


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--kaynak", required=True, help="kamera numarası, /dev/videoN, video dosyası ya da görüntü klasörü")
    a.add_argument("--model", type=Path, default=KOK.parent / "model")
    a.add_argument("--parcali", action="store_true",
                   help="parçalı çıkarım: tam kare + izgara x izgara örtüşen parça (küçük araçlar için, daha yavaş)")
    a.add_argument("--izgara", type=int, default=2, help="parçalı çıkarımda parça sayısı (2 -> 2x2)")
    a.add_argument("--oran", type=float, default=0.6, help="parça boyu / görüntü boyu")
    a.add_argument("--cihaz", choices=["otomatik", "tidl", "cpu"], default="otomatik")
    a.add_argument("--fps", type=float, help="kaynağın kare hızı (verilmezse videodan okunur, yoksa 30)")
    a.add_argument("--genislik", type=int, default=640, help="kamera görüntü genişliği")
    a.add_argument("--yukseklik", type=int, default=480, help="kamera görüntü yüksekliği")
    a.add_argument("--roi", type=Path, default=KOK.parent / "model" / "roi.json", help="yol bölgeleri dosyası")
    a.add_argument("--roi-adi", default="canli", help="roi.json içindeki çokgenin adı (varsayılan: canli)")
    a.add_argument("--atla", type=int, default=1, help="her N karede bir işle (yavaş kartta hız için)")
    a.add_argument("--cikis", type=Path, help="çizilmiş videoyu kaydet (.mp4)")
    a.add_argument("--csv", type=Path, help="kare başına yoğunluk değerlerini yaz")
    a.add_argument("--goster", action="store_true", help="pencerede göster (ekran bağlıysa); q ile çık")
    ay = a.parse_args()

    dedektor = Dedektor(ay.model, guven_esigi=0.1, cihaz=ay.cihaz)
    if ay.cihaz == "tidl" and dedektor.cihaz != "TIDL":
        print("HATA: --cihaz tidl istendi ama hızlandırıcı kullanılamıyor (sudo ile çalıştırdınız mı?). "
              "CPU'da demo çok yavaş olacağı için çıkılıyor.", file=sys.stderr)
        return 2
    if ay.parcali:  # küçük araçlar için parçalı çıkarım (model kare başına 1 + izgara² kez çalışır)
        from parcali_deney import ParcaliDedektor

        dedektor = ParcaliDedektor(dedektor, izgara=ay.izgara, oran=ay.oran)
    print(dedektor.ozet(), flush=True)
    cokgenler = roi_oku(ay.roi).get(ay.roi_adi)
    print(f"yol bölgesi: {ay.roi_adi}" if cokgenler else "yol bölgesi yok: tüm görüntü kullanılıyor", flush=True)
    takipci = Takipci(**takip_ayarlari(ay.model, ay.parcali))
    olcer = None
    yazici = None
    csv_dosya = csv_yaz = None
    if ay.csv:
        csv_dosya = open(ay.csv, "w", newline="", encoding="utf-8")
        csv_yaz = csv.writer(csv_dosya)
        csv_yaz.writerow(["kare", "arac_sayisi", "hiz_boy_sn", "doluluk", "durum"])

    son = time.perf_counter()
    anlik_fps = 0.0
    try:
        for i, (g, kaynak_fps) in enumerate(kareler(ay.kaynak, ay.genislik, ay.yukseklik)):
            if i % ay.atla:
                continue
            if olcer is None:
                fps = (ay.fps or kaynak_fps or 30.0) / ay.atla
                olcer = YogunlukOlcer(fps=fps)
            H, W = g.shape[:2]
            tespit = dedektor(g)
            tespit = tespit[roi_maskesi(tespit, cokgenler, W, H)]  # yol dışındakiler sayılmaz
            izler = takipci.guncelle(tespit)
            yog = olcer.olc(takipci.gorunen_izler(), W, H)
            simdi = time.perf_counter()
            anlik_fps = 0.9 * anlik_fps + 0.1 * (1.0 / max(simdi - son, 1e-6)) if anlik_fps else 1.0 / max(simdi - son, 1e-6)
            son = simdi
            out = ciz(g, izler, yog, anlik_fps)
            roi_ciz(out, cokgenler)
            if csv_yaz:
                csv_yaz.writerow([i, yog["arac_sayisi"], f"{yog['hiz']:.3f}", f"{yog['doluluk']:.3f}", yog["durum"]])
            if ay.cikis:
                if yazici is None:
                    yazici = cv2.VideoWriter(str(ay.cikis), cv2.VideoWriter_fourcc(*"mp4v"), olcer.fps, (W, H))
                yazici.write(out)
            if ay.goster:
                cv2.imshow("arac takibi", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if i % 30 == 0:
                print(f"kare {i}: {yog['arac_sayisi']} arac, durum {yog['durum']}, {anlik_fps:.1f} FPS", flush=True)
    finally:
        if yazici is not None:
            yazici.release()
        if csv_dosya:
            csv_dosya.close()
        if ay.goster:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
