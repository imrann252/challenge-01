#!/usr/bin/env python3
"""Yol bölgesini (ROI) fareyle çizip model/roi.json'a yazar. Ekran gerekir.

Kullanım (takım klasöründen):
  python3 src/roi_ciz.py --kaynak /dev/video2              # kameradan bir kare al, "canli" olarak kaydet
  python3 src/roi_ciz.py --kaynak video.mp4 --ad canli     # videonun ilk karesi
  python3 src/roi_ciz.py --kaynak test-seti/goruntuler/klip1_000000.jpg --ad klip1

Tuşlar:
  sol tık        nokta ekle (yolun kenarı boyunca, sırayla)
  sağ tık / u    son noktayı geri al
  n              bu çokgeni bitir, yenisine başla (birden çok yol parçası için)
  c              hepsini temizle
  s / Enter      kaydet ve çık
  q / Esc        kaydetmeden çık

Noktalar görüntü boyutuna oranla (0-1) kaydedilir, kamera çözünürlüğü değişse de geçerli kalır.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2  # type: ignore
import numpy as np

KOK = Path(__file__).resolve().parent


def kare_al(kaynak: str, genislik: int, yukseklik: int) -> np.ndarray:
    p = Path(kaynak)
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        g = cv2.imread(str(p))
    else:
        if kaynak.isdigit() or kaynak.startswith("/dev/video"):
            cap = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else kaynak, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
            for _ in range(10):  # kameranın pozlaması otursun
                cap.read()
        else:
            cap = cv2.VideoCapture(kaynak)
        ok, g = cap.read()
        cap.release()
        if not ok:
            g = None
    if g is None:
        raise SystemExit(f"görüntü alınamadı: {kaynak}")
    return g


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--kaynak", required=True, help="resim, video, kamera numarası ya da /dev/videoN")
    a.add_argument("--ad", default="canli", help="roi.json içindeki ad (varsayılan: canli)")
    a.add_argument("--roi", type=Path, default=KOK.parent / "model" / "roi.json")
    a.add_argument("--genislik", type=int, default=640)
    a.add_argument("--yukseklik", type=int, default=480)
    ay = a.parse_args()

    g = kare_al(ay.kaynak, ay.genislik, ay.yukseklik)
    H, W = g.shape[:2]
    olcek = min(1.0, 1280 / W)  # büyük resimleri ekrana sığdır
    goster = cv2.resize(g, (int(W * olcek), int(H * olcek))) if olcek < 1 else g.copy()
    cokgenler: list[list[tuple[float, float]]] = [[]]

    def fare(olay, x, y, *_):
        if olay == cv2.EVENT_LBUTTONDOWN:
            cokgenler[-1].append((x / goster.shape[1], y / goster.shape[0]))
        elif olay == cv2.EVENT_RBUTTONDOWN and cokgenler[-1]:
            cokgenler[-1].pop()

    pencere = f"ROI: {ay.ad}  (sol tik: nokta, n: yeni cokgen, s: kaydet, q: cik)"
    cv2.namedWindow(pencere)
    cv2.setMouseCallback(pencere, fare)
    while True:
        out = goster.copy()
        h, w = out.shape[:2]
        for c in cokgenler:
            if not c:
                continue
            p = (np.array(c) * [w, h]).astype(np.int32)
            cv2.polylines(out, [p], len(c) > 2, (255, 0, 255), 2)
            for q in p:
                cv2.circle(out, tuple(int(v) for v in q), 4, (0, 255, 255), -1)
        cv2.imshow(pencere, out)
        t = cv2.waitKey(30) & 0xFF
        if t in (ord("q"), 27):
            print("kaydedilmedi")
            return 1
        if t == ord("u") and cokgenler[-1]:
            cokgenler[-1].pop()
        elif t == ord("c"):
            cokgenler[:] = [[]]
        elif t == ord("n") and len(cokgenler[-1]) >= 3:
            cokgenler.append([])
        elif t in (ord("s"), 13, 10):
            break
    cv2.destroyAllWindows()

    tam = [[[round(x, 4), round(y, 4)] for x, y in c] for c in cokgenler if len(c) >= 3]
    if not tam:
        print("en az 3 noktalı bir çokgen gerekli; kaydedilmedi")
        return 1
    veri = json.loads(ay.roi.read_text(encoding="utf-8")) if ay.roi.is_file() else {}
    veri[ay.ad] = tam
    ay.roi.write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"kaydedildi: {ay.roi} -> '{ay.ad}' ({len(tam)} çokgen)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
