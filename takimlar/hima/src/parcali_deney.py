"""Parçalı çıkarım: görüntüyü örtüşen parçalara bölüp her parçayı ayrı çalıştırır, NMS ile birleştirir.

Model girişi 416x416 olduğu için 1920x1080 resim küçültülünce uzaktaki küçük araçlar birkaç piksele
iner ve kaçırılır. Parçalara bölünce her parça daha az küçültülür, küçük araçlar daha iyi görünür.
Bedeli: her kare için model (1 + izgara x izgara) kez çalışır.

Kodda kullanım:
    from parcali_deney import ParcaliDedektor
    d = ParcaliDedektor(Dedektor("model"), izgara=2, oran=0.6)
    kutular = d(goruntu)            # Dedektor ile aynı çıktı: (N, 6) [x1, y1, x2, y2, guven, sinif]

canli.py ve degerlendir.py'de --parcali seçeneğiyle açılır (--izgara, --oran ile ayarlanır).

Tek başına deney olarak (takım klasöründen):
    python3 src/parcali_deney.py --cikti cikti-parca [--izgara 2 --oran 0.6]
Sonra: python3 src/metrik_hesapla.py --etiketler test-seti/etiketler --siniflar test-seti/siniflar.txt
       --tahminler cikti-parca/tahminler --sureler cikti-parca/sureler.txt --sonuc cikti-parca/sonuc.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HIMA = Path(__file__).resolve().parent.parent  # takimlar/hima/
sys.path.insert(0, str(HIMA / "src"))

from dedektor import Dedektor, nms  # noqa: E402


class ParcaliDedektor:
    """Bir Dedektor'ü sarar: tam kare + izgara x izgara örtüşen parça, sonra NMS."""

    def __init__(self, dedektor: Dedektor, izgara: int = 2, oran: float = 0.6, tam_kare: bool = True,
                 nms_iou: float = 0.5, kenar: int = 3):
        self.d = dedektor
        self.izgara = int(izgara)
        self.oran = float(oran)
        self.tam_kare = bool(tam_kare)
        self.nms_iou = float(nms_iou)
        self.kenar = int(kenar)
        # Dedektor'ün öteki alanları (cihaz, ozet ...) dışarıdan aynı şekilde okunabilsin
        self.cihaz = dedektor.cihaz

    def ozet(self) -> str:
        return (f"{self.d.ozet()} parcali={self.izgara}x{self.izgara} oran={self.oran} "
                f"tam_kare={int(self.tam_kare)}")

    def __call__(self, g: np.ndarray) -> np.ndarray:
        H, W = g.shape[:2]
        tum = []
        if self.tam_kare:
            tum.append(self.d(g))
        pw, ph = int(W * self.oran), int(H * self.oran)
        xs = np.linspace(0, W - pw, self.izgara).astype(int)
        ys = np.linspace(0, H - ph, self.izgara).astype(int)
        k = self.kenar
        for y0 in ys:
            for x0 in xs:
                r = self.d(g[y0:y0 + ph, x0:x0 + pw]).copy()
                if len(r) == 0:
                    continue
                # parçanın iç kenarına değen (kesilmiş) kutuları at; görüntü kenarındakileri tut
                iyi = np.ones(len(r), bool)
                if x0 > 0:
                    iyi &= r[:, 0] > k
                if y0 > 0:
                    iyi &= r[:, 1] > k
                if x0 + pw < W:
                    iyi &= r[:, 2] < pw - k
                if y0 + ph < H:
                    iyi &= r[:, 3] < ph - k
                r = r[iyi]
                r[:, [0, 2]] += x0
                r[:, [1, 3]] += y0
                tum.append(r)
        t = np.concatenate(tum, 0) if tum else np.zeros((0, 6), np.float32)
        if len(t):
            t = t[nms(t[:, :4], t[:, 4], self.nms_iou)]
        return t


def main() -> int:
    import cv2  # type: ignore

    from metrikler import yolo_tahmin_yaz

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--izgara", type=int, default=2)      # 2 -> 2x2 parça
    a.add_argument("--oran", type=float, default=0.6)    # parça boyu / görüntü boyu
    a.add_argument("--tam-kare", type=int, default=1)
    ay = a.parse_args()

    d = ParcaliDedektor(Dedektor(HIMA / "model", guven_esigi=0.05, cihaz="otomatik"),
                        izgara=ay.izgara, oran=ay.oran, tam_kare=bool(ay.tam_kare))
    (ay.cikti / "tahminler").mkdir(parents=True, exist_ok=True)
    sure = []
    for f in sorted((HIMA / "test-seti/goruntuler").glob("*.jpg")):
        g = cv2.imread(str(f))
        H, W = g.shape[:2]
        t0 = time.perf_counter()
        t = d(g)
        sure.append((time.perf_counter() - t0) * 1000)
        yolo_tahmin_yaz(ay.cikti / "tahminler" / (f.stem + ".txt"), [(0, *r[:5]) for r in t], W, H)
    (ay.cikti / "sureler.txt").write_text("\n".join(f"{s:.3f}" for s in sure))
    print("bitti", len(sure), "goruntu, ort ms", round(float(np.mean(sure)), 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
