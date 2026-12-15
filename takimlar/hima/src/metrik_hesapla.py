#!/usr/bin/env python3
"""Tahminleri gerçek etiketlerle karşılaştırır ve sonuc.json yazar.

En basit kullanım (degerlendir.sh içinden):

    python3 src/metrik_hesapla.py \
        --etiketler "$TEST_SETI/etiketler" \
        --siniflar  "$TEST_SETI/siniflar.txt" \
        --tahminler "$CIKTI_DIZINI/tahminler" \
        --sonuc     "$CIKTI_DIZINI/sonuc.json"

Takip (MOTA/IDF1) de hesaplanacaksa ek olarak:
        --mot-gercek "$TEST_SETI/takip/gt.txt" --mot-tahmin "$CIKTI_DIZINI/takip.txt"

FPS/gecikme yazmak için çıkarım kodu, görüntü başına süreleri (ms) her satıra bir sayı
olacak şekilde bir dosyaya yazar ve --sureler ile verilir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrikler import siniflari_oku, takip_dosyalarini_degerlendir, tespit_klasorlerini_degerlendir  # noqa: E402
from sonuc_json import gecikme_ozeti, sonuc_json_yaz  # noqa: E402

ANA_METRIKLER = ("mAP@0.5", "mAP@0.5:0.95", "MOTA", "IDF1")


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--etiketler", type=Path, required=True, help="gerçek YOLO etiketlerinin klasörü")
    a.add_argument("--tahminler", type=Path, required=True, help="model tahminlerinin klasörü (YOLO + güven)")
    a.add_argument("--siniflar", type=Path, required=True, help="siniflar.txt")
    a.add_argument("--sonuc", type=Path, required=True, help="yazılacak sonuc.json")
    a.add_argument("--ana-metrik", default="mAP@0.5", choices=ANA_METRIKLER,
                   help="sonuc.json'daki ana metrik (varsayılan mAP@0.5)")
    a.add_argument("--max-tespit", type=int, default=100,
                   help="görüntü ve sınıf başına en çok tespit (pycocotools: 100)")
    a.add_argument("--guven-esigi", type=float, default=0.25, help="precision/recall için güven eşiği")
    a.add_argument("--mot-gercek", type=Path, help="takip için gerçek MOT dosyası (CVAT gt.txt)")
    a.add_argument("--mot-tahmin", type=Path, help="takipçinin MOT çıktısı")
    a.add_argument("--mot-etiketler", type=Path,
                   help="CVAT MOT dışa aktarımındaki labels.txt (verilmezse gt.txt'nin yanında aranır)")
    a.add_argument("--mot-sinif-ayir", action="store_true",
                   help="birden çok sınıf varsa her sınıfı ayrı eşleştir")
    a.add_argument("--ek-json", type=Path, help="sonuc.json ek_metrikler'e eklenecek sayılar (JSON sözlük)")
    a.add_argument("--sureler", type=Path, help="görüntü başına çıkarım süreleri (ms), satır başına bir sayı")
    ay = a.parse_args()

    siniflar = siniflari_oku(ay.siniflar)
    tespit = tespit_klasorlerini_degerlendir(ay.etiketler, ay.tahminler, len(siniflar), siniflar,
                                             max_tespit=ay.max_tespit, guven_esigi=ay.guven_esigi)
    metrikler = dict(tespit)
    if ay.mot_gercek and ay.mot_tahmin:
        metrikler.update(takip_dosyalarini_degerlendir(ay.mot_gercek, ay.mot_tahmin, siniflar,
                                                       gercek_etiket_dosyasi=ay.mot_etiketler,
                                                       sinif_ayir=ay.mot_sinif_ayir))
    elif ay.ana_metrik in ("MOTA", "IDF1"):
        a.error(f"{ay.ana_metrik} için --mot-gercek ve --mot-tahmin gerekli")

    zaman = {}
    if ay.sureler and ay.sureler.is_file():
        zaman = gecikme_ozeti(float(x) for x in ay.sureler.read_text().split())

    ana = metrikler.pop(ay.ana_metrik)
    sayilar = {"goruntu_sayisi", "gercek_kutu_sayisi"}
    ek = {k: v for k, v in metrikler.items() if k not in sayilar}
    if ay.ek_json and ay.ek_json.is_file():
        import json
        ek.update(json.loads(ay.ek_json.read_text(encoding="utf-8")))
    veri = sonuc_json_yaz(ay.sonuc, ay.ana_metrik, ana, ek_metrikler=ek,
                          ornek_sayisi=metrikler["goruntu_sayisi"], **zaman)

    print(f"{ay.ana_metrik} = {ana:.4f}")
    for k, v in veri.get("ek_metrikler", {}).items():
        print(f"  {k:<16} {v}")
    print(f"yazıldı: {ay.sonuc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
