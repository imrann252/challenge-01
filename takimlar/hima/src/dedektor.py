"""Araç dedektörü: ONNX modelini çalıştırır, kutuları tek sınıfa (arac = 0) indirger.

Model türü değiştirilebilir. Desteklenen ONNX çıktıları:

  yolox  : Megvii YOLOX dışa aktarımı, (1, N, 5 + C)  [cx, cy, w, h, nesnellik, sınıf puanları]
           Ham (ızgara çözülmemiş) ya da çözülmüş olabilir; kod kendisi anlar.
  yolo   : Ultralytics YOLOv8/YOLO11 vb., (1, 4 + C, N)  [cx, cy, w, h, sınıf puanları]
  hazir  : NMS'i modelin içinde olan çıktılar (TI edgeai-modelmaker YOLOX, ultralytics nms=True):
           (1, N, 6) [x1, y1, x2, y2, puan, sınıf]  ya da  (1, N, 5) + (1, N) sınıf.

Ayarlar model/model.json dosyasından okunur (yoksa varsayılanlar). TI model klasöründeki
param.yaml varsa ön işleme ayarları oradan da alınır.

Hızlandırıcı: onnxruntime'da TIDLExecutionProvider varsa ve derlenmiş "artifacts" klasörü
bulunursa model TIDL üzerinde çalışır; yoksa CPU'da çalışır.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from goruntu import kutulu_boyutla

# COCO'daki araç sınıfları: car=2, motorcycle=3, bus=5, truck=7. Bisiklet (1) araç sayılmaz.
COCO_ARAC_SINIFLARI = [2, 3, 5, 7]

VARSAYILAN = {
    # model türüne göre değişen ön işleme varsayılanları
    "yolox": {"renk": "BGR", "olcek": 1.0, "ortalama": [0, 0, 0], "dolgu": "sol_ust"},
    "yolo": {"renk": "RGB", "olcek": 1 / 255.0, "ortalama": [0, 0, 0], "dolgu": "orta"},
    "hazir": {"renk": "BGR", "olcek": 1.0, "ortalama": [0, 0, 0], "dolgu": "sol_ust"},
}


def nms(kutular: np.ndarray, puanlar: np.ndarray, iou_esigi: float) -> np.ndarray:
    """Çakışan kutulardan en yüksek puanlıyı tutar. Tutulan indeksleri döndürür."""
    if len(kutular) == 0:
        return np.zeros(0, dtype=np.int64)
    x1, y1, x2, y2 = kutular.T
    alan = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    sira = puanlar.argsort()[::-1]
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(i)
        if sira.size == 1:
            break
        r = sira[1:]
        w = np.clip(np.minimum(x2[i], x2[r]) - np.maximum(x1[i], x1[r]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[r]) - np.maximum(y1[i], y1[r]), 0, None)
        kes = w * h
        iou = kes / np.maximum(alan[i] + alan[r] - kes, 1e-9)
        sira = r[iou <= iou_esigi]
    return np.asarray(tut, dtype=np.int64)


def _param_yaml_oku(klasor: Path) -> dict:
    """TI model klasöründeki param.yaml'dan ön işleme ayarlarını çeker (PyYAML varsa)."""
    yol = klasor / "param.yaml"
    if not yol.is_file():
        return {}
    try:
        import yaml  # type: ignore
    except ImportError:
        return {}
    try:
        p = yaml.safe_load(yol.read_text()) or {}
    except Exception:
        return {}
    on = p.get("preprocess", {}) or {}
    a = {}
    if "mean" in on:
        a["ortalama"] = list(on["mean"])
    if "scale" in on:
        s = on["scale"]
        a["olcek"] = list(s) if isinstance(s, (list, tuple)) else float(s)
    if on.get("reverse_channels") is not None:
        # TI edgeai-benchmark görüntüyü RGB okur; reverse_channels=True -> modele BGR gider (YOLOX)
        a["renk"] = "BGR" if on["reverse_channels"] else "RGB"
    rwp = on.get("resize_with_pad")
    if rwp is not None:
        if isinstance(rwp, (list, tuple)):
            a["dolgu"] = ("sol_ust" if "corner" in rwp else "orta") if rwp and rwp[0] else "yok"
        else:
            a["dolgu"] = "sol_ust" if rwp else "yok"
    return a


def _uyari(msg: str) -> None:
    print(f"[dedektor] {msg}", file=sys.stderr)


class Dedektor:
    """Kullanım:  d = Dedektor("model");  kutular = d(goruntu_bgr)

    kutular: (N, 6) numpy dizisi, her satır [x1, y1, x2, y2, guven, sinif]  (piksel, sinif = 0)
    """

    def __init__(self, model_yolu: str | os.PathLike = "model", guven_esigi: float = 0.05,
                 nms_iou: float = 0.6, cihaz: str = "otomatik", max_tespit: int = 300,
                 is_parcacigi: int | None = None, ayar_dosyasi: str | os.PathLike | None = None):
        import onnxruntime as ort

        yol = Path(model_yolu)
        klasor = yol if yol.is_dir() else yol.parent
        ayar_yolu = Path(ayar_dosyasi) if ayar_dosyasi else klasor / "model.json"
        ayar = json.loads(ayar_yolu.read_text(encoding="utf-8")) if ayar_yolu.is_file() else {}

        if yol.is_dir():
            if ayar.get("dosya"):
                yol = klasor / ayar["dosya"]
            else:
                adaylar = sorted(klasor.glob("*.onnx")) + sorted(klasor.glob("model/*.onnx"))
                if not adaylar:
                    raise FileNotFoundError(f"{klasor} içinde .onnx model dosyası yok "
                                            "(model/indir.txt ile indirildi mi?)")
                yol = adaylar[0]
        self.model_yolu = yol
        self.guven_esigi = float(ayar.get("guven_esigi", guven_esigi))
        self.nms_iou = float(ayar.get("nms_iou", nms_iou))
        self.max_tespit = max_tespit

        # ---- oturum: önce TIDL hızlandırıcısı, olmazsa CPU
        saglayicilar = ort.get_available_providers()
        artifacts = klasor / ayar.get("artifacts", "artifacts")
        so = ort.SessionOptions()
        if is_parcacigi:
            so.intra_op_num_threads = is_parcacigi
        self.cihaz = "CPU"
        self.oturum = None
        tidl_var = "TIDLExecutionProvider" in saglayicilar
        if cihaz in ("otomatik", "tidl") and tidl_var and artifacts.is_dir() and any(artifacts.iterdir()):
            try:
                secenek = {"artifacts_folder": str(artifacts), "debug_level": 0}
                self.oturum = ort.InferenceSession(str(yol), sess_options=so,
                                                   providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                                   provider_options=[secenek, {}])
                self.cihaz = "TIDL"
                # onnxruntime TIDL'i başlatamazsa hata vermeden CPU'ya düşebilir (örn. root olmadan
                # /dev/mem'e erişilemez). Gerçekte hangi sağlayıcının etkin olduğunu kontrol et.
                etkin = self.oturum.get_providers()
                if not etkin or etkin[0] != "TIDLExecutionProvider":
                    self.cihaz = "CPU"
                    _uyari("UYARI: TIDL hızlandırıcısı başlatılamadı, model CPU'da çalışıyor (çok yavaş olur). "
                           "Kartta hızlandırıcı için root gerekir: sudo ile çalıştırın.")
            except Exception as h:  # derleme dosyaları bu modele ait değilse vb.
                _uyari(f"UYARI: TIDL ile açılamadı, CPU kullanılacak: {h}")
            if self.cihaz == "TIDL" and hasattr(os, "geteuid") and os.geteuid() != 0:
                _uyari("UYARI: root olmadan çalışıyorsunuz; TIDL hızlandırıcısı root yetkisi ister. "
                       "Hız beklenenden düşükse sudo ile çalıştırın.")
        elif cihaz == "tidl":
            _uyari("TIDL istendi ama " + ("artifacts klasörü yok" if tidl_var else
                                          "onnxruntime'da TIDLExecutionProvider yok") + "; CPU kullanılacak")
        if self.oturum is None:
            self.oturum = ort.InferenceSession(str(yol), sess_options=so, providers=["CPUExecutionProvider"])

        # ---- giriş
        giris = self.oturum.get_inputs()[0]
        self.giris_adi = giris.name
        self.giris_uint8 = "uint8" in giris.type
        sekil = giris.shape
        boyut = ayar.get("girdi_boyutu")  # [yukseklik, genislik]
        if boyut is None:
            h, w = sekil[2], sekil[3]
            boyut = [h if isinstance(h, int) else 640, w if isinstance(w, int) else 640]
        self.yuk, self.gen = int(boyut[0]), int(boyut[1])

        # ---- model türü
        ciktilar = self.oturum.get_outputs()
        self.tur = ayar.get("tur") or self._tur_bul([o.shape for o in ciktilar])
        on = dict(VARSAYILAN[self.tur])
        on.update(_param_yaml_oku(klasor))
        on.update({k: ayar[k] for k in ("renk", "olcek", "ortalama", "dolgu") if k in ayar})
        self.renk = on["renk"].upper()
        self.dolgu = on["dolgu"]
        self.ortalama = np.asarray(on["ortalama"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.olcek = np.asarray(on["olcek"], dtype=np.float32).reshape(-1)
        self.olcek = (self.olcek if self.olcek.size == 3 else np.repeat(self.olcek, 3)).reshape(1, 3, 1, 1)

        # ---- hangi sınıflar araç?  "hepsi" ya da sınıf numaraları listesi
        self.arac_siniflari = ayar.get("arac_siniflari", "otomatik")
        self.yolox_cozulmus = None  # ilk çalıştırmada anlaşılır
        self._izgara = None

    # ------------------------------------------------------------------ yardımcılar
    @staticmethod
    def _tur_bul(sekiller: list) -> str:
        s = [tuple(d if isinstance(d, int) else -1 for d in sh) for sh in sekiller]
        if len(s) >= 2 or (s and s[0][-1] in (5, 6) and len(s[0]) >= 3 and 0 < s[0][-2] <= 1000):
            return "hazir"
        sh = s[0]
        if len(sh) == 3 and sh[1] > 0 and sh[2] > 0 and sh[1] < sh[2]:
            return "yolo"  # (1, 4 + C, N)
        return "yolox"     # (1, N, 5 + C)

    def _arac_maskesi(self, siniflar: np.ndarray, sinif_sayisi: int | None) -> np.ndarray:
        a = self.arac_siniflari
        if a == "otomatik":
            a = COCO_ARAC_SINIFLARI if sinif_sayisi == 80 else "hepsi"
        if a == "hepsi":
            return np.ones(len(siniflar), dtype=bool)
        return np.isin(siniflar.astype(np.int64), np.asarray(a, dtype=np.int64))

    def on_isle(self, g: np.ndarray):
        kucuk, r, kx, ky = kutulu_boyutla(g, self.gen, self.yuk, self.dolgu)
        if self.renk == "RGB":
            kucuk = kucuk[:, :, ::-1]
        x = np.ascontiguousarray(kucuk.transpose(2, 0, 1)[None])
        if not self.giris_uint8:
            x = (x.astype(np.float32) - self.ortalama) * self.olcek
        return x, r, kx, ky

    def _yolox_coz(self, c: np.ndarray) -> np.ndarray:
        """Ham YOLOX çıktısını giriş pikseline çevirir (ızgara + adım)."""
        if self._izgara is None or self._izgara[0].shape[0] != c.shape[0]:
            izg, adim = [], []
            for s in (8, 16, 32):
                hs, ws = self.yuk // s, self.gen // s
                yv, xv = np.meshgrid(np.arange(hs), np.arange(ws), indexing="ij")
                izg.append(np.stack([xv, yv], -1).reshape(-1, 2))
                adim.append(np.full((hs * ws, 1), s))
            self._izgara = (np.concatenate(izg).astype(np.float32), np.concatenate(adim).astype(np.float32))
        izg, adim = self._izgara
        if izg.shape[0] != c.shape[0]:
            raise ValueError(f"YOLOX çıktısı {c.shape[0]} satır, ızgara {izg.shape[0]}: girdi boyutu yanlış?")
        c = c.copy()
        c[:, :2] = (c[:, :2] + izg) * adim
        c[:, 2:4] = np.exp(c[:, 2:4]) * adim
        return c

    # ------------------------------------------------------------------ ana çağrı
    def __call__(self, g: np.ndarray) -> np.ndarray:
        x, r, kx, ky = self.on_isle(g)
        ciktilar = self.oturum.run(None, {self.giris_adi: x})
        kutular, puan, sinif, C, nms_gerek = self._son_isle(ciktilar)

        tut = (puan >= self.guven_esigi) & self._arac_maskesi(sinif, C)
        kutular, puan = kutular[tut], puan[tut]
        if nms_gerek and len(kutular):
            # tek sınıf: araç türü fark etmeksizin üst üste binen kutulardan biri kalır
            k = nms(kutular, puan, self.nms_iou)
            kutular, puan = kutular[k], puan[k]
        if len(puan) > self.max_tespit:
            k = np.argsort(-puan)[: self.max_tespit]
            kutular, puan = kutular[k], puan[k]

        # giriş pikselinden orijinal görüntü pikseline
        H, W = g.shape[:2]
        if isinstance(r, tuple):
            kutular = kutular / np.array([r[0], r[1], r[0], r[1]], dtype=np.float32)
        else:
            kutular = (kutular - np.array([kx, ky, kx, ky], dtype=np.float32)) / r
        kutular[:, [0, 2]] = kutular[:, [0, 2]].clip(0, W)
        kutular[:, [1, 3]] = kutular[:, [1, 3]].clip(0, H)
        gecerli = (kutular[:, 2] - kutular[:, 0] > 1) & (kutular[:, 3] - kutular[:, 1] > 1)
        kutular, puan = kutular[gecerli], puan[gecerli]
        return np.concatenate([kutular, puan[:, None], np.zeros((len(puan), 1), np.float32)], 1).astype(np.float32)

    def _son_isle(self, ciktilar):
        """Model çıktısını (kutular x1y1x2y2 giriş pikseli, puan, sınıf, sınıf_sayısı, nms_gerek) yapar."""
        if self.tur == "hazir":
            if len(ciktilar) >= 2:
                d = np.asarray(ciktilar[0]).reshape(-1, ciktilar[0].shape[-1])
                lab = np.asarray(ciktilar[1]).reshape(-1).astype(np.float32)
                if d.shape[1] == 6:
                    lab = d[:, 5]
                d = np.concatenate([d[:, :5], lab[:, None]], 1)
            else:
                d = np.asarray(ciktilar[0]).reshape(-1, ciktilar[0].shape[-1])
                if d.shape[1] == 5:
                    d = np.concatenate([d, np.zeros((len(d), 1), d.dtype)], 1)
            d = d.astype(np.float32)
            kutular = d[:, :4]
            if len(kutular) and kutular.max() <= 1.5:  # normalize edilmiş kutular
                kutular = kutular * np.array([self.gen, self.yuk, self.gen, self.yuk], np.float32)
            return kutular, d[:, 4], d[:, 5], None, False

        c = np.asarray(ciktilar[0], dtype=np.float32)
        if self.tur == "yolo":
            c = c.reshape(c.shape[-2], c.shape[-1]).T          # (N, 4 + C)
            skor = c[:, 4:]
            C = skor.shape[1]
            sinif = skor.argmax(1)
            puan = skor[np.arange(len(skor)), sinif]
        else:
            c = c.reshape(-1, c.shape[-1])                      # (N, 5 + C)
            if self.yolox_cozulmus is None:
                self.yolox_cozulmus = bool(np.abs(c[:, :2]).max() > 50)
            if not self.yolox_cozulmus:
                c = self._yolox_coz(c)
            skor = c[:, 5:] * c[:, 4:5]
            C = skor.shape[1]
            sinif = skor.argmax(1)
            puan = skor[np.arange(len(skor)), sinif]
        cx, cy, w, h = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        kutular = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        return kutular, puan, sinif.astype(np.float32), C, True

    def ozet(self) -> str:
        return (f"model={self.model_yolu.name} tur={self.tur} girdi={self.gen}x{self.yuk} "
                f"cihaz={self.cihaz} renk={self.renk}")
