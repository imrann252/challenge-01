"""T3 Gemstone Challenge - afet bölgesinde araç tespiti ve takibi için metrik hesaplama.

Tek sınıf (arac) ya da birden çok sınıfla çalışır; sınıflar siniflar.txt'den okunur.

Yalnızca numpy kullanır (kartta internetsiz çalışır). Python 3.10+.

Tespit metrikleri (yarışmanın resmi test-seti biçimi, YOLO etiketleri):
    mAP@0.5, mAP@0.5:0.95, sınıf başına AP, precision, recall, F1
    Hesap pycocotools ile aynı yöntemi izler (101 noktalı enterpolasyon).

Takip metrikleri (MOT biçimi, CVAT "MOT 1.1" dışa aktarımı):
    MOTA, IDF1, ID değişimi (IDSW), MOTP (ortalama IoU)
    Hesap py-motmetrics ile aynı yöntemi izler (IoU >= 0.5 eşleşme).

Kutu biçimleri:
    YOLO  : sinif x_merkez y_merkez genislik yukseklik [guven]   (0-1 arası, normalize)
    MOT   : kare, iz_no, x_sol, y_ust, genislik, yukseklik, guven, sinif, ...   (piksel)
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- ortak yardımcılar


def merkez_to_kose(kutular: np.ndarray) -> np.ndarray:
    """(xc, yc, w, h) -> (x1, y1, x2, y2)."""
    k = np.asarray(kutular, dtype=np.float64).reshape(-1, 4)
    return np.stack([k[:, 0] - k[:, 2] / 2, k[:, 1] - k[:, 3] / 2,
                     k[:, 0] + k[:, 2] / 2, k[:, 1] + k[:, 3] / 2], axis=1)


def sol_ust_to_kose(kutular: np.ndarray) -> np.ndarray:
    """(x, y, w, h) sol-üst köşe -> (x1, y1, x2, y2)."""
    k = np.asarray(kutular, dtype=np.float64).reshape(-1, 4)
    return np.stack([k[:, 0], k[:, 1], k[:, 0] + k[:, 2], k[:, 1] + k[:, 3]], axis=1)


def iou_matrisi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (N,4) ve b (M,4) köşe biçimli kutular arasındaki IoU matrisi (N, M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    birlesim = alan_a[:, None] + alan_b[None, :] - kesisim
    return np.where(birlesim > 0, kesisim / np.maximum(birlesim, 1e-12), 0.0)


def macar_eslestirme(maliyet: np.ndarray) -> list[tuple[int, int]]:
    """En düşük toplam maliyetli eşleştirme (Macar algoritması, scipy gerektirmez).

    Dikdörtgen matrisleri de kabul eder; (satir, sutun) çiftlerini döndürür.
    """
    maliyet = np.asarray(maliyet, dtype=np.float64)
    n_sat, n_sut = maliyet.shape
    if n_sat == 0 or n_sut == 0:
        return []
    n = max(n_sat, n_sut)
    c = np.zeros((n, n))
    c[:n_sat, :n_sut] = maliyet
    INF = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=np.int64)  # p[j]: sütun j'ye atanan satır (1 tabanlı)
    yol = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        enaz = np.full(n + 1, INF)
        kullanildi = np.zeros(n + 1, dtype=bool)
        while True:
            kullanildi[j0] = True
            i0 = p[j0]
            serbest = ~kullanildi[1:]
            cur = c[i0 - 1, :] - u[i0] - v[1:]
            guncelle = serbest & (cur < enaz[1:])
            enaz[1:][guncelle] = cur[guncelle]
            yol[1:][guncelle] = j0
            aday = np.where(serbest, enaz[1:], INF)
            j1 = int(np.argmin(aday)) + 1
            delta = aday[j1 - 1]
            kul = np.where(kullanildi)[0]
            u[p[kul]] += delta
            v[kul] -= delta
            enaz[1:][serbest] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = yol[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    sonuc = []
    for j in range(1, n + 1):
        i = p[j] - 1
        if i < n_sat and j - 1 < n_sut:
            sonuc.append((int(i), int(j - 1)))
    return sorted(sonuc)


# --------------------------------------------------------------------------- dosya okuma


def yolo_dosyasi_oku(yol: str | os.PathLike, guvenli: bool = False) -> np.ndarray:
    """YOLO etiket/tahmin dosyasını okur.

    Dönüş: (N, 6) dizi -> sinif, xc, yc, w, h, guven. Gerçek etiketlerde guven = 1.
    Dosya yoksa ya da boşsa (nesne yoksa) boş dizi döner.
    """
    satirlar = []
    yol = Path(yol)
    if yol.is_file():
        for satir in yol.read_text(encoding="utf-8").splitlines():
            parca = satir.split()
            if not parca:
                continue
            if len(parca) < 5:
                raise ValueError(f"{yol}: eksik sütunlu satır: {satir!r}")
            sayilar = [float(x) for x in parca[:6]]
            if len(sayilar) == 5 or not guvenli:
                sayilar = sayilar[:5] + [1.0]
            satirlar.append(sayilar)
    return np.array(satirlar, dtype=np.float64).reshape(-1, 6)


def yolo_klasoru_oku(klasor: str | os.PathLike, guvenli: bool = False) -> dict[str, np.ndarray]:
    """Klasördeki tüm .txt dosyalarını {dosya_adi_uzantisiz: dizi} olarak okur."""
    return {p.stem: yolo_dosyasi_oku(p, guvenli) for p in sorted(Path(klasor).glob("*.txt"))}


def siniflari_oku(yol: str | os.PathLike) -> list[str]:
    """siniflar.txt: her satırda bir sınıf adı; sıra = sınıf numarası (0'dan)."""
    return [s.strip() for s in Path(yol).read_text(encoding="utf-8").splitlines() if s.strip()]


def mot_dosyasi_oku(yol: str | os.PathLike, gercek_mi: bool = False,
                   sinif_esleme: dict[int, int] | None = None) -> np.ndarray:
    """MOT biçimli dosyayı okur (virgül ya da boşlukla ayrılmış).

    Sütunlar: kare, iz_no, x, y, w, h, [guven], [sinif], [gorunurluk]
    CVAT MOT 1.1 gt.txt dosyasında 7. sütun 'dikkate al' bayrağıdır; gercek_mi=True ise
    bu sütunu 0 olan satırlar atlanır.
    sinif_esleme verilirse dosyadaki sınıf numarası bizim numaramıza çevrilir; eşlemede
    olmayan sınıflar (ör. değerlendirmediğimiz bir etiket) atlanır.
    Dönüş: (N, 7) dizi -> kare, iz_no, x, y, w, h, sinif (sınıf yoksa -1).
    """
    satirlar = []
    for satir in Path(yol).read_text(encoding="utf-8").splitlines():
        parca = satir.replace(",", " ").split()
        if not parca:
            continue
        s = [float(x) for x in parca]
        if len(s) < 6:
            raise ValueError(f"{yol}: en az 6 sütun gerekli: {satir!r}")
        if gercek_mi and len(s) >= 7 and s[6] == 0:
            continue
        sinif = s[7] if len(s) >= 8 else -1.0
        if sinif_esleme is not None:
            if int(sinif) not in sinif_esleme:
                continue
            sinif = float(sinif_esleme[int(sinif)])
        satirlar.append(s[:6] + [sinif])
    return np.array(satirlar, dtype=np.float64).reshape(-1, 7)


# --------------------------------------------------------------------------- tespit (mAP)


class TespitDegerlendirici:
    """Görüntü görüntü gerçek etiket ve tahmin ekleyip sonunda mAP hesaplar.

    Kullanım:
        d = TespitDegerlendirici(sinif_sayisi=2)
        d.ekle(gercek, tahmin)      # her görüntü için; (N,6) dizi: sinif xc yc w h guven
        sonuc = d.hesapla()

    Koordinatlar normalize (0-1) ya da piksel olabilir; gerçek ve tahmin aynı ölçekte olsun.
    (IoU, x ve y'nin ayrı ayrı ölçeklenmesinden etkilenmez; bu yüzden normalize yeterli.)
    """

    IOU_ESIKLERI = np.linspace(0.5, 0.95, 10)
    RECALL_NOKTALARI = np.linspace(0.0, 1.0, 101)

    def __init__(self, sinif_sayisi: int, max_tespit: int | None = 100, guven_esigi: float = 0.25):
        self.sinif_sayisi = sinif_sayisi
        self.max_tespit = max_tespit  # pycocotools varsayılanı: görüntü ve sınıf başına 100
        self.guven_esigi = guven_esigi  # precision/recall/F1 için
        # [sinif][esik] -> (skorlar, dogru_mu) listeleri; sinif -> gerçek kutu sayısı
        self._skor = defaultdict(list)
        self._tp = defaultdict(list)
        self._gercek_sayisi = np.zeros(sinif_sayisi, dtype=np.int64)
        self.goruntu_sayisi = 0

    def ekle(self, gercek: np.ndarray, tahmin: np.ndarray) -> None:
        gercek = np.asarray(gercek, dtype=np.float64).reshape(-1, 6) if len(gercek) else np.zeros((0, 6))
        tahmin = np.asarray(tahmin, dtype=np.float64).reshape(-1, 6) if len(tahmin) else np.zeros((0, 6))
        self.goruntu_sayisi += 1
        for c in range(self.sinif_sayisi):
            g = gercek[gercek[:, 0] == c]
            t = tahmin[tahmin[:, 0] == c]
            self._gercek_sayisi[c] += len(g)
            if len(t) == 0:
                for k in range(len(self.IOU_ESIKLERI)):
                    self._skor[c, k].append(np.zeros(0))
                    self._tp[c, k].append(np.zeros(0, dtype=bool))
                continue
            sira = np.argsort(-t[:, 5], kind="mergesort")
            if self.max_tespit is not None:
                sira = sira[: self.max_tespit]
            t = t[sira]
            iou = iou_matrisi(merkez_to_kose(t[:, 1:5]), merkez_to_kose(g[:, 1:5]))
            for k, esik in enumerate(self.IOU_ESIKLERI):
                kullanildi = np.zeros(len(g), dtype=bool)
                dogru = np.zeros(len(t), dtype=bool)
                for i in range(len(t)):
                    en_iyi, m = min(esik, 1 - 1e-10), -1
                    for j in range(len(g)):
                        if kullanildi[j] or iou[i, j] < en_iyi:
                            continue
                        en_iyi, m = iou[i, j], j
                    if m >= 0:
                        kullanildi[m] = True
                        dogru[i] = True
                self._skor[c, k].append(t[:, 5])
                self._tp[c, k].append(dogru)

    def _ap(self, c: int, k: int) -> tuple[float, float, float]:
        """(AP, precision, recall) - precision/recall guven_esigi'nde."""
        n_gercek = self._gercek_sayisi[c]
        if n_gercek == 0:
            return float("nan"), float("nan"), float("nan")
        skor = np.concatenate(self._skor[c, k]) if self._skor[c, k] else np.zeros(0)
        dogru = np.concatenate(self._tp[c, k]) if self._tp[c, k] else np.zeros(0, dtype=bool)
        sira = np.argsort(-skor, kind="mergesort")
        skor, dogru = skor[sira], dogru[sira]
        tp = np.cumsum(dogru).astype(np.float64)
        fp = np.cumsum(~dogru).astype(np.float64)
        recall = tp / n_gercek
        precision = tp / (tp + fp + np.spacing(1))
        # precision'ı sağdan sola azalmayan yap
        p = precision.tolist()
        for i in range(len(p) - 1, 0, -1):
            if p[i] > p[i - 1]:
                p[i - 1] = p[i]
        idx = np.searchsorted(recall, self.RECALL_NOKTALARI, side="left")
        q = [p[i] if i < len(p) else 0.0 for i in idx]
        ap = float(np.mean(q))
        secili = skor >= self.guven_esigi
        n_tp = float(dogru[secili].sum())
        n_tahmin = float(secili.sum())
        prec = n_tp / n_tahmin if n_tahmin else 0.0
        rec = n_tp / n_gercek
        return ap, prec, rec

    def hesapla(self, sinif_adlari: list[str] | None = None) -> dict:
        ad = sinif_adlari or [str(c) for c in range(self.sinif_sayisi)]
        ap = np.full((self.sinif_sayisi, len(self.IOU_ESIKLERI)), np.nan)
        prec = np.full(self.sinif_sayisi, np.nan)
        rec = np.full(self.sinif_sayisi, np.nan)
        for c in range(self.sinif_sayisi):
            for k in range(len(self.IOU_ESIKLERI)):
                a, p, r = self._ap(c, k)
                ap[c, k] = a
                if k == 0:
                    prec[c], rec[c] = p, r
        gecerli = self._gercek_sayisi > 0
        sonuc = {
            "mAP@0.5": _ort(ap[gecerli, 0]),
            "mAP@0.5:0.95": _ort(ap[gecerli].ravel()),
            "precision": _ort(prec[gecerli]),
            "recall": _ort(rec[gecerli]),
        }
        p, r = sonuc["precision"], sonuc["recall"]
        sonuc["f1"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        for c in range(self.sinif_sayisi):
            if gecerli[c]:
                sonuc[f"AP@0.5_{ad[c]}"] = float(ap[c, 0])
        sonuc["goruntu_sayisi"] = self.goruntu_sayisi
        sonuc["gercek_kutu_sayisi"] = int(self._gercek_sayisi.sum())
        return sonuc


def _ort(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean(x)) if x.size else 0.0


def tespit_klasorlerini_degerlendir(etiket_klasoru, tahmin_klasoru, sinif_sayisi: int,
                                    sinif_adlari=None, **ayarlar) -> dict:
    """test-seti/etiketler/ ile tahmin klasörünü karşılaştırır.

    Her etiket dosyası için aynı adlı tahmin dosyası aranır; yoksa 'hiç tespit yok' sayılır.
    """
    d = TespitDegerlendirici(sinif_sayisi, **ayarlar)
    tahmin_klasoru = Path(tahmin_klasoru)
    for etiket in sorted(Path(etiket_klasoru).glob("*.txt")):
        gercek = yolo_dosyasi_oku(etiket)
        if len(gercek) and (gercek[:, 0].max() >= sinif_sayisi or gercek[:, 0].min() < 0):
            raise ValueError(
                f"{etiket}: sınıf numarası {int(gercek[:, 0].max())} var ama siniflar.txt'de "
                f"{sinif_sayisi} sınıf var (numaralar 0'dan başlar). CVAT görevindeki etiketler "
                f"siniflar.txt ile aynı olmalı.")
        d.ekle(gercek, yolo_dosyasi_oku(tahmin_klasoru / etiket.name, guvenli=True))
    return d.hesapla(sinif_adlari)


# --------------------------------------------------------------------------- takip (MOTA, IDF1)


def _kare_kare(veri: np.ndarray) -> dict[int, np.ndarray]:
    sozluk = defaultdict(lambda: np.zeros((0, 7)))
    for kare in np.unique(veri[:, 0]).astype(int):
        sozluk[kare] = veri[veri[:, 0] == kare]
    return sozluk


def _takip_sayaclari(gercek: np.ndarray, tahmin: np.ndarray, iou_esigi: float) -> dict:
    """Tek sınıf için CLEAR-MOT ve ID sayaçları (py-motmetrics yöntemi)."""
    g_kare, t_kare = _kare_kare(gercek), _kare_kare(tahmin)
    kareler = sorted(set(g_kare) | set(t_kare))
    son_eslesme: dict[int, int] = {}  # gerçek iz -> tahmin iz
    tp = fp = fn = idsw = 0
    iou_toplam = 0.0
    # IDF1 için: (gerçek iz, tahmin iz) -> birlikte eşleşebildikleri kare sayısı
    ortak = defaultdict(int)
    for kare in kareler:
        g, t = g_kare[kare], t_kare[kare]
        g_id, t_id = g[:, 1].astype(int), t[:, 1].astype(int)
        iou = iou_matrisi(sol_ust_to_kose(g[:, 2:6]), sol_ust_to_kose(t[:, 2:6]))
        gecerli = iou >= iou_esigi
        # IDF1 sayacı (her kare bağımsız)
        for i, j in zip(*np.nonzero(gecerli)):
            ortak[g_id[i], t_id[j]] += 1
        # 1) önceki eşleşmeler hâlâ geçerliyse koru
        g_bos = np.ones(len(g), dtype=bool)
        t_bos = np.ones(len(t), dtype=bool)
        t_konum = {tid: j for j, tid in enumerate(t_id)}
        eslesmeler = []
        for i, gid in enumerate(g_id):
            if gid in son_eslesme and son_eslesme[gid] in t_konum:
                j = t_konum[son_eslesme[gid]]
                if gecerli[i, j] and t_bos[j]:
                    g_bos[i] = t_bos[j] = False
                    eslesmeler.append((i, j))
        # 2) kalanlar için en iyi eşleştirme
        gi, tj = np.nonzero(g_bos)[0], np.nonzero(t_bos)[0]
        if len(gi) and len(tj):
            alt = gecerli[np.ix_(gi, tj)]
            maliyet = np.where(alt, 1 - iou[np.ix_(gi, tj)], 1e6)
            for a, b in macar_eslestirme(maliyet):
                if alt[a, b]:
                    i, j = gi[a], tj[b]
                    if g_id[i] in son_eslesme and son_eslesme[g_id[i]] != t_id[j]:
                        idsw += 1
                    son_eslesme[g_id[i]] = t_id[j]
                    g_bos[i] = t_bos[j] = False
                    eslesmeler.append((i, j))
        tp += len(eslesmeler)
        iou_toplam += sum(iou[i, j] for i, j in eslesmeler)
        fn += int(g_bos.sum())
        fp += int(t_bos.sum())
    # IDF1: gerçek ve tahmin izlerini bir kez, toplam ortak kare en çok olacak şekilde eşle
    g_izler = sorted(set(gercek[:, 1].astype(int)))
    t_izler = sorted(set(tahmin[:, 1].astype(int)))
    idtp = 0
    if g_izler and t_izler:
        gk = {v: i for i, v in enumerate(g_izler)}
        tk = {v: i for i, v in enumerate(t_izler)}
        m = np.zeros((len(g_izler), len(t_izler)))
        for (a, b), n in ortak.items():
            m[gk[a], tk[b]] = n
        idtp = int(sum(m[i, j] for i, j in macar_eslestirme(-m)))
    return {"tp": tp, "fp": fp, "fn": fn, "idsw": idsw, "iou_toplam": iou_toplam,
            "gercek": len(gercek), "tahmin": len(tahmin), "idtp": idtp,
            "gercek_iz": len(g_izler), "tahmin_iz": len(t_izler)}


def takip_degerlendir(gercek: np.ndarray, tahmin: np.ndarray, iou_esigi: float = 0.5,
                      sinif_ayir: bool = False) -> dict:
    """MOT biçimli (N,7) diziler için MOTA, IDF1 vb. hesaplar.

    sinif_ayir=True: her sınıf ayrı eşleştirilir (ör. bir kamyon izi bir otomobil iziyle
    eşleşemez), sayaçlar sonra toplanır. Gerçek ve tahmindeki sınıf numaraları aynı olmalı.
    """
    if sinif_ayir:
        siniflar = sorted(set(gercek[:, 6].astype(int)) | set(tahmin[:, 6].astype(int)))
        parcalar = [_takip_sayaclari(gercek[gercek[:, 6] == c], tahmin[tahmin[:, 6] == c], iou_esigi)
                    for c in siniflar]
    else:
        parcalar = [_takip_sayaclari(gercek, tahmin, iou_esigi)]
    s = {k: sum(p[k] for p in parcalar) for k in parcalar[0]} if parcalar else {}
    n_g = s.get("gercek", 0)
    n_t = s.get("tahmin", 0)
    idtp = s.get("idtp", 0)
    return {
        "MOTA": 1 - (s["fn"] + s["fp"] + s["idsw"]) / n_g if n_g else 0.0,
        "IDF1": 2 * idtp / (n_g + n_t) if (n_g + n_t) else 0.0,
        "MOTP_iou": s["iou_toplam"] / s["tp"] if s.get("tp") else 0.0,
        "IDSW": int(s.get("idsw", 0)),
        "FP": int(s.get("fp", 0)),
        "FN": int(s.get("fn", 0)),
        "IDP": idtp / n_t if n_t else 0.0,
        "IDR": idtp / n_g if n_g else 0.0,
        "gercek_iz_sayisi": int(s.get("gercek_iz", 0)),
        "tahmin_iz_sayisi": int(s.get("tahmin_iz", 0)),
    }


def cvat_sinif_eslemesi(sinif_adlari: list[str], etiket_dosyasi=None) -> dict[int, int]:
    """CVAT MOT 1.1 sınıf numaralarını siniflar.txt sırasına çevirir.

    CVAT, labels.txt'deki sıraya göre sınıfları 1'den numaralar. labels.txt verilirse
    adlara göre eşlenir (siniflar.txt'de olmayan etiketler, ör. insan, atlanır).
    Verilmezse CVAT görevindeki etiketlerin siniflar.txt ile aynı sırada olduğu varsayılır.
    """
    if etiket_dosyasi is not None and Path(etiket_dosyasi).is_file():
        cvat = [x.strip() for x in Path(etiket_dosyasi).read_text(encoding="utf-8").splitlines() if x.strip()]
        return {i + 1: sinif_adlari.index(ad) for i, ad in enumerate(cvat) if ad in sinif_adlari}
    return {i + 1: i for i in range(len(sinif_adlari))}


def takip_dosyalarini_degerlendir(gercek_yol, tahmin_yol, sinif_adlari: list[str] | None = None,
                                  gercek_etiket_dosyasi=None, **ayarlar) -> dict:
    """CVAT MOT 1.1 gt.txt ile takipçinin MOT çıktısını karşılaştırır.

    gercek_etiket_dosyasi verilmezse gt.txt'nin yanındaki labels.txt aranır.
    """
    esleme = None
    if sinif_adlari:
        if gercek_etiket_dosyasi is None:
            gercek_etiket_dosyasi = Path(gercek_yol).with_name("labels.txt")
        esleme = cvat_sinif_eslemesi(sinif_adlari, gercek_etiket_dosyasi)
    gercek = mot_dosyasi_oku(gercek_yol, gercek_mi=True, sinif_esleme=esleme)
    tahmin = mot_dosyasi_oku(tahmin_yol)
    if sinif_adlari:
        tahmin = tahmin[(tahmin[:, 6] >= 0) & (tahmin[:, 6] < len(sinif_adlari))]
    return takip_degerlendir(gercek, tahmin, **ayarlar)


# --------------------------------------------------------------------------- çıkarım kodu için


def yolo_tahmin_yaz(yol, kutular, goruntu_genislik: int, goruntu_yukseklik: int) -> None:
    """Modelin piksel kutularını YOLO tahmin dosyasına yazar.

    kutular: [(sinif, x1, y1, x2, y2, guven), ...] piksel cinsinden.
    """
    W, H = float(goruntu_genislik), float(goruntu_yukseklik)
    satirlar = []
    for sinif, x1, y1, x2, y2, guven in kutular:
        satirlar.append(f"{int(sinif)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                        f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f} {float(guven):.5f}")
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    Path(yol).write_text("\n".join(satirlar) + ("\n" if satirlar else ""), encoding="utf-8")


def mot_satiri(kare: int, iz_no: int, x1: float, y1: float, x2: float, y2: float,
               guven: float, sinif: int) -> str:
    """Takipçinin bir kutusunu MOT tahmin satırına çevirir (kare numarası 1'den başlar)."""
    return f"{kare},{iz_no},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{guven:.4f},{sinif},-1"
