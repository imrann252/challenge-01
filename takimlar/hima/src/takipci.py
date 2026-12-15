"""Araç takipçisi (ByteTrack yöntemine benzer, yalnızca numpy).

Her araca bir numara (iz_no) verir ve araç kareden kareye ilerledikçe aynı numarayı korur.

Adımlar (her karede):
  1. Önceki izlerin yeni konumu Kalman filtresiyle tahmin edilir (sabit hız varsayımı).
  2. Yüksek güvenli tespitler izlerle eşleştirilir (IoU + merkez uzaklığı, Macar algoritması).
  3. Eşleşmeyen izler, düşük güvenli tespitlerle bir kez daha denenir (ByteTrack'in fikri:
     kısmen kapanmış araçlar düşük puan alır ama yine de aynı araçtır).
  4. Kalan yüksek güvenli tespitlerden yeni iz açılır; uzun süre görünmeyen iz silinir.

Seyrek kare (ör. test setindeki gibi saniyede 5 kare) için yalnızca IoU yetmeyebilir: hızlı
araç iki kare arasında kendi boyu kadar yer değiştirebilir. Bu yüzden IoU sıfırsa da yakın
merkezli kutulara izin verilir (merkez_esigi, kutu boyutuna göre).
"""

from __future__ import annotations

import numpy as np

from metrikler import iou_matrisi, macar_eslestirme


def takip_ayarlari(model_yolu, parcali: bool = False) -> dict:
    """model/model.json içindeki "takip" ayarları (eşikler modelin puanlarına göre değişir).

    parcali=True ise "takip_parcali" (varsa) "takip"in üzerine yazılır: parçalı çıkarım daha çok
    kutu bulur, yeni iz açmak için daha yüksek güven istemek yanlış izleri azaltır."""
    import json
    from pathlib import Path

    p = Path(model_yolu)
    p = (p if p.is_dir() else p.parent) / "model.json"
    if not p.is_file():
        return {}
    veri = json.loads(p.read_text(encoding="utf-8"))
    ayar = dict(veri.get("takip", {}))
    if parcali:
        ayar.update(veri.get("takip_parcali", {}))
    return ayar


class _Kalman:
    """Durum: [cx, cy, en_boy_orani, yukseklik, vx, vy, va, vh]  (ByteTrack/DeepSORT'taki gibi)."""

    _ag_konum = 1.0 / 20
    _ag_hiz = 1.0 / 160

    def __init__(self):
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def baslat(self, z):
        x = np.r_[z, np.zeros(4)]
        h = z[3]
        s = [2 * self._ag_konum * h, 2 * self._ag_konum * h, 1e-2, 2 * self._ag_konum * h,
             10 * self._ag_hiz * h, 10 * self._ag_hiz * h, 1e-5, 10 * self._ag_hiz * h]
        return x, np.diag(np.square(s))

    def tahmin(self, x, P):
        h = x[3]
        s = [self._ag_konum * h, self._ag_konum * h, 1e-2, self._ag_konum * h,
             self._ag_hiz * h, self._ag_hiz * h, 1e-5, self._ag_hiz * h]
        return self.F @ x, self.F @ P @ self.F.T + np.diag(np.square(s))

    def guncelle(self, x, P, z):
        h = x[3]
        R = np.diag(np.square([self._ag_konum * h, self._ag_konum * h, 1e-1, self._ag_konum * h]))
        S = self.H @ P @ self.H.T + R
        K = P @ self.H.T @ np.linalg.inv(S)
        x = x + K @ (z - self.H @ x)
        P = (np.eye(8) - K @ self.H) @ P
        return x, P


def _kose_to_z(k):
    w, h = k[2] - k[0], k[3] - k[1]
    return np.array([k[0] + w / 2, k[1] + h / 2, w / max(h, 1e-6), h], dtype=np.float64)


def _z_to_kose(x):
    cx, cy, a, h = x[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class Iz:
    def __init__(self, kutu, puan, kf: _Kalman, kare: int):
        self.kf = kf
        self.x, self.P = kf.baslat(_kose_to_z(kutu))
        self.puan = float(puan)
        self.son_kutu = np.asarray(kutu, dtype=np.float64)  # son eşleşen tespit (çıktıda bu kullanılır)
        self.no = 0               # onaylanınca verilir
        self.vurus = 1            # kaç karede eşleşti
        self.kayip = 0            # kaç karedir görülmedi
        self.son_kare = kare
        self.gecmis: list[tuple[int, float, float, float]] = [(kare, *self._merkez_boy(kutu))]

    @staticmethod
    def _merkez_boy(k):
        return (k[0] + k[2]) / 2, (k[1] + k[3]) / 2, k[3] - k[1]

    @property
    def kutu(self):
        return _z_to_kose(self.x)

    def tahmin(self):
        if self.kayip > 0:
            self.x[7] = 0.0  # görünmeyen izin boyu büyümesin
        self.x, self.P = self.kf.tahmin(self.x, self.P)

    def guncelle(self, kutu, puan, kare):
        self.x, self.P = self.kf.guncelle(self.x, self.P, _kose_to_z(kutu))
        self.son_kutu = np.asarray(kutu, dtype=np.float64)
        self.puan = float(puan)
        self.vurus += 1
        self.kayip = 0
        self.son_kare = kare
        self.gecmis.append((kare, *self._merkez_boy(kutu)))
        if len(self.gecmis) > 60:
            del self.gecmis[0]

def _sinirli_macar(maliyet: np.ndarray, esik: float) -> list[tuple[int, int]]:
    """Macar eşleştirmesi, ama yalnızca birbirine yakın (maliyet <= esik) iz/tespit grupları ayrı ayrı çözülür.

    Aynı sonuçları verir, çünkü esik üstü çiftler zaten kullanılmıyor; ama O(n^3) iş küçük gruplara bölündüğü için
    kalabalık karelerde (onlarca iz, yüzlerce tespit) çok daha hızlıdır.
    """
    n_sat, n_sut = maliyet.shape
    uygun = maliyet <= esik
    if not uygun.any():
        return []
    ebeveyn = list(range(n_sat + n_sut))

    def bul(a: int) -> int:
        while ebeveyn[a] != a:
            ebeveyn[a] = ebeveyn[ebeveyn[a]]
            a = ebeveyn[a]
        return a

    for i, j in zip(*np.nonzero(uygun)):
        ri, rj = bul(int(i)), bul(n_sat + int(j))
        if ri != rj:
            ebeveyn[ri] = rj
    gruplar: dict[int, tuple[list[int], list[int]]] = {}
    for i in np.flatnonzero(uygun.any(axis=1)):
        gruplar.setdefault(bul(int(i)), ([], []))[0].append(int(i))
    for j in np.flatnonzero(uygun.any(axis=0)):
        gruplar[bul(n_sat + int(j))][1].append(int(j))
    sonuc: list[tuple[int, int]] = []
    for sat, sut in gruplar.values():
        for a, b in macar_eslestirme(maliyet[np.ix_(sat, sut)]):
            sonuc.append((sat[a], sut[b]))
    return sonuc


def _eslestir(maliyet: np.ndarray, esik: float) -> list[tuple[int, int]]:
    """Mümkünse scipy'nin C ile yazılmış çözücüsü; yoksa gruplara bölünmüş Macar algoritması."""
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:  # scipy kurulu değil
        return _sinirli_macar(maliyet, esik)
    satir, sutun = linear_sum_assignment(maliyet)
    return list(zip(satir.tolist(), sutun.tolist()))

class Takipci:
    """Kullanım:  t = Takipci();  her kare için  izler = t.guncelle(tespitler)

    tespitler: (N, >=5) dizi [x1, y1, x2, y2, guven, ...]
    döndürür : bu karede görülen onaylı izler, [(iz_no, x1, y1, x2, y2, guven), ...]
    """

    def __init__(self, yuksek_esik: float = 0.5, dusuk_esik: float = 0.1, yeni_iz_esigi: float = 0.6,
                 eslesme_esigi: float = 0.9, ikinci_esik: float = 0.5, kayip_tampon: int = 30,
                 onay_vurus: int = 2, merkez_esigi: float = 1.0):
        self.yuksek_esik = yuksek_esik
        self.dusuk_esik = dusuk_esik
        self.yeni_iz_esigi = yeni_iz_esigi
        self.eslesme_esigi = eslesme_esigi      # maliyet sınırı (1 - IoU), ilk tur
        self.ikinci_esik = ikinci_esik          # maliyet sınırı, düşük güvenli tur
        self.kayip_tampon = kayip_tampon        # bu kadar kare görünmeyen iz silinir
        self.onay_vurus = onay_vurus            # izin numara alması için gereken eşleşme
        self.merkez_esigi = merkez_esigi        # IoU=0 iken izin verilen merkez uzaklığı / kutu boyu
        self.kf = _Kalman()
        self.sifirla()

    def sifirla(self):
        """Yeni video/klip başında çağrılır: tüm izler silinir (numaralar artmaya devam eder)."""
        self.izler: list[Iz] = []
        self.kare = 0
        if not hasattr(self, "_sonraki_no"):
            self._sonraki_no = 1

    def _maliyet(self, izler, kutular):
        if not izler or len(kutular) == 0:
            return np.zeros((len(izler), len(kutular)))
        ik = np.array([i.kutu for i in izler])
        iou = iou_matrisi(ik, kutular)
        maliyet = 1.0 - iou
        # IoU olmayan ama merkezi yakın olan çiftler (seyrek kare, hızlı araç)
        ic = (ik[:, :2] + ik[:, 2:]) / 2
        tc = (kutular[:, :2] + kutular[:, 2:4]) / 2
        boy = np.sqrt(np.clip((ik[:, 2] - ik[:, 0]) * (ik[:, 3] - ik[:, 1]), 1, None))[:, None]
        tboy = np.sqrt(np.clip((kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1]), 1, None))[None]
        d = np.linalg.norm(ic[:, None] - tc[None], axis=2) / boy
        oran = np.maximum(boy / tboy, tboy / boy)
        yakin = (d < self.merkez_esigi) & (oran < 2.0)
        maliyet = np.where((iou < 0.1) & yakin, np.minimum(maliyet, 0.75 + 0.2 * d / max(self.merkez_esigi, 1e-6)), maliyet)
        return maliyet

    def _esle(self, izler, kutular, esik):
        m = self._maliyet(izler, kutular)
        if m.size == 0:
            return [], list(range(len(izler))), list(range(len(kutular)))
        ciftler = [(i, j) for i, j in _eslestir(m, esik) if m[i, j] <= esik]
        ei = {i for i, _ in ciftler}
        ej = {j for _, j in ciftler}
        return ciftler, [i for i in range(len(izler)) if i not in ei], [j for j in range(len(kutular)) if j not in ej]

    def guncelle(self, tespitler: np.ndarray):
        self.kare += 1
        t = np.asarray(tespitler, dtype=np.float64)
        if t.size == 0:
            t = np.zeros((0, 5))
        yuksek = t[t[:, 4] >= self.yuksek_esik]
        dusuk = t[(t[:, 4] >= self.dusuk_esik) & (t[:, 4] < self.yuksek_esik)]

        for iz in self.izler:
            iz.tahmin()

        # 1. tur: tüm izler x yüksek güvenli tespitler
        ciftler, kalan_iz, kalan_tespit = self._esle(self.izler, yuksek[:, :4], self.eslesme_esigi)
        for i, j in ciftler:
            self.izler[i].guncelle(yuksek[j, :4], yuksek[j, 4], self.kare)

        # 2. tur: kalan izler x düşük güvenli tespitler
        kalan = [self.izler[i] for i in kalan_iz]
        ciftler2, kalan_iz2, _ = self._esle(kalan, dusuk[:, :4], self.ikinci_esik)
        for i, j in ciftler2:
            kalan[i].guncelle(dusuk[j, :4], dusuk[j, 4], self.kare)
        for i in kalan_iz2:
            kalan[i].kayip += 1

        # yeni izler
        for j in kalan_tespit:
            if yuksek[j, 4] >= self.yeni_iz_esigi:
                self.izler.append(Iz(yuksek[j, :4], yuksek[j, 4], self.kf, self.kare))

        # onay, silme
        sonuc = []
        canli = []
        for iz in self.izler:
            ilk_kare = self.kare == 1  # klibin ilk karesinde beklemeden numara ver
            if iz.no == 0 and iz.kayip == 0 and (iz.vurus >= self.onay_vurus or ilk_kare):
                iz.no = self._sonraki_no
                self._sonraki_no += 1
            if iz.no == 0 and iz.kayip > 0:
                continue  # onaylanmadan kaybolan iz (büyük olasılıkla yanlış tespit)
            if iz.kayip > self.kayip_tampon:
                continue
            canli.append(iz)
            if iz.no and iz.kayip == 0:
                sonuc.append((iz.no, *iz.son_kutu, iz.puan))
        self.izler = canli
        return sonuc

    def gorunen_izler(self) -> list[Iz]:
        """Bu karede görülen onaylı iz nesneleri (yoğunluk hesabı için)."""
        return [i for i in self.izler if i.no and i.kayip == 0]
