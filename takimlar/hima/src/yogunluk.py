"""Trafik yoğunluğu: araç sayısı, akış hızı ve durum (AKICI / YOGUN / KILITLI).

Afet anında yollar kilitlenir. Amaç, her yolun durumunu ölçüp trafiği daha dengeli dağıtmaya
yardım etmek. Takipçinin izlerinden her kare için şunlar hesaplanır:

  arac_sayisi : karede görülen araç sayısı
  hiz         : araçların ortanca hızı, "araç boyu / saniye" cinsinden. Piksel yerine araç boyuna
                bölmek, kamera yüksekliği ve uzaklık farkını kabaca dengeler (uzaktaki araç küçük
                görünür, az piksel gider ama aynı hızdadır).
  doluluk     : araç kutularının kapladığı alan / görüntü alanı
  durum       : KILITLI  araç var ve neredeyse hiç hareket yok
                YOGUN    araçlar yavaş ya da yol çok dolu
                AKICI    diğer durumlar

Eşikler kaba başlangıç değerleridir; kendi videolarınızla ayarlayın.
"""

from __future__ import annotations

from collections import deque

import numpy as np

AKICI, YOGUN, KILITLI = "AKICI", "YOGUN", "KILITLI"


class YogunlukOlcer:
    def __init__(self, fps: float, pencere_sn: float = 1.0, kilitli_hiz: float = 0.15,
                 yogun_hiz: float = 0.6, yogun_doluluk: float = 0.30, min_arac: int = 3,
                 yumusatma_kare: int | None = None):
        self.fps = float(fps)
        self.pencere = max(1, int(round(pencere_sn * self.fps)))   # hız kaç kare geriye bakılarak ölçülür
        self.kilitli_hiz = kilitli_hiz
        self.yogun_hiz = yogun_hiz
        self.yogun_doluluk = yogun_doluluk
        self.min_arac = min_arac
        n = yumusatma_kare or max(1, int(round(2 * self.fps)))     # ~2 sn ortalama, durum titremesin
        self._hizlar = deque(maxlen=n)
        self._doluluk = deque(maxlen=n)

    def sifirla(self):
        self._hizlar.clear()
        self._doluluk.clear()

    def _iz_hizi(self, iz) -> float | None:
        g = iz.gecmis
        if len(g) < 2:
            return None
        son = g[-1]
        # pencere kadar önceki (ya da en eski) kayıt
        eski = g[0]
        for k in reversed(g[:-1]):
            if son[0] - k[0] >= self.pencere:
                eski = k
                break
        dt = (son[0] - eski[0]) / self.fps
        if dt <= 0:
            return None
        yol = np.hypot(son[1] - eski[1], son[2] - eski[2])
        boy = max((son[3] + eski[3]) / 2, 1.0)
        return yol / boy / dt

    def olc(self, izler, goruntu_gen: int, goruntu_yuk: int) -> dict:
        """izler: Takipci.gorunen_izler() çıktısı."""
        hizlar = [h for h in (self._iz_hizi(i) for i in izler) if h is not None]
        alan = sum(max(0.0, (k[2] - k[0])) * max(0.0, (k[3] - k[1])) for k in (i.son_kutu for i in izler))
        doluluk = min(1.0, alan / float(goruntu_gen * goruntu_yuk))
        hiz = float(np.median(hizlar)) if hizlar else float("nan")

        if hizlar:
            self._hizlar.append(hiz)
        self._doluluk.append(doluluk)
        ort_hiz = float(np.mean(self._hizlar)) if self._hizlar else float("nan")
        ort_dol = float(np.mean(self._doluluk))

        n = len(izler)
        if n >= self.min_arac and np.isfinite(ort_hiz) and ort_hiz < self.kilitli_hiz:
            durum = KILITLI
        elif n >= self.min_arac and ((np.isfinite(ort_hiz) and ort_hiz < self.yogun_hiz)
                                     or ort_dol > self.yogun_doluluk):
            durum = YOGUN
        else:
            durum = AKICI
        return {"arac_sayisi": n, "hiz": ort_hiz, "doluluk": ort_dol, "durum": durum}
