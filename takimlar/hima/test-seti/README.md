# Test seti

Bu klasör, takımımızın kendi çektiği videolardan hazırlanmış test setidir. Yarışmanın resmi biçimine uyar. Sadece **araç** sınıfı vardır.

## İçinde ne var

```
test-seti/
├── siniflar.txt        tek satır: arac   (araç = 0)
├── goruntuler/         500 resim (.jpg, 1920x1080)
├── etiketler/          500 etiket dosyası (.txt, resimle aynı adlı)
└── takip/
    ├── gt.txt          takip için doğru kutular (MOT biçimi)
    ├── labels.txt      takip dosyasındaki sınıf adı: arac
    └── kareler.txt     takip kare numarasının hangi resme karşılık geldiği
```

- **Etiket biçimi:** her satır bir araç: `0 x_merkez y_merkez genislik yukseklik` (0 ile 1 arası sayılar).
- **Toplam:** 500 resim, 6.975 araç kutusu, 334 farklı araç (takip numarası). Boş resim yok.
- **Araç ne sayıldı:** yol bölgesindeki (şeritteki) her otomobil, taksi, minibüs, otobüs ve kamyon. Trafikte durmuş araçlar da sayıldı (yoksa kilitli trafikte sayım sıfır çıkar).
- **Sayılmayanlar:** motosiklet ve bisiklet; otoparktaki ve yol kenarına park etmiş araçlar; yol bölgesi dışında kalan araçlar.
- **Yol bölgesi (ROI):** her klip için yolu kapsayan çokgenler [`../model/roi.json`](../model/roi.json) içindedir. Bir araç, kutusunun alt orta noktası (yere değdiği yer) çokgenin içindeyse sayılır. Modelin çıktısına da aynı bölge uygulanır, böylece puan ile demo aynı kuralı kullanır.

## Resimler nereden geldi

Takımımızın üst geçitten çektiği 3 videodan 35'er saniyelik parçalar:

| Parça | Video | Süre aralığı | Resim sayısı | Araç sayısı (farklı) |
|---|---|---|---|---|
| klip1 | IMG_0722 | 1:45 – 2:20 | 166 | 60 |
| klip2 | IMG_0720 | 0:45 – 1:20 | 167 | 27 |
| klip3 | IMG_0735 | 0:30 – 1:05 | 167 | 247 |

Videolar saniyede 30 karedir. Her parçadan **6 karede bir** resim alındı (saniyede 5 resim). Böylece her parçanın neredeyse tamamı (yaklaşık 33 saniye) kapsandı, art arda gelen resimler birbirinin kopyası olmadı, ama takip puanı ölçülebilecek kadar sık kaldı.

Resim adı: `klipN_KKKKKK.jpg`. `KKKKKK`, o parçanın kendi videosundaki kare numarasıdır (0'dan başlar). Örnek: `klip2_000600.jpg` = klip2 videosunun 600. karesi = 20. saniye.

Bu süre aralıkları modeli eğitmek için **asla kullanılmadı**.

## Etiketler nasıl yapıldı

Önce bir yapay zeka modeli kutuları kendiliğinden çizdi, sonra tüm kutular CVAT programında elle tek tek düzeltildi. Kopya (aynı araca iki kutu) kutular temizlendi. Sonra yukarıdaki kurala göre motosikletler (22 araç), park halindeki araçlar ve yol bölgesi dışındaki kutular silindi. Hem `etiketler/` hem `takip/gt.txt` aynı şekilde güncellendi. Silinen park araçları, ekranda bütün klip boyunca kıpırdamadan yol kenarında ya da otoparkta duranlardır.

## Takip dosyası (takip/gt.txt)

Yarışmanın takip için resmi bir biçimi yok, bu yüzden CVAT'ın "MOT 1.1" biçimini kullandık:

`kare_no, arac_no, sol, ust, genislik, yukseklik, 1, sinif, gorunurluk` (piksel cinsinden, sınıf 1 = arac)

- `kare_no`, resimlerin ada göre sıralandığındaki sırasıdır: 1–166 klip1, 167–333 klip2, 334–500 klip3. Tam liste `kareler.txt` içinde.
- Araç numaraları parçalar karışmasın diye ayrıldı: klip1 → 1–999, klip2 → 1001–1999, klip3 → 2001–2999.
- Takip kodu resimleri ada göre sıralı okumalı ve her parçanın başında takibi sıfırlamalı (`klip1_`, `klip2_`, `klip3_` değiştiğinde).

## Gizlilik

Depo herkese açık olduğu için resimlerde **plakalar** ve **yayaların yüzleri** bulanıklaştırıldı. Bulanıklaştırma sadece resimlere yapıldı; etiketler değişmedi. Plakalar otomatik bir plaka bulucu ile bulundu ve örnekler gözle kontrol edildi.

## Puan nasıl hesaplanıyor

Tespit için mAP@0.5 (ana puan), takip için MOTA ve IDF1. Doğru etiketler kendileriyle karşılaştırıldığında tüm puanlar 1.0 çıkıyor (kod doğru çalışıyor).
