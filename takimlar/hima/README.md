<!--
README şablonu. Köşeli parantezli alanları doldurun ve bu açıklamayı silin.
README Türkçe yazılır (şartname md. 3: yarışmanın resmî dili Türkçedir).

Aşağıdaki başlıklar, şartnamenin repoda belirtilmesini istediği bilgileri kapsar: kurulum ve çalıştırma adımları,
başarım metriği ve gerekçesi, veri setinin niteliği, hızlandırıcıda ve CPU'da çalışan kısımlar, kullanılan üçüncü
taraf model, veri seti ve kütüphanelerin lisansları. Jüri Heyeti'nin aradığı bilgiyi her repoda aynı yerde
bulabilmesi için başlıkları silmeyin.

Repoda ad soyad gibi kişiyi tanımlayabilecek bilgi bulunmamalıdır (şartname md. 8).

Bu klasörü takimlar/<takim-adi>/ olarak kopyalayın. Klasör yapısı:
  README.md          bu dosya
  LICENSE            referans repodaki lisans; lisans türünü değiştirmeyin
  degerlendir.sh     modeli test-seti/ ile çalıştırıp sonuc.json yazan betik (olcum/README.md)
  kurulum.sh         isteğe bağlı: requirements.txt ve apt.txt dışındaki kurulum adımları (ör. model derleme)
  src/               kart üzerinde çalışan uygulama ve çıkarım kodu
  model/             model dosyaları (repo dışında barındırılacaksa HuggingFace/Kaggle bağlantıları indir.txt'de)
  training/          eğitim, ince ayar ve dönüştürme betikleri
  test-seti/         Jüri Heyeti'nin modeli test etmesi için gereken test verisi
  requirements.txt   Python bağımlılıkları, sürümleriyle
  apt.txt            varsa sistem paketleri, sürümleriyle
  docs/              düzenek fotoğrafları, şemalar
-->

# [Proje adı]

[Bir cümlelik özet.]

## Problem ve kullanım senaryosu

Afet anında (deprem, sel vb.) yollar kilitlenir; ambulans ve yardım araçları ilerleyemez. Sistemimiz yüksekten
(İHA ya da üst geçit) bakan bir kameradan araçları bulur, her araca bir numara verip takip eder ve her yol için
trafik durumunu ölçer: araç sayısı, akış hızı ve durum (AKICI / YOGUN / KILITLI). Bu bilgiyle trafik daha dengeli
dağıtılabilir. Afet bölgesinde internet ve elektrik güvenilir olmadığı için tüm hesap kart üzerinde, internetsiz yapılır.

## Donanım düzeneği

[Kullanılan kamera, mikrofon ya da sensör, model adı, bağlantı şekli (MIPI CSI, USB, I2C, kart üstü sensör vb.).]

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek Python paketi gerekmez (numpy, opencv, onnxruntime referans ortamda hazır).
# kurulum.sh, repodaki model paketini (ONNX + TIDL artifacts + param.yaml) model/ içine açar:
cd takimlar/hima
bash kurulum.sh

# Uygulamayı çalıştırma (USB kamera; video dosyası ya da görüntü klasörü de verilebilir)
python3 src/canli.py --kaynak /dev/video2 --goster
python3 src/canli.py --kaynak video.mp4 --cikis sonuc.mp4

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim hima
```

Kodun ayrıntıları: [src/README.md](src/README.md).

Yalnızca yol bölgesindeki (ROI) araçlar sayılır. Bölgeler [model/roi.json](model/roi.json) içindedir; kamera için
`canli` bölgesi kamera yerine konunca `python3 src/roi_ciz.py --kaynak /dev/video2` ile fareyle çizilir.

USB kamera (Logitech Brio 100) kartta `/dev/video2` olarak görünür, 640×480 kullanılır. Referans imajda UVC
sürücüsü yok; kamera için kartta bir kez `sudo apt install kernel-module-uvcvideo-6.12.24-ti` kurulmalı. Bu paket
`apt.txt`'ye yazılmadı: jüri değerlendirmesi kamerasız, test-seti/ ile yapılır ve paket gerekmez.

## Model

- **Mimari:** YOLOX-nano-lite (TI'nin kart için uyarladığı YOLOX sürümü), giriş 416×416, tek sınıf `arac`. NMS modelin içindedir, çıktı `dets` (en çok 200 kutu). Kod YOLO (ultralytics) ONNX çıktılarını da destekler.
- **Model biçimi:** ONNX (onnxruntime; kartta TIDL hızlandırıcısı)
- **Model dosyaları:** [model/20261212-040549_yolox_nano_lite_onnxrt_AM67A.tar.gz](model/20261212-040549_yolox_nano_lite_onnxrt_AM67A.tar.gz) (SHA256 `5c9107f2…8c30`), ayarlar [model/model.json](model/model.json)
- **Görev türü:** nesne tespiti (tek sınıf: `arac`) + çoklu nesne takibi + trafik yoğunluğu
- **Başarım metriği ve gerekçesi:** Ana metrik mAP@0.5: yoğunluk ve akış hesabının temeli araçların doğru bulunmasıdır; yüksekten çekilen görüntüde araçlar küçük olduğundan 0.5 IoU eşiği uygun bir sıkılıktır. Takip için MOTA ve IDF1, sayım için kare başına araç sayısı hatası (`arac_sayim_mae`) da `sonuc.json`'a yazılır.
- **Eğitim verisi:** VisDrone2019-DET (7.019 görüntü, İHA'dan çekilmiş). car, van, truck, bus sınıfları tek `arac` sınıfında birleştirildi. VisDrone akademik/ticari olmayan kullanım koşullarıyla yayımlanır.
- **Test verisi:** Takımın üst geçitten çektiği 3 videodan 500 görüntü, 6.975 elle düzeltilmiş araç kutusu, 334 araç izi. Yalnızca yol bölgesindeki araçlar etiketli (motosiklet ve park halindeki araçlar hariç). Bu süre aralıkları eğitimde kullanılmadı. Plakalar ve yüzler bulanıklaştırıldı. Ayrıntılar: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** TI edgeai-modelmaker ile yolox_nano_lite (COCO ön eğitimli) 30 epoch ince ayar. Doğrulama kümesinde mAP@0.5 = 0.578.
- **Hızlandırıcıya derleme:** edgeai-modelmaker içindeki TIDL araçlarıyla AM67A için INT8 derlendi (16 karelik kalibrasyon). `model/artifacts/` varsa kod modeli TIDLExecutionProvider ile çalıştırır, yoksa CPU'da çalışır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Hızlandırıcıda: modelin evrişim katmanları. CPU'da: görüntü okuma, yeniden boyutlandırma, kutu çözme + NMS, takip (Kalman + Macar eşleştirme), yoğunluk hesabı ve çizim.
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları TI edgeai-tensorlab yolox_nano_lite (COCO), YOLOX'a (Megvii, Apache-2.0) dayanır.

## Sonuçlar

`test-seti/` üzerinde (500 görüntü). Doğruluk değerleri ONNX modeliyle CPU'da alındı. Kart üzerindeki hız, kartta
TIDL hızlandırıcısıyla ölçüldü (yalnız model, 100 tekrar ortalaması).

| | Değer |
|---|---|
| mAP@0.5 (ana metrik) | 0.586 |
| mAP@0.5:0.95 | 0.304 |
| Precision / recall (güven ≥ 0.25) | 0.61 / 0.60 |
| MOTA / IDF1 (takip) | 0.36 / 0.53 |
| Araç sayma hatası (kare başına, ort.) | 5.9 |
| Parçalı çıkarımla (`PARCALI=1`): mAP@0.5 / MOTA / IDF1 | 0.643 / 0.32 / 0.55 |
| Kartta model süresi, TIDL (ölçüldü) | ~9.7 ms (~103 FPS) |
| Kartta model süresi, yalnız CPU (ölçüldü) | ~321 ms (~3.1 FPS) |
| Uçtan uca gecikme ort. / p95, geliştirme bilgisayarı CPU | 14.1 / 24.8 ms |

TIDL hızlandırıcısı modeli kartın CPU'suna göre yaklaşık 33 kat hızlandırıyor (321 ms → 9.7 ms; 271 düğümün tamamı hızlandırıcıda). Model INT8'e çevrildiği için doğruluk ONNX/CPU sonucundan biraz farklı olabilir; kartta `degerlendir.sh` ile ölçülecek.

## Demo videosu

[YouTube bağlantısı (liste dışı ya da herkese açık); aynı bağlantı başvuru formunda da paylaşılır. 30–90 saniye uzunluğunda, kesintisiz ve kurgusuz canlı çalışma çekimi olmalıdır. Kart, düzenek ve modelin gerçek bir ortamda gerçek zamanlı çalışması anlaşılır biçimde gösterilmeli; test verisi olarak sunulan içeriğin modelin başarımında avantaj yaratmadığı gösterilmelidir. Anlatım ya da altyazı eklenebilir.]

## Bu yarışmadaki katkı

[Proje önceki bir çalışmadan (TEKNOFEST vb.) türetildiyse: önceki çalışma neydi ve bu yarışma süresinde ne yapıldı (O1'e taşıma, hızlandırıcıya uyarlama, yeni model vb.). Yeni bir projeyse "Proje bu yarışma için geliştirilmiştir." yazın.]

## Kullanılan yapay zekâ araçları

Claude (Anthropic): çıkarım, takip, yoğunluk ve metrik kodunun yazımında, test seti etiketlerinin ön etiketlenmesinde ve plaka bulanıklaştırmada yardımcı olarak kullanıldı.

## Takım ve lisans

- **Takım:** [takım adı]
- **Takım Kaptanı:** [GitHub kullanıcı adı]
- **Üyeler:** [GitHub kullanıcı adları]
- **Danışman:** [var / yok; lise takımları için zorunludur]
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** YOLOX (Megvii, Apache-2.0); TI edgeai-tensorlab / edgeai-modelmaker; VisDrone2019-DET; onnxruntime (MIT); NumPy (BSD-3); OpenCV (Apache-2.0). Takip yöntemi ByteTrack makalesindeki fikre dayanır, kod sıfırdan yazıldı.
