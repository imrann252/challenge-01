#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz çalıştırır.
# Ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI (ayrıntılar: olcum/README.md).
#
# 1) src/degerlendir.py: her görüntüde araç tespiti + takip + trafik yoğunluğu.
#    Model kartta TIDL hızlandırıcısında çalışır (derlenmiş artifacts varsa), yoksa CPU'da.
# 2) src/metrik_hesapla.py: tahminleri gerçek etiketlerle karşılaştırır, sonuc.json yazar.
#    Ana metrik mAP@0.5; ek olarak mAP@0.5:0.95, precision, recall, MOTA, IDF1, FPS, gecikme.
set -euo pipefail

# Parçalı çıkarım (küçük araçlar için, daha yavaş) açmak için: PARCALI=1 ./degerlendir.sh
PARCALI="${PARCALI:-}"

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
mkdir -p "$CIKTI_DIZINI"
cd "$TAKIM_DIZINI"

# Model paketi açılmamışsa aç (kurulum.sh normalde bunu yapar; tar internet istemez)
if [ ! -f model/model/model.onnx ]; then
    bash kurulum.sh
fi

python3 src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --cikti     "$CIKTI_DIZINI" \
    --model     model \
    ${PARCALI:+--parcali}

TAKIP_ARG=()
if [ -f "$TEST_SETI/takip/gt.txt" ]; then
    TAKIP_ARG=(--mot-gercek "$TEST_SETI/takip/gt.txt" --mot-tahmin "$CIKTI_DIZINI/takip.txt")
fi

python3 src/metrik_hesapla.py \
    --etiketler "$TEST_SETI/etiketler" \
    --siniflar  "$TEST_SETI/siniflar.txt" \
    --tahminler "$CIKTI_DIZINI/tahminler" \
    --sureler   "$CIKTI_DIZINI/sureler.txt" \
    --ek-json   "$CIKTI_DIZINI/ek_metrikler.json" \
    "${TAKIP_ARG[@]}" \
    --sonuc     "$CIKTI_DIZINI/sonuc.json"
