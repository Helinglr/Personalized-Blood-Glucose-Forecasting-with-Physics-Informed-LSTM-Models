# Durum (12 Aralık 2026)

## Tamamlanan
- Çözücü: slot bazlı ISF, CS, ICR; Conf skoru; drift alarmı; sirkadiyen yumuşatma; Faz 1/Faz 2 yönetimi
- 6 hastanın eğitim verisinde çözücü uçtan uca çalıştırıldı. 24 slottan yalnızca 2'si Conf ≥ 0,60 eşiğini geçti (540 Akşam, 567 Gece)
- Kodun paket yapısına taşınması (bu dal). Taşıma sonrası çözücü çıktısı önceki çalıştırmayla karşılaştırıldı, fark yok

## Sentetik doğrulama bulguları (docs/VALIDATION.md)
Gerçek ISF/CS bilinen sentetik veride (en iyi durum; simülatör varsayımları bana ait, gerçek hasta doğruluğu değil):
- Çözücü ISF'i her slot için üretemiyor: slotların yaklaşık %57–72'sinde ISF üretildi. ISF üretilemezse CS de tahmin edilmeden başlangıç değerine düşüyor. Nedeni düzeltme dozu kuralı (±3 saat karbonhidrat yok, glukoz ≥ 140): sık öğünlü profilde Sabah ve Öğle slotlarında neredeyse hiç olay çıkmıyor.
- ISF üretilen slotlarda medyan mutlak hata %8–19, CS'de %20–25.
- **Conf, hatayı zayıf ayırt ediyor:** Conf ile mutlak hata arasındaki Spearman korelasyonu ISF için −0,17, CS için −0,16. En yüksek Conf aralığındaki (0,75–1,0) slotların %15'inde ISF hatası %30'un üstünde. Kullanıcıya görünür slotlarda bu oran %17 (CS için %20). Conf şu an veri miktarına ve ISF örneklerinin dağılımına dayanıyor, gerçek hatayı ölçmüyor.
- Pipeline çözücüye `IOB` sütunu vermiyor, çözücü `0,5 × bolus` yaklaşımına düşüyor. InsulinDriver'ın IOB'si denendiğinde CS hatası düşmedi, arttı (42 slotluk örnekte %15,7 → %23,5; küçük örnek, kesin sonuç sayılmamalı). Bu uyumsuzluğun nedeni araştırılmalı.

## 12 Aralık: doktor referansı, yeni Conf, yeniden kalibrasyon (docs/LITERATUR.md, docs/VALIDATION_REFERANS.md)
Eklenenler (varsayılan `conf_mode='posterior'`; eski davranış `conf_mode='legacy'`):
- `tipai/reference.py`: doktor/kişi referansı önsel olarak alınır, veriyle log uzayında büzülür. `ParameterSolver.set_reference(...)`
- Conf, bootstrap ile tahmin edilen sonsul belirsizlikten üretilir (`exp(−se/0,25)`; 0,25 bizim seçimimiz)
- `ParameterSolver.request_recalibration(slots, keep_days, new_reference)` ve `CalibrationManager.request_recalibration(...)`
- Referanstan %30'dan fazla sapan tahmin için bilgi mesajı (doz önerisi değil; %30 bizim seçimimiz)
- `carb_free_steps` parametresi (varsayılan 36 = ±3 saat, değişmedi)

Sentetik doğrulamanın söylediği (80 hasta/yöntem; simülatör ve "doktor hatası" varsayımı bize ait):
- Makul doğrulukta referans (log-normal sd 0,2, medyan ISF hatası 0,146) ISF'de %30'u aşan hata oranını %24'ten %8'e indirdi. **CS'de iyileşme yok** (medyan hata 0,209 ve 0,208; %30'u aşan oran %31 ve %33)
- **Referans sistematik yanlışsa (+%35) hata büyüdü**: ISF %30'u aşan oran %26, CS %52. Conf bunu yakalamıyor (Spearman ≈ 0). Referanstan sapma mesajı tek güvenlik ağı; doktor değerlerinin doğruluğu sorumluluğu doktorda
- Yeni Conf referans yokken hatayı eskisinden iyi izliyor (Spearman ISF −0,29 vs −0,08; CS −0,18 vs −0,09) ama hâlâ zayıf. Referans varken ≈ 0
- ISF artık her slotta üretiliyor (%99–100), ama bunun bir kısmı komşu slottan doldurma; referanssız ISF hatası eskiden daha düşüktü (medyan 0,171 vs 0,149, %30 üstü 0,31 vs 0,24). Kapsama arttı, doğruluk bir miktar düştü
- Karbonhidratsız pencereyi ±2 / ±1,5 saate indirmek simülatörde hatayı azalttı (%30 üstü 0,31 → 0,21 / 0,19). **Bunu kanıt saymıyorum:** simülatör düzeltme dozunu zaten ±3 saat karbonhidratsız verdiğinden daha dar pencere yeni "temiz" olay yaratmıyor; sebebini bilmiyorum. Varsayılan ±3 saatte bırakıldı, gerçek veride sınanmalı
- Yeniden kalibrasyon: 40. günde gerçek ISF ×0,7 olduğunda, eski referansla devam %40 slotta ISF hatası >%30; yalnızca son 14 gün ve referanssız **daha kötü** (%52, çünkü veri az); son 14 gün + doktorun yeni değerleri en iyi (%15). Sonuç: yeniden kalibrasyon doktorun güncel değerleriyle birlikte yapılmalı; yalnızca kısa pencereyle yapılırsa belirsizlik artar

## Sıradaki işler (öneri)
1. CS tahminini iyileştir: referans CS'yi düzeltmiyor, CS hatası %20–25'te kalıyor (karışık öğün modeli ve sabit τ=70 dk şüpheli)
2. Conf hâlâ hatayı zayıf izliyor: konformal/ampirik kalibrasyon (bkz. LITERATUR.md §2.6) ve referans yanlışlığını hesaba katan bir terim dene
3. Düzeltme dozu pencerelerini sınayabilmek için simülatöre öğün yakınında düzeltme dozu ekle (şimdi bu olaylar hiç üretilmiyor)
4. Seçilim yanlılığı (ortalamaya dönüş, g0 ≥ 140 filtresi) etkisini ayrı bir deneyle ölç
5. IOB uyumsuzluğunu çöz
6. Gerçek zaman damgası
7. Gerçek veride (Ohio T1DM) doktor değeri olmadan davranışı gözle; sentetik sonuçlar bunun yerine geçmez

## Eksik / doğrulanmamış
- LSTM hattı 2026-12-23'te hasta 540'ta 2 epoch'luk duman testiyle uçtan uca çalıştırıldı (`python scripts/run_analysis.py --force-lstm --epochs 2 --only 540`). Bu bir performans ölçümü değildir; 50 epoch'luk tam eğitim ve raporlanmış MARD/RMSE yok. Duman testinde bulunan hata düzeltildi (`preprocess_for_lstm`'e ham veri gidiyordu). Varsayılan çalıştırmada kalibrasyon kapısı açılmadığı için LSTM'e bu verilerle hiçbir hasta ulaşmıyor; `--force-lstm` kapıyı yalnızca denemek için atlar
- Parametreler gerçek doktor değerleriyle doğrulanmadı; yalnızca bilinen parametreli simülasyonla (docs/VALIDATION.md, docs/VALIDATION_REFERANS.md) denendi
- Egzersiz ve stres fonksiyonları gerçek kayıtla denenmedi; kod yorumunda T1DEXI 2023'e dayandırılan sayılar birincil kaynaktan doğrulanmadı
- 552 test dosyası boş; 544'te düzeltme dozu olmadığından ISF hesaplanamıyor
- Zaman damgası: bkz. ARCHITECTURE.md, "Bilinen tasarım tuzakları"
- Faz 2 kuralı tutarsızlığı: bkz. aynı bölüm
- Sürüm sabitleyen bir `requirements.txt` yoktu; eklenen dosya sürümsüzdür
- Colab not defteri (`T1D_PhysicsLSTM_Colab.ipynb`) geçersiz JSON olduğundan bu dala alınmadı
