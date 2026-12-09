# Durum (9 Aralık 2026)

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

## Sıradaki işler (öneri)
1. Düzeltme dozu kuralını gevşetmenin (ör. ±3 saat yerine daha kısa pencere + IOB düzeltmesi) ISF üretilebilirliğini ve hatayı nasıl etkilediğini aynı simülatörle sına
2. Conf'u hatayla ilişkili hale getir (ör. bootstrap ile tahmin belirsizliği) ve `scripts/validate_solver.py` ile Spearman korelasyonunu ölç
3. IOB uyumsuzluğunu çöz
4. Gerçek zaman damgası

## Eksik / doğrulanmamış
- LSTM'in uçtan uca eğitimi ve testi bu yeniden yapılanmadan sonra çalıştırılmadı (ortamda TensorFlow yoktu). Raporlanmış MARD/RMSE yok
- Parametreler doktor değerleriyle veya bilinen parametreli simülasyonla doğrulanmadı
- Egzersiz ve stres fonksiyonları gerçek kayıtla denenmedi; kod yorumunda T1DEXI 2023'e dayandırılan sayılar birincil kaynaktan doğrulanmadı
- 552 test dosyası boş; 544'te düzeltme dozu olmadığından ISF hesaplanamıyor
- Zaman damgası: bkz. ARCHITECTURE.md, "Bilinen tasarım tuzakları"
- Faz 2 kuralı tutarsızlığı: bkz. aynı bölüm
- Sürüm sabitleyen bir `requirements.txt` yoktu; eklenen dosya sürümsüzdür
- Colab not defteri (`T1D_PhysicsLSTM_Colab.ipynb`) geçersiz JSON olduğundan bu dala alınmadı
