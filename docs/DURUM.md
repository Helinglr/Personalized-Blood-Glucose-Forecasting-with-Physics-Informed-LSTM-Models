# Durum (9 Aralık 2026)

## Tamamlanan
- Çözücü: slot bazlı ISF, CS, ICR; Conf skoru; drift alarmı; sirkadiyen yumuşatma; Faz 1/Faz 2 yönetimi
- 6 hastanın eğitim verisinde çözücü uçtan uca çalıştırıldı. 24 slottan yalnızca 2'si Conf ≥ 0,60 eşiğini geçti (540 Akşam, 567 Gece)
- Kodun paket yapısına taşınması (bu dal). Taşıma sonrası çözücü çıktısı önceki çalıştırmayla karşılaştırıldı, fark yok

## Eksik / doğrulanmamış
- LSTM'in uçtan uca eğitimi ve testi bu yeniden yapılanmadan sonra çalıştırılmadı (ortamda TensorFlow yoktu). Raporlanmış MARD/RMSE yok
- Parametreler doktor değerleriyle veya bilinen parametreli simülasyonla doğrulanmadı
- Egzersiz ve stres fonksiyonları gerçek kayıtla denenmedi; kod yorumunda T1DEXI 2023'e dayandırılan sayılar birincil kaynaktan doğrulanmadı
- 552 test dosyası boş; 544'te düzeltme dozu olmadığından ISF hesaplanamıyor
- Zaman damgası: bkz. ARCHITECTURE.md, "Bilinen tasarım tuzakları"
- Faz 2 kuralı tutarsızlığı: bkz. aynı bölüm
- Sürüm sabitleyen bir `requirements.txt` yoktu; eklenen dosya sürümsüzdür
- Colab not defteri (`T1D_PhysicsLSTM_Colab.ipynb`) geçersiz JSON olduğundan bu dala alınmadı
