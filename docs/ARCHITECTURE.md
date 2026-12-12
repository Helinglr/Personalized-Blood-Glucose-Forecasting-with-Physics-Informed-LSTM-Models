# Mimari

## Veri akışı

```
ham CSV (Ohio T1DM)
  -> preprocessing.preprocess_base        kolon adları, 30 dk'ya kadar interpolasyon, slot, sin/cos
  -> solver.ParameterSolver.analyze       slot bazlı ISF, CS, ICR, Conf, faz
  -> calibration.CalibrationManager       faz ve görünürlük, kullanıcı mesajları, drift alarmı
  -> preprocessing.preprocess_for_lstm    çözücü çıktısı satırlara eklenir, IOB/COB, ölçekleme
  -> model.PhysicsLSTM                    90 dk için P10/P50/P90 glukoz değişimi
```

`pipeline.analyze_patient` bu akışı tek hasta için çalıştırır; `pipeline.main` `data/` içindeki tüm hastaları gezer.

## Modüller

**solver.py.** `ParameterSolver(tau_days=14, initial_source, initial_params).analyze(df, exercise_log=None, stress_log=None)`.
ISF düzeltme bolusu olaylarından, CS karışık öğünlerden ayrı denklemlerle bulunur; `scipy.optimize.least_squares` kullanılır. Sınırlar: ISF 5–300 mg/dL/U, CS 0,2–10 mg/dL/g. Veri azsa üç katmanlı yedek (`data_tier`: full, fallback, interpolated/initial_only). Komşu slotlardan sirkadiyen yumuşatma uygulanır. ICR = ISF / CS.
Çıktı, slot başına sözlük: `ISF, CS, ICR, tau_min, Drift, Conf, phase, data_tier, n_correction, n_mixed, visible`.

**Conf skoru.** `n_total = n_correction + 0,7·n_mixed`; veri bileşeni `n_total/(n_total+10)`; belirsizlik bileşeni `1/(1+CV)`; çarpılır, `min(n_total/15,1)` ağırlığıyla başlangıç güveniyle karıştırılır.

**Doktor referansı ve yeni Conf (varsayılan, `conf_mode='posterior'`).** `initial_params={'Morning': {'ISF': 30, 'CS': 3.0, 'ISF_sd': 0.2}, ...}` önsel olarak alınır (`reference.py`); veri tahmini bootstrap'la (`n_boot=60`) belirsizlik üretir, ikisi log uzayında kesinlik ağırlıklı birleştirilir. Conf = `exp(−max(ISF_se, CS_se)/0,25)`. Referans sapması (`ISF_vs_ref`, `CS_vs_ref`, `ref_divergence` eşik %30) çıktıya yazılır. `conf_mode='legacy'` eski formülü korur. Yedek referans: `reference.walsh_reference(tdd, kilo)`.

**Yeniden kalibrasyon.** `solver.request_recalibration(slots=None, keep_days=14, new_reference=None)`: seçilen slotlarda yalnızca son `keep_days` gün kullanılır; `new_reference` yoksa o slotların önseli kaldırılır. Sonraki `analyze()` çağrısında uygulanır, tek seferliktir, çıktıda `recalibrated=True`. Doğrulama sonucu: yeni doktor değeri olmadan kısa pencere hatayı artırıyor (bkz. DURUM.md).

**Sabitler.** Başlangıç güveni: `rule_1800` 0,25, `doctor_estimate` 0,45, `self_monitored` 0,55, `doctor_monitored` 0,65. Eşikler: Faz 2 girişi 0,60, yeniden kalibrasyon uyarısı 0,40, kritik 0,20.

**calibration.py.** `UserProfile`, `CalibrationStatus`, `CalibrationManager` (+ `request_recalibration`, referans sapması mesajı). Görünürlük slot bazındadır (Conf ≥ 0,60); genel sistem yalnızca tüm slotlar aktifse 'active' sayılır.

**drivers.py.** `InsulinDriver` (gamma tabanlı etki eğrisi, varsayılan süre 300 dk, zirve 75 dk) ve `CarbsDriver`.

**time_context.py.** Slotlar: Morning 06–11, Afternoon 11–16, Evening 16–23, Night kalan saatler. Slot adları `solver`, `model`, `time_context` dosyalarında birebir aynı olmalıdır.

**model.py.** `look_back=48` (4 saat), `prediction_horizon=18` (90 dk). 17 özellik (bkz. `PhysicsLSTM.FEATURE_COLS`). Conv1D(32, 5) → BatchNorm → LSTM(64) → Dropout(0,2) → slot embedding ile birleştirme → Dense(64) → Dense(18×3). Hedef mutlak glukoz değil, değişimdir. Kayıp: ufka göre ağırlıklı pinball (`1 + 0,05·h`). Faz 1 örnekleri ×0,3 ağırlıkla eğitilir.

## Bilinen tasarım tuzakları

- Zaman indeksi gerçek zaman damgasından değil, 2022-01-01 00:00'dan başlayan yapay 5 dakikalık ızgaradan üretilir (`preprocess_base`). Slotlar satır sırasına bağlıdır.
- Faz 2 kuralı: `calibration.py` başlığı "tüm slotlar Conf ≥ 0,60" der; çözücü her slotu ayrı ayrı Faz 2'ye alır (`visible` slot bazlıdır).
