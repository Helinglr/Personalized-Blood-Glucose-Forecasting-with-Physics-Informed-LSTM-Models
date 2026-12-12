"""
solver.py — Kişiselleştirilmiş Fizyolojik Parametre Çözücü
============================================================
Tip 1 Diyabet için slot bazlı ISF, CS ve ICR tahmini.

Mimari:
  - Birleşik sistem: Düzeltme dozları (Denklem 2) + Karışık öğünler (Denklem 1)
  - Üç katmanlı güvenlik: Yeterli veri → Az veri → Hiç veri
  - Confidence skoru: LSTM'e ne kadar güvenileceğini bildirir
  - Egzersiz drift ayrıştırması: Açıklanan vs açıklanamayan drift
  - Kalibrasyon faz yönetimi: Faz 1 (kalibrasyon) / Faz 2 (aktif kullanım)

Literatür:
  - Bergman R.N. et al., J Clin Invest, 1981 — Minimal Model (sistem tanımlama temeli)
  - Hovorka R. et al., Physiol Meas, 2004 — Parametrelerin zaman içinde güncellenmesi
  - Percival M.W. et al., J Diabetes Sci Technol, 2011 — Drift kısıtlaması
  - T1DEXI, Diabetes Care, 2023 — Egzersiz tipine göre glukoz etkileri
  - Orefice M. et al., Diabetes Care, 2022 — ISF günlük değişkenliği
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import ttest_ind
from enum import Enum

from .reference import (REFERENCE_REL_SD, DIVERGENCE_THRESHOLD, prior_sd,
                        shrink, conf_from_se)


# ─────────────────────────────────────────────
# Sabitler
# ─────────────────────────────────────────────

class CalibrationPhase(Enum):
    PHASE_1 = "calibration"   # Parametreler henüz güvenilir değil, gösterilmez
    PHASE_2 = "active"        # Parametreler güvenilir, öneriler aktif


# Başlangıç güven skoru kaynakları
# Doktor aylarca takip etmişse sistem Faz 2 eşiğine yakın başlar.
INITIAL_CONF_SOURCES = {
    'rule_1800':        0.25,
    'doctor_estimate':  0.45,
    'doctor_monitored': 0.65,
    'self_monitored':   0.55,
}

# Faz geçiş ve uyarı eşikleri
CONF_THRESHOLDS = {
    'phase2_entry':       0.60,  # Bu eşiğin üzerinde Faz 2'ye geçilir
    'recalibration_warn': 0.40,  # Bu altında kullanıcı uyarılır
    'critical':           0.20,  # Bu altında sadece başlangıç değerleri kullanılır
}

# Her slot için güncelleme tetikleyici eşikler
UPDATE_THRESHOLDS = {
    'ISF': {'min_correction': 5, 'min_correction_fallback': 3},
    'CS':  {'min_mixed': 5,      'min_mixed_fallback': 3},
    'window_days': 30,           # En fazla 30 günlük veri kullanılır
}

# Egzersiz tipleri — T1DEXI (Diabetes Care, 2023) verilerine dayalı
# acute_drop: egzersiz sırasında ortalama glukoz düşüşü (mg/dL)
# isf_boost: sonraki saatlerde ISF artış oranı (1.0 = %100 artış)
# isf_decay_hours: ISF artışının yarılanma süresi (saat)
EXERCISE_FACTORS = {
    'aerobic': {
        'acute_drop_mgdl': -18.0,
        'acute_drop_per_min': -0.60,
        'isf_boost': 0.30,
        'isf_decay_hours': 6.0,
        'hypo_risk': 'HIGH',
    },
    'hiit_interval': {
        'acute_drop_mgdl': -14.0,
        'acute_drop_per_min': -0.35,
        'isf_boost': 0.25,
        'isf_decay_hours': 5.0,
        'hypo_risk': 'MEDIUM',
    },
    'resistance': {
        'acute_drop_mgdl': -9.0,
        'acute_drop_per_min': -0.15,
        'isf_boost': 0.20,
        'isf_decay_hours': 8.0,
        'hypo_risk': 'LOW',
    },
    'walking_light': {
        'acute_drop_mgdl': -10.0,
        'acute_drop_per_min': -0.33,
        'isf_boost': 0.15,
        'isf_decay_hours': 4.0,
        'hypo_risk': 'MEDIUM',
    },
}

# Stres / hastalık faktörleri — ISF'i düşürür (insülin direnci artar)
STRESS_FACTORS = {
    'none':    0.00,
    'mild':    0.10,
    'high':    0.25,
    'illness': 0.40,
}


# ─────────────────────────────────────────────
# Ana Sınıf
# ─────────────────────────────────────────────

class ParameterSolver:
    """
    Slot bazlı ISF, CS, ICR ve Drift parametrelerini tahmin eder.

    Parametreler:
        tau_days      : Zaman ağırlığı yarılanma süresi (gün). Eski olaylar daha az ağırlık alır.
        initial_source: Başlangıç değerinin kaynağı. INITIAL_CONF_SOURCES'tan biri.
        initial_params: Doktorun veya kişinin verdiği başlangıç ISF/CS değerleri (slot bazlı).
                        Örnek: {"Morning": {"ISF": 30, "CS": 3.0}, ...}
    """

    SLOTS = ["Morning", "Afternoon", "Evening", "Night"]

    # ISF için fizyolojik sınırlar (mg/dL/U)
    ISF_BOUNDS = (5.0, 300.0)

    # CS için fizyolojik sınırlar (mg/dL/g karbonhidrat)
    CS_BOUNDS = (0.2, 10.0)

    # Açıklanamayan drift kısıtı (mg/dL/adım = her 5 dakika)
    # Percival et al. 2011 — drift'i sınırlı tutmak identifiability'i korur
    DRIFT_UNEXPLAINED_BOUND = 1.5

    def __init__(self, tau_days=14, initial_source='doctor_estimate', initial_params=None,
                 conf_mode='posterior', n_boot=60, carb_free_steps=36, seed=0):
        """
        conf_mode      : 'posterior' (bootstrap + referans büzülmesi; yeni, varsayılan)
                         veya 'legacy' (eski n/(n+10)·1/(1+CV) formülü; karşılaştırma için)
        n_boot         : bootstrap tekrar sayısı (posterior modunda)
        carb_free_steps: düzeltme dozu çevresinde karbonhidratsız pencere (adım; 36 = ±3 saat)
        seed           : bootstrap tohumu (tekrarlanabilirlik)
        """
        self.tau = tau_days * 288          # adım cinsinden (288 adım = 1 gün, 5 dk aralık)
        self.initial_source = initial_source
        self.initial_conf = INITIAL_CONF_SOURCES.get(initial_source, 0.45)
        self.initial_params = initial_params or {}
        self.conf_mode = conf_mode
        self.n_boot = n_boot
        self.carb_free_steps = carb_free_steps
        self._rng = np.random.default_rng(seed)
        self._recal = None                 # bekleyen yeniden kalibrasyon isteği

        # Her slot için kalibrasyon durumu
        self._slot_state = {
            slot: {
                'ISF': None, 'CS': None, 'ICR': None,
                'ISF_std': None, 'Conf': self.initial_conf,
                'n_correction': 0, 'n_mixed': 0,
                'Drift_explained': 0.0, 'Drift_unexplained': 0.0,
                'phase': CalibrationPhase.PHASE_1,
            }
            for slot in self.SLOTS
        }

        # Başlangıç değerlerini yükle (varsa)
        if self.initial_params:
            self._load_initial_params()

    # ─────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────

    def analyze(self, df, exercise_log=None, stress_log=None):
        """
        Ana çözüm fonksiyonu. Tüm pipeline'ı çalıştırır.

        Parametreler:
            df           : CGM + bolus + karbonhidrat verisi (pandas DataFrame)
            exercise_log : Egzersiz kayıtları listesi (opsiyonel)
                          [{'timestamp': ..., 'type': 'aerobic', 'duration_min': 30}, ...]
            stress_log   : Stres/hastalık kayıtları listesi (opsiyonel)
                          [{'date': ..., 'level': 'mild'}, ...]

        Döndürür:
            dict — slot bazlı parametreler ve kalibrasyon durumu
        """
        df = self._preprocess(df)
        df = self._filter_outliers(df)

        # Egzersiz drift'ini veri setine ekle
        if exercise_log:
            df = self._inject_exercise_drift(df, exercise_log)
        if stress_log:
            df = self._inject_stress_factor(df, stress_log)

        # Slot bazlı çözüm
        recal = self._recal or {}
        df['_pos'] = np.arange(len(df))   # indeks tipinden bağımsız konum (yeniden kalibrasyon penceresi)
        raw_results = {}
        for slot in self.SLOTS:
            slot_df = df[df['slot'] == slot].copy()
            if slot in recal.get('slots', ()):
                # Yeniden kalibrasyon: yalnızca son keep_days günün verisi
                slot_df = slot_df[slot_df['_pos'] >= len(df) - recal['keep_days'] * 288]
            raw_results[slot] = self._solve_slot(slot, slot_df)
            if slot in recal.get('slots', ()):
                raw_results[slot]['recalibrated'] = True
        self._recal = None

        # Circadian smoothing — komşu slotlardan fizyolojik düzeltme
        smoothed = self._apply_circadian_smoothing(raw_results)

        # ICR hesapla ve faz durumunu güncelle
        final = self._finalize(smoothed)

        return final

    def set_reference(self, params, source=None):
        """
        Doktor/kişi referansını (slot bazlı ISF/CS) ayarlar veya günceller.

            solver.set_reference({'Morning': {'ISF': 30, 'CS': 3.0}, ...}, source='doctor_monitored')

        İsteğe bağlı: slot başına 'ISF_sd'/'CS_sd' (göreli belirsizlik) ve 'source'.
        Sonraki analyze() çağrısında önsel olarak kullanılır.
        """
        self.initial_params = {s: dict(v) for s, v in (params or {}).items()}
        if source:
            self.initial_source = source
            self.initial_conf = INITIAL_CONF_SOURCES.get(source, 0.45)
        self._load_initial_params()

    def request_recalibration(self, slots=None, keep_days=14, new_reference=None,
                              new_source=None):
        """
        Kullanıcı/doktor tetikli yeniden kalibrasyon. Sonraki analyze() çağrısında:
          - seçilen slotlarda yalnızca SON keep_days günün verisi kullanılır
            (eski dönemin verisi, örn. ilaç/yaşam değişikliği öncesi, bırakılır);
          - new_reference verilirse önsel olarak o kullanılır (doktorun yeni değerleri);
            verilmezse bu slotların önseli KALDIRILIR ve tahmin yalnızca veriden gelir.

        Güvenlik: Bu bir parametre tahmini işlemidir; doz önerisi üretmez. Az veriyle
        yapılan yeniden kalibrasyonun Conf'u düşük çıkar ve sonuç Faz 1'de (gizli) kalır.
        """
        slots = list(slots) if slots else list(self.SLOTS)
        bad = [x for x in slots if x not in self.SLOTS]
        if bad:
            raise ValueError(f"Bilinmeyen slot: {bad}")
        if new_reference:
            merged = {s: dict(v) for s, v in self.initial_params.items()}
            for sl, v in new_reference.items():
                merged[sl] = dict(v)
            self.set_reference(merged, source=new_source)
        else:
            for sl in slots:
                self.initial_params.pop(sl, None)
        for sl in slots:
            st = self._slot_state[sl]
            st['phase'] = CalibrationPhase.PHASE_1
            st['Conf'] = self.initial_conf
        self._recal = {'slots': set(slots), 'keep_days': int(keep_days)}

    def get_phase_status(self):
        """Her slot için kalibrasyon fazı ve conf skorunu döndürür."""
        return {
            slot: {
                'phase': self._slot_state[slot]['phase'].value,
                'conf': round(self._slot_state[slot]['Conf'], 3),
                'n_correction': self._slot_state[slot]['n_correction'],
                'n_mixed': self._slot_state[slot]['n_mixed'],
            }
            for slot in self.SLOTS
        }

    def check_drift_alarm(self, df_recent, df_historical):
        """
        Son 14 günlük ISF'i önceki 28 günle karşılaştırır.
        Anlamlı fark varsa yeniden kalibrasyon önerir.

        Döndürür:
            dict — slot bazlı drift alarm durumu
        """
        alarms = {}
        for slot in self.SLOTS:
            recent_isf = self._extract_isf_samples(
                df_recent[df_recent['slot'] == slot])
            hist_isf = self._extract_isf_samples(
                df_historical[df_historical['slot'] == slot])

            if len(recent_isf) < 3 or len(hist_isf) < 3:
                alarms[slot] = {'alarm': False, 'reason': 'insufficient_data'}
                continue

            # Welch t-testi — eşit varyans varsayımı yapılmaz
            _, p = ttest_ind(recent_isf, hist_isf, equal_var=False)
            alarm = p < 0.05
            alarms[slot] = {
                'alarm': alarm,
                'p_value': round(p, 4),
                'recent_median': round(np.median(recent_isf), 1),
                'hist_median': round(np.median(hist_isf), 1),
                'reason': 'significant_drift' if alarm else 'stable',
            }
        return alarms

    # ─────────────────────────────────────────────
    # Slot Çözücü — Üç Katmanlı Güvenlik
    # ─────────────────────────────────────────────

    def _solve_slot(self, slot, slot_df):
        """
        Bir slot için ISF ve CS'yi çözer.

        Katman 1: Yeterli düzeltme + karışık olay varsa → Birleşik sistem
        Katman 2: Az veri varsa → Komşu slotlardan interpolasyon (smoothing'de yapılır)
        Katman 3: Hiç veri yoksa → Başlangıç değerleri, düşük Conf

        NOT: Katman 2 ve 3 bu fonksiyonda değil, _apply_circadian_smoothing'de işlenir.
        Bu fonksiyon sadece elimizdeki veriyle en iyi tahmini üretir.
        """
        # Olay çıkarımı
        correction_events = self._extract_correction_bolus_events(slot_df)
        mixed_events = self._extract_mixed_meal_events(slot_df)

        n_corr = len(correction_events)
        n_mixed = len(mixed_events)

        self._slot_state[slot]['n_correction'] = n_corr
        self._slot_state[slot]['n_mixed'] = n_mixed

        t = UPDATE_THRESHOLDS

        # Posterior modu + referans varsa: veri az da olsa büzülme ile tek yoldan çöz.
        # (Veri yoksa sonsul = referans, Conf = referansın belirsizliği.)
        if self.conf_mode == 'posterior' and self._prior_for(slot):
            return self._solve_combined(slot, correction_events, mixed_events)

        # ── Katman 1: Birleşik sistem ──
        if (n_corr >= t['ISF']['min_correction'] and
                n_mixed >= t['CS']['min_mixed']):
            return self._solve_combined(slot, correction_events, mixed_events)

        # ── Katman 1 (Fallback): Düşük eşikle çalış, Conf düşür ──
        if (n_corr >= t['ISF']['min_correction_fallback'] or
                n_mixed >= t['CS']['min_mixed_fallback']):
            result = self._solve_combined(slot, correction_events, mixed_events)
            # Veri azlığı nedeniyle Conf penaltısı (yalnızca legacy; posterior zaten yansıtır)
            if self.conf_mode == 'legacy':
                result['Conf'] *= 0.7
            result['data_tier'] = 'fallback'
            return result

        # ── Katman 3: Başlangıç değerleri ──
        # Circadian smoothing bu slotu komşularından dolduracak.
        # Burada başlangıç değerlerini veya NaN döndür.
        return self._get_initial_or_nan(slot)

    def _solve_combined(self, slot, correction_events, mixed_events):
        """
        Birleşik sistem: ISF düzeltme dozlarından, CS karışık öğünlerden.

        conf_mode='legacy'   : eski davranış (referans yalnızca NaN yedeği).
        conf_mode='posterior': bootstrap belirsizliği + doktor referansıyla büzülme;
                               Conf bu sonsul belirsizlikten üretilir.
        """
        if self.conf_mode == 'legacy':
            return self._solve_combined_legacy(slot, correction_events, mixed_events)

        prior = self._prior_for(slot)
        src = self._effective_source(slot)
        n_c, n_m = len(correction_events), len(mixed_events)

        isf_d, _ = self._solve_isf_from_corrections(correction_events)
        # CS'nin IOB düzeltmesi için ISF gerekir: veri yoksa referanstan
        isf_for_cs = isf_d if np.isfinite(isf_d) else (prior.get('ISF') if prior else np.nan)
        cs_d, tau_est = self._solve_cs_from_mixed(mixed_events, isf_for_cs)

        # ── Bootstrap: ISF ve CS belirsizliği birlikte (ISF belirsizliği CS'ye taşınır) ──
        isf_b, cs_b = [], []
        for _ in range(self.n_boot):
            ci = self._rng.integers(0, n_c, n_c) if n_c >= 3 else None
            mi = self._rng.integers(0, n_m, n_m) if n_m >= 3 else None
            ib = np.nan
            if ci is not None:
                ib, _ = self._solve_isf_from_corrections([correction_events[i] for i in ci])
            if np.isfinite(ib):
                isf_b.append(np.log(ib))
            ib_cs = ib if np.isfinite(ib) else isf_for_cs
            if mi is not None and np.isfinite(ib_cs):
                cb, _ = self._solve_cs_from_mixed([mixed_events[i] for i in mi], ib_cs)
                if np.isfinite(cb):
                    cs_b.append(np.log(cb))
        isf_se = float(np.std(isf_b, ddof=1)) if len(isf_b) >= 10 else np.nan
        cs_se = float(np.std(cs_b, ddof=1)) if len(cs_b) >= 10 else np.nan

        # ── Referansla büzülme ──
        def merge(key, est, se, bounds):
            if prior and prior.get(key):
                mean, post_se = shrink(est, se, prior[key], prior_sd(prior, key, src))
            else:
                mean, post_se = (est, se)
            if mean is None or not np.isfinite(mean):
                return None, np.nan, est
            return float(np.clip(mean, *bounds)), post_se, est

        isf, isf_post_se, _ = merge('ISF', isf_d, isf_se, self.ISF_BOUNDS)
        cs, cs_post_se, _ = merge('CS', cs_d, cs_se, self.CS_BOUNDS)

        # Referans da veri de yoksa: eski yedekler (CS=3.0)
        if cs is None:
            cs = float(np.clip(self._get_initial_cs(slot), *self.CS_BOUNDS))
            tau_est = 90.0
            cs_post_se = np.nan
        if isf is None:
            # ISF'i hiçbir yoldan bilmiyoruz: çağıran taraf (smoothing) komşudan doldurur
            return {**self._get_initial_or_nan(slot), 'n_correction': n_c, 'n_mixed': n_m}

        drift = self._estimate_unexplained_drift(correction_events, mixed_events, isf, cs)

        ses = [x for x in (isf_post_se, cs_post_se) if x is not None and np.isfinite(x)]
        # Zayıf halka: iki parametreden belirsiz olan Conf'u belirler.
        # Biri hiç tahmin edilemediyse (se yok) Conf düşük tutulur.
        worst = max(ses) if len(ses) == 2 else (max(ses) + 0.25 if ses else 0.8)
        conf = conf_from_se(worst)
        self._slot_state[slot]['Conf'] = conf

        used_prior = bool(prior and (prior.get('ISF') or prior.get('CS')))
        return {
            'ISF': isf,
            'ISF_std': float(isf_se) if np.isfinite(isf_se) else None,
            'ISF_data': float(isf_d) if np.isfinite(isf_d) else None,
            'CS': cs,
            'CS_data': float(cs_d) if np.isfinite(cs_d) else None,
            'ISF_log_se': float(isf_post_se) if np.isfinite(isf_post_se) else None,
            'CS_log_se': float(cs_post_se) if np.isfinite(cs_post_se) else None,
            'tau_min': float(np.clip(tau_est, 30.0, 180.0)),
            'Drift': float(drift),
            'Conf': float(conf),
            'n_correction': n_c,
            'n_mixed': n_m,
            'data_tier': 'full' if (n_c >= 5 and n_m >= 5) else 'fallback',
            'reference_used': used_prior,
        }

    def _solve_combined_legacy(self, slot, correction_events, mixed_events):

        """
        Birleşik overdetermined sistem:
          Denklem Tipi 1 (düzeltme dozları): Δg = -ISF × bolus + drift
          Denklem Tipi 2 (karışık öğünler):  Δg = CS × COB - ISF × IOB + drift

        Huber loss ile robust fitting — outlier'lara karşı dayanıklı.
        Drift kısıtı ile identifiability korunur.
        """
        # ISF'i önce sadece düzeltme dozlarından tahmin et (CS görünmüyor)
        isf_est, isf_std = self._solve_isf_from_corrections(correction_events)

        # CS ve τ (absorbsiyon zirve zamanı) birlikte optimize edilir
        cs_est, tau_est = self._solve_cs_from_mixed(mixed_events, isf_est)

        # CS NaN ise başlangıç değerini kullan
        if np.isnan(cs_est):
            cs_est  = self._get_initial_cs(slot)
            tau_est = 90.0

        # Drift — açıklanamayan kısım
        drift = self._estimate_unexplained_drift(correction_events, mixed_events, isf_est, cs_est)

        # Conf skoru
        conf = self._compute_confidence(
            n_correction=len(correction_events),
            n_mixed=len(mixed_events),
            isf_std=isf_std,
            isf_val=isf_est,
        )

        self._slot_state[slot]['Conf'] = conf

        return {
            'ISF': float(np.clip(isf_est, *self.ISF_BOUNDS)),
            'ISF_std': float(isf_std) if not np.isnan(isf_std) else None,
            'CS': float(np.clip(cs_est, *self.CS_BOUNDS)),
            'tau_min': float(np.clip(tau_est, 30.0, 180.0)),
            'Drift': float(drift),
            'Conf': float(conf),
            'n_correction': len(correction_events),
            'n_mixed': len(mixed_events),
            'data_tier': 'full',
        }

    # ─────────────────────────────────────────────
    # ISF Çözücü — Düzeltme Dozlarından
    # ─────────────────────────────────────────────

    def _solve_isf_from_corrections(self, events):
        """
        Denklem: Δg_nadir = -ISF × bolus
        Sadece düzeltme dozları kullanılır — CS görünmez, sistem belirli.

        Nadir (en düşük nokta) kullanılır — sabit horizon değil.
        Zaman ağırlığı: yeni olaylar daha fazla ağırlık alır (tau).
        Huber loss: aykırı değerlere karşı dayanıklı.
        """
        if len(events) < 3:
            return np.nan, np.nan

        bolus = np.array([e['bolus'] for e in events])
        delta_g = np.array([e['delta_g_nadir'] for e in events])
        weights = np.array([e['time_weight'] for e in events])

        # Model: delta_g ≈ -ISF * bolus
        # Huber loss — aykırı değerlere karşı dayanıklı (eski koddan korundu, doğru seçim)
        try:
            res = least_squares(
                lambda p: weights * ((-p[0] * bolus) - delta_g),
                x0=[35.0],
                bounds=self.ISF_BOUNDS,
                loss='huber',
                f_scale=15.0,  # Huber geçiş noktası — 15 mg/dL'den büyük residual outlier sayılır
            )
            isf_val = float(res.x[0])
        except Exception:
            return np.nan, np.nan

        # MAD tabanlı standart sapma — outlier'lara karşı dayanıklı
        # Referans: Hoaglin et al., 1983
        residuals = weights * ((-isf_val * bolus) - delta_g)
        mad = np.median(np.abs(residuals - np.median(residuals)))
        isf_std = mad * 1.4826 / (np.mean(bolus) + 1e-5)

        return isf_val, isf_std

    # ─────────────────────────────────────────────
    # CS Çözücü — Karışık Öğünlerden, 240dk Pencere
    # ─────────────────────────────────────────────

    def _solve_cs_from_mixed(self, events, isf_est):
        """
        240 dk pencerede CS hesaplar.

        Mantık:
          COB(240dk) ≈ 0 — yeterince uzun pencerede karbonhidratın
          büyük çoğunluğu kana geçmiş olur. τ varsayımına gerek kalmaz.

          Δg(240dk) = CS × carbs - ISF × IOB_240dk + drift

          ISF bilindiğinden:
            y = Δg + ISF × IOB_240dk ≈ CS × carbs

          Tek bilinmeyen CS, sistem belirli.

        Kalan COB etkisi (absorbe edilemeyen küçük kısım) drift
        terimine gider.

        Döndürür: (cs_est, 90.0)
          90.0: drivers.py için placeholder — τ öğrenilmiyor.
        """
        if len(events) < 3 or np.isnan(isf_est):
            return np.nan, 90.0

        # absorbed_peak: zirve anına kadar kana geçen karbonhidrat miktarı
        # CS × absorbed_peak = dg_peak + ISF × IOB_peak
        absorbed = np.array([e['absorbed_peak'] for e in events])
        iob      = np.array([e['IOB'] for e in events])
        dg       = np.array([e['dg_peak'] for e in events])
        weights  = np.array([e['time_weight'] for e in events])

        # Bolus etkisini çıkar
        y = dg + (isf_est * iob)

        valid = (absorbed > 5.0) & np.isfinite(y)
        if valid.sum() < 3:
            return np.nan, 70.0

        try:
            res = least_squares(
                lambda p: weights[valid] * ((p[0] * absorbed[valid]) - y[valid]),
                x0=[3.0],
                bounds=self.CS_BOUNDS,
                loss='soft_l1',
            )
            return float(res.x[0]), 70.0
        except Exception:
            return np.nan, 70.0


    # ─────────────────────────────────────────────
    # Olay Çıkarımı — Düzeltme Dozları
    # ─────────────────────────────────────────────

    def _extract_correction_bolus_events(self, df):
        """
        Düzeltme dozu kriterleri:
          1. Glukoz yüksek: > 140 mg/dL (hiperglisemi düzeltmesi)
          2. ±3 saat karbonhidrat yok (saf insülin etkisi)
          3. Nadir tabanlı delta_g (180 dk pencerede minimum)
          4. Zaman ağırlığı: yeni olaylar daha fazla ağırlık

        Neden bu kriterler:
          - Yemek sonrası bolus değil, saf düzeltme dozu olduğundan emin olmak için
          - IOB: önceki 4 saatte bolus var mı kontrolü yapılır
            (tam eleme yerine — IOB varsa olay dahil edilir ama
             zaman ağırlığı düşürülür, çünkü elimizdeki veri zaten az)
        """
        if df.empty:
            return []

        df = df.reset_index(drop=True)
        events = []

        # Pencere boyutları (adım cinsinden, 1 adım = 5 dk)
        CARB_WINDOW = self.carb_free_steps  # varsayılan ±3 saat = 36 adım
        IOB_WINDOW = 48     # önceki 4 saat = 48 adım
        NADIR_WINDOW = 36   # 180 dk nadir penceresi

        for idx in range(len(df)):
            row = df.iloc[idx]

            # Minimum bolus eşiği — çok küçük düzeltmeler gürültülü
            if row.get('bolus', 0) < 0.3:
                continue

            # Başlangıç glukozu yüksek olmalı
            g0 = row.get('glucose', np.nan)
            if np.isnan(g0) or g0 < 140:
                continue

            # ±3 saat karbonhidrat yok mu?
            c_start = max(0, idx - CARB_WINDOW)
            c_end = min(len(df), idx + CARB_WINDOW + 1)
            if df.iloc[c_start:c_end]['carbs'].sum() > 5:
                continue

            # IOB kontrolü — önceki 4 saatte bolus var mı?
            iob_start = max(0, idx - IOB_WINDOW)
            prior_bolus = df.iloc[iob_start:idx]['bolus'].sum()
            has_iob = prior_bolus > 0.5

            # Nadir — 180 dk pencerede minimum glukoz
            f_end = min(len(df), idx + NADIR_WINDOW + 1)
            future_glucose = df.iloc[idx:f_end]['glucose'].dropna()
            if len(future_glucose) < 6:
                continue

            g_nadir = future_glucose.min()
            delta_g = g_nadir - g0

            # İnsülin etki etmemişse bu olay güvenilmez
            if delta_g >= 0:
                continue

            # Zaman ağırlığı — son olaylar daha önemli
            # IOB varsa ağırlık düşürülür (kirli olay ama tamamen atılmaz)
            dt = len(df) - idx
            time_weight = np.exp(-dt / self.tau)
            if has_iob:
                time_weight *= 0.5  # IOB varlığında güven yarıya düşer

            events.append({
                'bolus': row['bolus'],
                'g0': g0,
                'g_nadir': g_nadir,
                'delta_g_nadir': delta_g,
                'has_iob': has_iob,
                'time_weight': time_weight,
                'exercise_drift': row.get('exercise_drift', 0.0),
            })

        return events

    # ─────────────────────────────────────────────
    # Olay Çıkarımı — Karışık Öğünler
    # ─────────────────────────────────────────────

    # ─────────────────────────────────────────────
    # Olay Çıkarımı — Karışık Öğünler
    # ─────────────────────────────────────────────

    # ─────────────────────────────────────────────
    # Olay Çıkarımı — Karışık Öğünler
    # ─────────────────────────────────────────────

    def _extract_mixed_meal_events(self, df):
        """
        Karışık öğün kriterleri:
          1. Karbonhidrat ≥ 15g
          2. Yakın bolus var (±30 dk)
          3. Zirve tabanlı delta_g (120 dk pencerede maksimum)

        CS denklem:
          dg_peak = CS × (carbs - COB_peak) - ISF × IOB_peak

          COB_peak hesabı için τ=70 dk kullanılır (literatür orta noktası).
          Bu belirsizlik Conf skoru ile işaretlenir.

        τ=70 dk seçimi:
          Dalla Man et al., IEEE TBME, 2007 — standart karma öğünde
          absorbsiyon zirvesi 50-90 dk arasında. 70 dk orta nokta.
        """
        if df.empty:
            return []

        from scipy.stats import gamma as gamma_dist

        df = df.reset_index(drop=True)
        events = []

        BOLUS_WINDOW = 6    # ±30 dk
        PEAK_WINDOW  = 24   # 120 dk
        TAU_MIN      = 70.0 # absorbsiyon zirve zamanı (dk) — sabit

        # τ=70 dk için COB oranını önceden hesapla
        # Farklı peak adım sayıları için absorbed_fraction tablosu
        def absorbed_frac(peak_steps, tau=TAU_MIN):
            dur = tau * 2.5
            n = int(dur / 5)
            t = np.linspace(0, dur, n)
            curve = gamma_dist.pdf(t, a=3.0, scale=tau / 2.0)
            if curve.sum() > 0:
                curve = curve / curve.sum()
            return float(curve[:int(peak_steps)].sum())

        for idx in range(len(df)):
            row = df.iloc[idx]

            if row.get('carbs', 0) < 15:
                continue

            g0 = row.get('glucose', np.nan)
            if np.isnan(g0):
                continue

            # Yakın bolus
            b_start = max(0, idx - BOLUS_WINDOW)
            b_end   = min(len(df), idx + BOLUS_WINDOW + 1)
            nearby_bolus = df.iloc[b_start:b_end]['bolus'].sum()
            if nearby_bolus < 0.3:
                continue

            # Zirve glukoz — 120 dk pencerede maksimum
            f_end = min(len(df), idx + PEAK_WINDOW + 1)
            future = df.iloc[idx:f_end]['glucose'].dropna()
            if len(future) < 4:
                continue

            peak_step = int(future.values.argmax())
            g_peak    = float(future.max())
            dg_peak   = g_peak - g0

            # Zirve anındaki IOB
            iob_peak = float(df.iloc[min(idx + peak_step, len(df)-1)].get('IOB', nearby_bolus * 0.5))

            # COB_peak = carbs × (1 - absorbed_fraction(peak_step, τ=70))
            af = absorbed_frac(peak_step + 1)
            cob_peak = float(row['carbs']) * (1.0 - af)
            # Kana geçen = carbs - COB_peak
            absorbed_peak = float(row['carbs']) - cob_peak

            if absorbed_peak < 5.0:
                continue

            # Zaman ağırlığı
            dt = len(df) - idx
            time_weight = np.exp(-dt / self.tau)

            events.append({
                'carbs':          float(row['carbs']),
                'bolus':          float(nearby_bolus),
                'g0':             g0,
                'dg_peak':        dg_peak,
                'absorbed_peak':  absorbed_peak,   # CS hesabı için
                'COB_peak':       cob_peak,
                'IOB':            iob_peak,
                'time_weight':    time_weight,
                'exercise_drift': float(row.get('exercise_drift', 0.0)),
            })

        return events

    def _estimate_unexplained_drift(self, correction_events, mixed_events, isf, cs):
        """
        Tüm olaylarda model residuallarının medyanı = açıklanamayan drift.

        Drift = Actual_Δg - Model_Δg
        Model_Δg = CS × COB - ISF × IOB

        Kısıt: [-DRIFT_UNEXPLAINED_BOUND, +DRIFT_UNEXPLAINED_BOUND]
        Bu kısıt olmadan drift CS ve ISF'i absorbe edebilir.
        Percival et al., J Diabetes Sci Technol, 2011.
        """
        residuals = []

        for e in correction_events:
            model_dg = -isf * e['bolus']
            actual_dg = e['delta_g_nadir'] - e.get('exercise_drift', 0.0)
            residuals.append(actual_dg - model_dg)

        for e in mixed_events:
            if not np.isnan(cs):
                model_dg  = cs * e['absorbed_peak'] - isf * e['IOB']
                actual_dg = e['dg_peak'] - e.get('exercise_drift', 0.0)
                residuals.append(actual_dg - model_dg)

        if not residuals:
            return 0.0

        drift_raw = float(np.nanmedian(residuals)) / 12.0  # adım başına normalize
        return float(np.clip(drift_raw, -self.DRIFT_UNEXPLAINED_BOUND, self.DRIFT_UNEXPLAINED_BOUND))

    # ─────────────────────────────────────────────
    # Egzersiz ve Stres Drift Enjeksiyonu
    # ─────────────────────────────────────────────

    def _inject_exercise_drift(self, df, exercise_log):
        """
        Egzersiz olaylarının anlık glukoz etkisini veri setine ekler.
        Bu değer drift ayrıştırmasında 'açıklanan drift' olarak kullanılır.

        Gecikmeli ISF artışı solver dışında (model inference sırasında) uygulanır.

        T1DEXI (Diabetes Care, 2023):
          Aerobik: -18 mg/dL ortalama
          Interval: -14 mg/dL ortalama
          Direnç: -9 mg/dL ortalama
        """
        df = df.copy()
        if 'exercise_drift' not in df.columns:
            df['exercise_drift'] = 0.0

        for event in exercise_log:
            ts = pd.to_datetime(event['timestamp'])
            ex_type = event.get('type', 'aerobic')
            duration = event.get('duration_min', 30)

            factors = EXERCISE_FACTORS.get(ex_type, EXERCISE_FACTORS['aerobic'])
            total_drop = factors['acute_drop_per_min'] * duration

            # Etkiyi egzersiz başlangıcından itibaren dağıt
            n_steps = int(duration / 5)
            mask = (df.index >= df.index[df.index.searchsorted(ts, side='left')]
                    if isinstance(df.index, pd.DatetimeIndex)
                    else slice(None))

            # Basit uygulama: zaman damgasına en yakın satırdan itibaren dağıt
            if 'timestamp' in df.columns:
                idx_start = (df['timestamp'] - ts).abs().idxmin()
                pos = df.index.get_loc(idx_start)
                end_pos = min(len(df), pos + n_steps)
                df.iloc[pos:end_pos, df.columns.get_loc('exercise_drift')] += (
                    total_drop / max(n_steps, 1)
                )

        return df

    def _inject_stress_factor(self, df, stress_log):
        """
        Stres/hastalık faktörünü veri setine işaretler.
        Bu işaret solver'da ISF tahminini geçici olarak aşağı çeker.
        """
        df = df.copy()
        if 'stress_factor' not in df.columns:
            df['stress_factor'] = 0.0

        for event in stress_log:
            date = pd.to_datetime(event['date']).date()
            level = event.get('level', 'none')
            factor = STRESS_FACTORS.get(level, 0.0)

            if 'timestamp' in df.columns:
                mask = df['timestamp'].dt.date == date
                df.loc[mask, 'stress_factor'] = factor

        return df

    # ─────────────────────────────────────────────
    # Güven Skoru
    # ─────────────────────────────────────────────

    def _compute_confidence(self, n_correction, n_mixed, isf_std, isf_val):
        """
        Conf skoru [0, 1] aralığında.

        Bileşenler:
          - Veri miktarı: daha fazla olay → daha yüksek Conf
          - Tahmin belirsizliği: düşük std → yüksek Conf
          - İkisi çarpılarak birleştirilir

        Bu skor LSTM'e sample_weight olarak gider —
        az güvenilen slotlarda model daha temkinli davranır.
        """
        # Veri miktarı bileşeni — 10 temiz olayda 1.0'a yaklaşır
        n_total = n_correction + n_mixed * 0.7  # karışık olaylar daha gürültülü
        quantity_score = n_total / (n_total + 10.0)

        # Belirsizlik bileşeni
        if isf_std is None or np.isnan(isf_std) or isf_val < 1e-5:
            uncertainty_score = 0.3
        else:
            cv = isf_std / isf_val  # değişim katsayısı
            uncertainty_score = 1.0 / (1.0 + cv)

        conf = quantity_score * uncertainty_score

        # Başlangıç Conf skoru ile karıştır — ilk aşamada doktor değerleri ağırlık taşır
        # Veri birikince başlangıç etkisi azalır
        blend_weight = min(n_total / 15.0, 1.0)
        conf = blend_weight * conf + (1.0 - blend_weight) * self.initial_conf

        return float(np.clip(conf, 0.0, 1.0))

    # ─────────────────────────────────────────────
    # Circadian Smoothing — Komşu Slot Desteği
    # ─────────────────────────────────────────────

    def _apply_circadian_smoothing(self, results):
        """
        Az veri olan slotları komşularından destekler.

        Katman 2: Slot'ta veri var ama az → %70 kendi, %30 komşular
        Katman 3: Slot'ta hiç veri yok → %100 komşular, Conf düşürülür

        Neden monoton değil:
          Öğle insülin direnci (Shapiro et al., J Clin Endocrinol Metab, 1988)
          sabah ve akşamdan farklı olabilir — zorla monoton yapmak biyolojik
          gerçeği bozar. Smoothing sadece aşırı sıçramaları yumuşatır.

        Ağırlıklar: %70/%15/%15 keyfi değil — circadian ISF profili sinüzoidal
          bir yapıya sahip (Perriello et al., Diabetologia, 1991), bu nedenle
          komşu etki merkeze göre küçük tutulur.
        """
        slots = self.SLOTS
        n = len(slots)
        smoothed = {s: dict(results[s]) for s in slots}

        for i, curr in enumerate(slots):
            prev = slots[(i - 1) % n]
            nxt = slots[(i + 1) % n]

            curr_has_data = results[curr]['ISF'] is not None
            if results[curr].get('reference_used') and curr_has_data:
                # Referansla büzülmüş slot: komşu karışımı Bayesyen birleşimi bozar
                continue
            if results[curr].get('data_tier') == 'initial_only' and curr_has_data:
                # Yalnızca doktor referansı var: komşularla karıştırma (referans bozulmasın)
                continue
            prev_isf = results[prev]['ISF']
            nxt_isf = results[nxt]['ISF']

            if curr_has_data:
                # Katman 2: Kendi verisine güven, komşuları hafifçe ekle
                curr_isf = results[curr]['ISF']
                neighbor_isf = np.nanmean([
                    x for x in [prev_isf, nxt_isf] if x is not None
                ])
                if not np.isnan(neighbor_isf):
                    smoothed[curr]['ISF'] = (0.70 * curr_isf + 0.30 * neighbor_isf)
                # CS smoothing
                curr_cs = results[curr].get('CS')
                prev_cs = results[prev].get('CS')
                nxt_cs = results[nxt].get('CS')
                valid_cs = [x for x in [prev_cs, nxt_cs] if x is not None]
                if curr_cs is not None and valid_cs:
                    smoothed[curr]['CS'] = (0.70 * curr_cs + 0.30 * np.mean(valid_cs))

            else:
                # Katman 3: Tamamen komşulardan doldur, Conf düşür
                valid_isf = [x for x in [prev_isf, nxt_isf] if x is not None]
                if valid_isf:
                    smoothed[curr]['ISF'] = float(np.mean(valid_isf))
                    smoothed[curr]['CS'] = float(np.nanmean([
                        results[s].get('CS') for s in [prev, nxt]
                        if results[s].get('CS') is not None
                    ]))
                    # Komşudan geldi — Conf penaltısı
                    smoothed[curr]['Conf'] = results[curr].get('Conf', 0.2) * 0.6
                    smoothed[curr]['data_tier'] = 'interpolated'
                else:
                    # Hiç komşu veri de yok — başlangıç değerleri
                    init = self._get_initial_or_nan(curr)
                    smoothed[curr].update(init)

        return smoothed

    # ─────────────────────────────────────────────
    # Faz Yönetimi ve Finalizasyon
    # ─────────────────────────────────────────────

    def _finalize(self, results):
        """
        ICR hesaplar, faz durumunu günceller, çıktıyı hazırlar.
        """
        final = {}
        for slot in self.SLOTS:
            r = results[slot]
            isf = r.get('ISF')
            cs = r.get('CS')
            conf = r.get('Conf', 0.0)

            # ICR = ISF / CS (Walsh et al., 2003)
            if isf is not None and cs is not None and cs > 0:
                icr = isf / cs
            else:
                icr = None

            # Faz güncelle
            if conf >= CONF_THRESHOLDS['phase2_entry']:
                phase = CalibrationPhase.PHASE_2
            else:
                phase = CalibrationPhase.PHASE_1

            self._slot_state[slot]['phase'] = phase
            self._slot_state[slot]['Conf'] = conf

            final[slot] = {
                'ISF': round(isf, 2) if isf is not None else None,
                'CS': round(cs, 2) if cs is not None else None,
                'ICR': round(icr, 2) if icr is not None else None,
                'tau_min': round(r.get('tau_min', 90.0), 1),
                'Drift': round(r.get('Drift', 0.0), 3),
                'Conf': round(conf, 3),
                'phase': phase.value,
                'data_tier': r.get('data_tier', 'unknown'),
                'n_correction': r.get('n_correction', 0),
                'n_mixed': r.get('n_mixed', 0),
                # Sistem dışarıya parametreleri sadece Faz 2'de gösterir
                'visible': phase == CalibrationPhase.PHASE_2,
                'recalibrated': bool(r.get('recalibrated', False)),
            }
            # Doktor referansından ne kadar sapıldığı (yalnızca bilgi; doz önerisi değildir)
            ref = self._prior_for(slot)
            if ref:
                for key, val in (('ISF', isf), ('CS', cs)):
                    if ref.get(key) and val is not None:
                        d = (val - ref[key]) / ref[key]
                        final[slot][f'{key}_vs_ref'] = round(float(d), 3)
                        if abs(d) > DIVERGENCE_THRESHOLD and r.get('data_tier') in ('full', 'fallback'):
                            final[slot]['ref_divergence'] = True

        return final

    # ─────────────────────────────────────────────
    # Yardımcı Fonksiyonlar
    # ─────────────────────────────────────────────

    def _preprocess(self, df):
        """Kolon adı normalizasyonu ve temel tip dönüşümleri."""
        rename = {
            'cbg': 'glucose', 'CGM': 'glucose',
            'carbInput': 'carbs', 'carb': 'carbs',
            'insulin': 'bolus',
        }
        df = df.rename(columns=rename).copy()
        df['glucose'] = pd.to_numeric(df.get('glucose', np.nan), errors='coerce')
        df['bolus'] = pd.to_numeric(df.get('bolus', 0), errors='coerce').fillna(0)
        df['carbs'] = pd.to_numeric(df.get('carbs', 0), errors='coerce').fillna(0)

        if 'slot' not in df.columns:
            if isinstance(df.index, pd.DatetimeIndex):
                hours = df.index.hour
            elif 'timestamp' in df.columns:
                hours = pd.to_datetime(df['timestamp']).dt.hour
            else:
                hours = pd.Series(np.zeros(len(df), dtype=int))
            df['slot'] = hours.map(self._hour_to_slot)

        return df

    def _filter_outliers(self, df):
        """
        Aşırı bolus ve karbonhidrat değerlerini temizler.
        Q95 üzerindeki değerler 0'a çekilir — silinmez, işaretlenir.
        """
        df = df.copy()
        for col in ['bolus', 'carbs']:
            if col in df.columns:
                nonzero = df[df[col] > 0][col]
                if len(nonzero) > 10:
                    q95 = nonzero.quantile(0.95)
                    df.loc[df[col] > q95, col] = 0
        return df

    def _extract_isf_samples(self, df):
        """Drift alarm kontrolü için ISF örnekleri çıkarır."""
        events = self._extract_correction_bolus_events(df)
        if not events:
            return []
        return [abs(e['delta_g_nadir']) / e['bolus'] for e in events
                if e['bolus'] > 0]

    def _get_initial_or_nan(self, slot):
        """Başlangıç parametrelerini döndürür. Yoksa None."""
        init = self.initial_params.get(slot, {})
        return {
            'ISF': init.get('ISF'),
            'CS': init.get('CS'),
            'ICR': None,
            'tau_min': init.get('tau_min', 90.0),
            'Drift': 0.0,
            'Conf': (conf_from_se(prior_sd(init, 'ISF', self._effective_source(slot)))
                     if (self.conf_mode == 'posterior' and init.get('ISF'))
                     else self.initial_conf * 0.5),  # legacy: Katman 3 penaltısı
            'data_tier': 'initial_only',
            'n_correction': 0,
            'n_mixed': 0,
        }

    def _prior_for(self, slot):
        """Slotun doktor/kişi referansı ({'ISF','CS',...}); yoksa None."""
        p = self.initial_params.get(slot)
        return p if p and (p.get('ISF') or p.get('CS')) else None

    def _effective_source(self, slot):
        """Referansın güvenilirlik kaynağı; slot bazında geçersiz kılınabilir."""
        p = self.initial_params.get(slot, {})
        return p.get('source', self.initial_source)

    def _get_initial_cs(self, slot):
        """Slot için başlangıç CS değeri. Yoksa klinik ortalama."""
        return self.initial_params.get(slot, {}).get('CS', 3.0)

    def _load_initial_params(self):
        """Başlangıç parametrelerini slot state'e yükler."""
        for slot, params in self.initial_params.items():
            if slot in self._slot_state:
                if 'ISF' in params:
                    self._slot_state[slot]['ISF'] = params['ISF']
                if 'CS' in params:
                    self._slot_state[slot]['CS'] = params['CS']

    @staticmethod
    def _hour_to_slot(h):
        if 6 <= h < 11: return "Morning"
        elif 11 <= h < 16: return "Afternoon"
        elif 16 <= h < 23: return "Evening"
        else: return "Night"
