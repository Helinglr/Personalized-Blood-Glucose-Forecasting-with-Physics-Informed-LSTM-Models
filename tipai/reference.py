"""
reference.py — Doktor referans değerleri ve Bayesyen büzülme
=============================================================
Doktorun (veya kişinin kendi) verdiği slot bazlı ISF/CS değerleri,
veriden gelen tahmine karşı bir ÖNSEL (prior) olarak kullanılır.

Yöntem (basit normal-normal büzülme, log uzayında):
    önsel   : log m0,  sapma s0   (referansın ne kadar güvenilir olduğu)
    veri    : log m_d, sapma s_d  (bootstrap ile tahmin edilir)
    sonsul  : kesinlik ağırlıklı ortalama, 1/s² = 1/s0² + 1/s_d²

Veri azken tahmin referansa yakın kalır; veri arttıkça (s_d küçüldükçe) veriye kayar.

DÜRÜST NOT: Bu, literatürdeki tam fizyolojik Bayesyen modellerin (örn. Haidar 2013,
Visentin 2016) uygulaması DEĞİL; onlardan esinlenen basit bir mühendislik seçimidir.
Aşağıdaki sapma değerleri (REFERENCE_REL_SD) literatürden alınmadı, bizim varsayımımızdır
ve sentetik doğrulamada (scripts/validate_solver.py) sınanır. Bkz. docs/LITERATUR.md.

TipAI doz ÖNERMEZ. Bu modül yalnızca parametre tahmini ve belirsizliğiyle ilgilenir.
"""

import numpy as np

# Referansın göreli (log) belirsizliği — kaynağa göre. BİZİM VARSAYIMIMIZ.
REFERENCE_REL_SD = {
    'doctor_monitored': 0.15,   # doktor aylarca izlemiş
    'doctor_estimate':  0.25,   # doktor tahmini
    'self_monitored':   0.25,
    'rule_1800':        0.50,   # formül (TDD tabanlı) — bkz. walsh_reference
}

# Referanstan bu kadar (göreli) sapan tahmin için kullanıcıya "doktorunuzla paylaşın" uyarısı.
# BİZİM SEÇİMİMİZ; Walsh 2011'in 1500–2200 aralığı yaklaşık ±%20 civarı bir bant ima eder.
DIVERGENCE_THRESHOLD = 0.30


def walsh_reference(tdd_units, weight_kg, isf_constant=1960.0):
    """
    Doktor değeri yokken TDD'den yedek referans (Walsh, Roberts, Bailey 2011).

        düzeltme faktörü (ISF, mg/dL/U) = 1960 / TDD
        karbonhidrat faktörü (ICR, g/U) = 5.7 × kilo(kg) / TDD
        CS (mg/dL/g)                    = ISF / ICR

    Makale yetişkin T1D (veya insülin kullanan T2D) için ve iyi kontrollü bir alt
    küme üzerinden türetilmiştir; 1960 sabiti ~1500 (yüksek ortalama glukoz) ile
    ~2200 (normale yakın) arasında oynayabilir; yazarlar prospektif doğrulama
    gerektiğini belirtiyor. Çocuklarda GEÇERLİ SAYILMAZ.

    Döndürür: {'ISF', 'ICR', 'CS', 'source'} — bütün slotlara aynı değer uygulanır
    (formül slot bilmez).
    """
    if tdd_units <= 0 or weight_kg <= 0:
        raise ValueError("TDD ve kilo pozitif olmalı")
    isf = isf_constant / tdd_units
    icr = 5.7 * weight_kg / tdd_units
    return {'ISF': isf, 'ICR': icr, 'CS': isf / icr, 'source': 'rule_1800'}


def make_reference(per_slot=None, **same_for_all):
    """
    Slot bazlı referans sözlüğü kurar.

        make_reference({'Morning': {'ISF': 30, 'CS': 3.0}, ...})
        make_reference(ISF=35, CS=3.2)            # tüm slotlara aynı
    İsteğe bağlı: slot başına 'ISF_sd' / 'CS_sd' (göreli belirsizlik).
    """
    slots = ["Morning", "Afternoon", "Evening", "Night"]
    if per_slot:
        return {s: dict(per_slot[s]) for s in slots if s in per_slot}
    return {s: dict(same_for_all) for s in slots}


def prior_sd(params, key, source):
    """Bir parametrenin önsel göreli sapması: slot ayarı > kaynak varsayılanı."""
    sd = params.get(f'{key}_sd')
    if sd is None:
        sd = REFERENCE_REL_SD.get(source, 0.25)
    return float(max(sd, 0.02))


def shrink(data_est, data_se, prior_mean, prior_rel_sd):
    """
    Log uzayında normal-normal birleştirme.

    data_est, data_se : veri tahmini ve log-ölçekte standart hatası (bootstrap)
    prior_mean        : referans değer (pozitif)
    prior_rel_sd      : referansın log-ölçekte belirsizliği

    Döndürür: (sonsul_ortalama, sonsul_log_se)
    """
    s0 = max(prior_rel_sd, 1e-3)
    if prior_mean is None or not np.isfinite(prior_mean) or prior_mean <= 0:
        return data_est, data_se
    if data_est is None or not np.isfinite(data_est) or data_est <= 0 \
            or data_se is None or not np.isfinite(data_se):
        return float(prior_mean), float(s0)
    sd = max(data_se, 0.02)  # bootstrap'ın aşırı iyimser küçük çıkmasına karşı taban
    w0, wd = 1.0 / s0 ** 2, 1.0 / sd ** 2
    mu = (w0 * np.log(prior_mean) + wd * np.log(data_est)) / (w0 + wd)
    return float(np.exp(mu)), float(np.sqrt(1.0 / (w0 + wd)))


def conf_from_se(log_se, scale=0.25):
    """
    Log-ölçekli standart hatadan [0,1] Conf. se=0.1 → ~0.67, se=0.25 → ~0.37.
    scale BİZİM SEÇİMİMİZ; Conf'un gerçek hatayı ne kadar izlediği
    scripts/validate_solver.py ile ölçülür (Spearman, kapsama).
    """
    return float(np.exp(-max(log_se, 0.0) / scale))


def bootstrap_log_se(estimate_fn, n_items, n_boot=60, rng=None):
    """
    Olay indeksleri üzerinde bootstrap; estimate_fn(idx) -> sayı (veya NaN).
    Döndürür: log-ölçekli standart sapma (NaN/geçersizler atılır; <10 geçerse NaN).
    """
    rng = rng or np.random.default_rng(0)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_items, n_items)
        v = estimate_fn(idx)
        if v is not None and np.isfinite(v) and v > 0:
            vals.append(np.log(v))
    if len(vals) < 10:
        return np.nan
    return float(np.std(vals, ddof=1))
