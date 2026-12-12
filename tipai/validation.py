"""
validation.py — Sentetik veride parametre geri kazanım testi
=============================================================
Gerçek ISF/CS bilinen sentetik CGM üretir ve çözücünün bunları ne kadar
geri bulduğunu, Conf skorunun hatayla ilişkisini ölçer.

ÖNEMLİ SINIRLAR
  * Simülatör, çözücünün varsaydığı yapıya (gamma insülin eğrisi, gamma
    karbonhidrat emilimi) yakındır. Bu "en iyi durum" testidir: burada
    başarısız olan bir çözücü gerçek veride de başarısız olur, ama burada
    başarılı olması gerçek veride doğru olduğunu GÖSTERMEZ.
  * "mismatch" senaryosu insülin/karbonhidrat eğrilerini bilerek farklı
    üretir; modelin yanlış varsayımına dayanıklılığı yoklar.
  * Davranış parametreleri (öğün saatleri, doz kapsamı, düzeltme kuralları)
    ve gürültü düzeyleri bu dosyada tanımlanmış varsayımlardır; belirli bir
    hastadan veya literatürden alınmış değerler değildir.
"""

import numpy as np
import pandas as pd
from scipy.stats import gamma

from .preprocessing import preprocess_base
from .solver import ParameterSolver

SLOTS = ["Morning", "Afternoon", "Evening", "Night"]
STEPS_PER_DAY = 288


def _hour_to_slot(h):
    if 6 <= h < 11:
        return "Morning"
    if 11 <= h < 16:
        return "Afternoon"
    if 16 <= h < 23:
        return "Evening"
    return "Night"


def _curve(duration_min, peak_min, dt=5):
    t = np.linspace(0, duration_min, int(duration_min / dt))
    c = gamma.pdf(t, a=3.0, scale=peak_min / 2.0)
    return c / c.sum()


SCENARIOS = {
    # gürültüsüz, ortalamaya dönüş yok, çözücünün varsaydığı eğriler
    "ideal":    dict(noise=0.0, reversion=0.0, ins_peak=75, carb_tau=70),
    # CGM gürültüsü + hepatik ortalamaya dönüş
    "noisy":    dict(noise=4.0, reversion=0.01, ins_peak=75, carb_tau=70),
    # gürültü + yanlış varsayım (gerçek eğriler çözücününkinden farklı)
    "mismatch": dict(noise=4.0, reversion=0.01, ins_peak=55, carb_tau=45),
}


# Davranış profilleri (varsayım): öğün saatleri ve günlük plansız glukoz yükselmesi sayısı.
# "regular": sık öğün (6 saatlik karbonhidratsız pencere yok); "spaced": öğünler arası uzun boşluk.
BEHAVIORS = {
    "regular": dict(meals=[(7.5, 30, 70), (12.5, 40, 90), (19.0, 40, 90)], excursions=1.0),
    "spaced":  dict(meals=[(7.0, 30, 70), (14.5, 40, 90), (21.0, 30, 70)], excursions=1.0),
}


def draw_truth(rng):
    """Slot başına gerçek ISF (mg/dL/U), ICR (g/U) ve CS = ISF/ICR (mg/dL/g)."""
    truth = {}
    for s in SLOTS:
        isf = rng.uniform(20, 60)
        icr = rng.uniform(8, 15)
        truth[s] = dict(ISF=isf, ICR=icr, CS=isf / icr)
    return truth


def simulate(truth, days=60, scenario="noisy", seed=0, behavior="regular"):
    """Ham CSV formatında (cbg, carbInput, bolus) 5 dakikalık sentetik veri üretir."""
    p = SCENARIOS[scenario]
    b = BEHAVIORS[behavior]
    rng = np.random.default_rng(seed)
    n = days * STEPS_PER_DAY
    ins_curve = _curve(300, p["ins_peak"])
    carb_curve = _curve(p["carb_tau"] * 2.5, p["carb_tau"])

    bolus = np.zeros(n)
    carbs = np.zeros(n)
    # öğünler: saat ve ortalama karbonhidrat (varsayım), karbonhidrat 20–90 g
    for d in range(days):
        for hour, lo, hi in b["meals"]:
            i = d * STEPS_PER_DAY + int((hour + rng.normal(0, 0.5)) * 12)
            c = rng.uniform(lo, hi)
            slot = _hour_to_slot(int(hour))
            coverage = rng.uniform(0.5, 1.2)  # eksik/fazla doz: yüksek ve düşük sonuçlar üretir
            if 0 <= i < n:
                carbs[i] += c
                bolus[i] += round(c / truth[slot]["ICR"] * coverage * 2) / 2
        if rng.random() < 0.4:  # atıştırmalık
            i = d * STEPS_PER_DAY + int(rng.uniform(9, 22) * 12)
            c = rng.uniform(15, 35)
            slot = _hour_to_slot(int(i % STEPS_PER_DAY / 12))
            if i < n:
                carbs[i] += c
                bolus[i] += round(c / truth[slot]["ICR"] * 2) / 2

    # plansız yükselmeler (stres, hastalık, atlanan doz gibi modellenmemiş etkiler): 1 saatte +40..+100 mg/dL
    bump = np.zeros(n)
    for _ in range(int(days * b["excursions"])):
        i = int(rng.integers(0, n - 24))
        bump[i:i + 12] += rng.uniform(40, 100) / 12.0

    g = np.zeros(n)
    g[0] = 120.0
    ins_act = np.zeros(n + len(ins_curve))
    carb_act = np.zeros(n + len(carb_curve))
    last_corr = -10**9
    for t in range(n - 1):
        slot = _hour_to_slot(int(t % STEPS_PER_DAY / 12))
        # kural tabanlı düzeltme dozu: yüksekse, yakında öğün yoksa, 3 saatte bir
        near_carb = carbs[max(0, t - 36): t + 36].sum() > 5 or t + 36 < n and carbs[t:t + 36].sum() > 5
        if g[t] > 170 and not near_carb and t - last_corr > 36 and bolus[t] == 0:
            dose = round((g[t] - 120) / truth[slot]["ISF"] * 2) / 2
            if dose >= 0.5:
                bolus[t] += dose
                last_corr = t
        if bolus[t] > 0:
            ins_act[t:t + len(ins_curve)] += bolus[t] * ins_curve
        if carbs[t] > 0:
            carb_act[t:t + len(carb_curve)] += carbs[t] * carb_curve
        dg = (-truth[slot]["ISF"] * ins_act[t]
              + truth[slot]["CS"] * carb_act[t]
              + p["reversion"] * (110.0 - g[t])
              + bump[t]
              + rng.normal(0, 1.0))  # fizyolojik rastgele yürüyüş
        g[t + 1] = np.clip(g[t] + dg, 40, 400)

    cbg = g + rng.normal(0, p["noise"], n) if p["noise"] else g
    return pd.DataFrame({"cbg": np.round(cbg), "carbInput": carbs, "bolus": bolus})


def evaluate(truth, raw, **solver_kwargs):
    """Çözücüyü çalıştırır, slot başına gerçek ve tahmin değerlerini döndürür."""
    res = ParameterSolver(**solver_kwargs).analyze(preprocess_base(raw))
    rows = []
    for s in SLOTS:
        r = res[s]
        rows.append(dict(
            slot=s,
            isf_true=truth[s]["ISF"], cs_true=truth[s]["CS"],
            isf_est=r.get("ISF"), cs_est=r.get("CS"),
            conf=r.get("Conf"), visible=r.get("visible"),
            n_corr=r.get("n_correction"), n_mixed=r.get("n_mixed"),
            tier=r.get("data_tier"),
        ))
    return pd.DataFrame(rows)


def run_study(scenarios=("ideal", "noisy", "mismatch"), behaviors=("regular", "spaced"), n_sims=20, days=60, seed=0, **solver_kwargs):
    """Çok sayıda rastgele 'hasta' üzerinde geri kazanım hatasını toplar."""
    out = []
    for sc in scenarios:
        for bh in behaviors:
            for k in range(n_sims):
                rng = np.random.default_rng(seed * 10_000 + k)
                truth = draw_truth(rng)
                raw = simulate(truth, days=days, scenario=sc, seed=seed * 10_000 + k, behavior=bh)
                df = evaluate(truth, raw, **solver_kwargs)
                df["scenario"], df["behavior"], df["sim"] = sc, bh, k
                out.append(df)
    d = pd.concat(out, ignore_index=True)
    d["isf_rel_err"] = (d["isf_est"].astype(float) - d["isf_true"]) / d["isf_true"]
    d["cs_rel_err"] = (d["cs_est"].astype(float) - d["cs_true"]) / d["cs_true"]
    return d
