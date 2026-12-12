"""Doktor referansı, Conf kalibrasyonu ve yeniden kalibrasyon deneyi (sentetik veri).
Depo kökünden:  python scripts/validate_reference.py      (yaklaşık 6–8 dakika, 2 çekirdek)
Çıktı: docs/VALIDATION_REFERANS.md

SINIRLAR (tipai/validation.py başlığındaki gibi): simülatörü ve "doktor hatası" dağılımını
biz varsaydık. Sonuçlar gerçek hasta doğruluğunu göstermez; yöntemleri birbiriyle kıyaslar.
"""
import os
import sys
import warnings
from multiprocessing import Pool

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tipai.preprocessing import preprocess_base  # noqa: E402
from tipai.solver import ParameterSolver  # noqa: E402
from tipai.validation import SLOTS, draw_truth, evaluate, simulate  # noqa: E402

N_SIMS, DAYS = 20, 60
SCEN = [("noisy", "regular"), ("noisy", "spaced"), ("mismatch", "regular"), ("mismatch", "spaced")]

# (ad, çözücü argümanları, referans sapması sd, referans yanlılığı)
CONFIGS = [
    ("A  eski Conf, referans yok",             dict(conf_mode="legacy"), None, 0.0),
    ("B  yeni Conf, referans yok",             dict(conf_mode="posterior"), None, 0.0),
    ("C  eski Conf, referans var (sd 0.2)",    dict(conf_mode="legacy"), 0.2, 0.0),
    ("D  yeni Conf, referans var (sd 0.2)",    dict(conf_mode="posterior"), 0.2, 0.0),
    ("E  yeni Conf, referans +%35 yanlı",      dict(conf_mode="posterior"), 0.2, 0.3),
    ("F  yeni Conf, ref yok, karb-pencere ±2s", dict(conf_mode="posterior", carb_free_steps=24), None, 0.0),
    ("G  yeni Conf, ref yok, karb-pencere ±1.5s", dict(conf_mode="posterior", carb_free_steps=18), None, 0.0),
]


def one(args):
    ci, sc, bh, k = args
    name, kw, ref_sd, bias = CONFIGS[ci]
    tr = draw_truth(np.random.default_rng(k))
    raw = simulate(tr, DAYS, sc, k, bh)
    kws = dict(kw)
    if ref_sd is not None:
        r2 = np.random.default_rng(1000 + k)
        kws["initial_params"] = {s: {"ISF": tr[s]["ISF"] * np.exp(r2.normal(bias, ref_sd)),
                                     "CS": tr[s]["CS"] * np.exp(r2.normal(bias, ref_sd))} for s in SLOTS}
        kws["initial_source"] = "doctor_estimate"
        ref = kws["initial_params"]
    else:
        ref = None
    d = evaluate(tr, raw, **kws)
    d["cfg"], d["scenario"], d["behavior"], d["sim"] = name, sc, bh, k
    if ref is not None:
        d["isf_ref_err"] = [abs(ref[s]["ISF"] - tr[s]["ISF"]) / tr[s]["ISF"] for s in SLOTS]
        d["cs_ref_err"] = [abs(ref[s]["CS"] - tr[s]["CS"]) / tr[s]["CS"] for s in SLOTS]
    return d


def recal_one(k):
    """Gerçek ISF/CS 40. günde değişir (ISF ×0.7, CS ×0.85). Yeni gerçeğe göre hata."""
    A = draw_truth(np.random.default_rng(k))
    B = {s: dict(ISF=A[s]["ISF"] * 0.7, ICR=A[s]["ICR"], CS=A[s]["CS"] * 0.85) for s in SLOTS}
    raw = pd.concat([simulate(A, 40, "noisy", k, "regular"), simulate(B, 20, "noisy", 5000 + k, "regular")],
                    ignore_index=True)
    df = preprocess_base(raw)
    rows = []
    r2 = np.random.default_rng(2000 + k)
    old_ref = {s: {"ISF": A[s]["ISF"] * np.exp(r2.normal(0, .2)), "CS": A[s]["CS"] * np.exp(r2.normal(0, .2))} for s in SLOTS}
    new_ref = {s: {"ISF": B[s]["ISF"] * np.exp(r2.normal(0, .2)), "CS": B[s]["CS"] * np.exp(r2.normal(0, .2))} for s in SLOTS}

    def score(res, name):
        for s in SLOTS:
            if res[s]["ISF"] is None:
                continue
            rows.append(dict(yontem=name, slot=s,
                             isf_hata=abs(res[s]["ISF"] - B[s]["ISF"]) / B[s]["ISF"],
                             cs_hata=abs(res[s]["CS"] - B[s]["CS"]) / B[s]["CS"], conf=res[s]["Conf"]))

    # 1) eski doktor değeriyle, hiç yeniden kalibrasyon yok
    sv = ParameterSolver(initial_params=old_ref, initial_source="doctor_estimate")
    score(sv.analyze(df), "1 yeniden kalibrasyon yok (eski referans)")
    # 2) yalnızca son 14 gün, referans kaldırılır
    sv = ParameterSolver(initial_params=old_ref, initial_source="doctor_estimate")
    sv.request_recalibration(keep_days=14)
    score(sv.analyze(df), "2 son 14 gün, referanssız")
    # 3) son 14 gün + doktorun yeni referansı
    sv = ParameterSolver(initial_params=old_ref, initial_source="doctor_estimate")
    sv.request_recalibration(keep_days=14, new_reference=new_ref, new_source="doctor_estimate")
    score(sv.analyze(df), "3 son 14 gün + yeni doktor referansı")
    return pd.DataFrame(rows)


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out)


def summarize(d):
    rows = []
    for name, g in d.groupby("cfg", sort=False):
        g = g.copy()
        g["ae"] = ((g.isf_est.astype(float) - g.isf_true) / g.isf_true).abs()
        g["ce"] = ((g.cs_est.astype(float) - g.cs_true) / g.cs_true).abs()
        f = g.dropna(subset=["ae"])
        vis = f[f.conf >= 0.60]
        rows.append({
            "yöntem": name, "slot": len(g), "ISF üretilen": round(len(f) / len(g), 2),
            "ISF medyan hata": round(f.ae.median(), 3), "CS medyan hata": round(f.ce.median(), 3),
            "ISF hata>%30": round((f.ae > .3).mean(), 2), "CS hata>%30": round((f.ce > .3).mean(), 2),
            "Spearman Conf~ISF hata": round(f[["conf", "ae"]].corr("spearman").iloc[0, 1], 2),
            "Spearman Conf~CS hata": round(f[["conf", "ce"]].corr("spearman").iloc[0, 1], 2),
            "Conf≥0.6 oranı": round(len(vis) / len(f), 2),
            "Conf≥0.6: ISF hata>%30": round((vis.ae > .3).mean(), 2) if len(vis) else None,
            "Conf≥0.6: CS hata>%30": round((vis.ce > .3).mean(), 2) if len(vis) else None,
        })
    return pd.DataFrame(rows)


def main():
    jobs = [(ci, sc, bh, k) for ci in range(len(CONFIGS)) for sc, bh in SCEN for k in range(N_SIMS)]
    with Pool(2) as p:
        d = pd.concat(p.map(one, jobs, chunksize=4), ignore_index=True)
        rc = pd.concat(p.map(recal_one, range(N_SIMS)), ignore_index=True)
    d.to_csv(os.path.join(ROOT, "docs", "validation_reference_raw.csv"), index=False)
    t1 = summarize(d)
    ref_err = d[d.cfg.str.startswith("D")][["isf_ref_err", "cs_ref_err"]].median().round(3)
    t2 = rc.groupby("yontem").agg(slot=("slot", "size"), ISF_medyan_hata=("isf_hata", "median"),
                                  CS_medyan_hata=("cs_hata", "median"),
                                  ISF_hata_30_ustu=("isf_hata", lambda x: (x > .3).mean())).round(3).reset_index()
    text = f"""# Doktor referansı, Conf ve yeniden kalibrasyon (sentetik doğrulama)

Bu dosya `scripts/validate_reference.py` ile üretilir. {N_SIMS} sanal hasta × 4 senaryo/davranış kombinasyonu
(noisy/mismatch × regular/spaced) × {DAYS} gün, her yöntem için {N_SIMS * len(SCEN)} hasta, hasta başına 4 slot.

**Sınır:** simülatörü, doktor hatası dağılımını (log-normal, sd 0.2) ve her eşiği biz varsaydık.
Sonuçlar yöntemleri birbiriyle kıyaslar; gerçek hasta doğruluğu DEĞİLDİR. Gerçek veriyle ayrıca doğrulanmalı.
Referans değerlerinin kendi medyan hatası (D yönteminde): ISF {ref_err['isf_ref_err']}, CS {ref_err['cs_ref_err']}.

## 1. Yöntem karşılaştırması

{md(t1)}

Ham veri: `docs/validation_reference_raw.csv`.

## 2. Yeniden kalibrasyon (40. günde gerçek ISF ×0.7, CS ×0.85 olur; hata yeni gerçeğe göre)

{md(t2)}
"""
    open(os.path.join(ROOT, "docs", "VALIDATION_REFERANS.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
