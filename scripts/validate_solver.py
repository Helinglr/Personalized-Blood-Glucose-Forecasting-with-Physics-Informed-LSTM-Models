"""Çözücü geri kazanım çalışması. Depo kökünden:  python scripts/validate_solver.py

Sentetik veride (gerçek ISF/CS bilinen) çözücünün ne kadar doğru olduğunu ölçer ve
docs/VALIDATION.md dosyasını yeniden üretir. Süre: yaklaşık 2–3 dakika.
Sınırlar için tipai/validation.py başlığına bakın: sonuçlar gerçek hasta doğruluğunu göstermez.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tipai.drivers import InsulinDriver  # noqa: E402
from tipai.preprocessing import preprocess_base  # noqa: E402
from tipai.solver import ParameterSolver  # noqa: E402
from tipai.validation import SLOTS, draw_truth, run_study, simulate  # noqa: E402

N_SIMS, DAYS = 20, 60


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out)


def iob_experiment():
    rows = []
    for bh in ("regular", "spaced"):
        for k in range(N_SIMS):
            tr = draw_truth(np.random.default_rng(k))
            base = preprocess_base(simulate(tr, DAYS, "noisy", k, bh))
            variants = {"IOB sütunu yok (pipeline'ın şu anki hali)": base,
                        "IOB, InsulinDriver'dan": InsulinDriver().calculate_all(base.copy())}
            for name, df in variants.items():
                r = ParameterSolver(conf_mode='legacy').analyze(df)
                for s in SLOTS:
                    if r[s]["ISF"] is None or r[s]["data_tier"] != "full":
                        continue
                    rows.append(dict(v=name, n=1,
                                     cs=abs(r[s]["CS"] - tr[s]["CS"]) / tr[s]["CS"],
                                     isf=abs(r[s]["ISF"] - tr[s]["ISF"]) / tr[s]["ISF"]))
    x = pd.DataFrame(rows)
    return x.groupby("v").agg(slot_sayısı=("n", "sum"), CS_medyan_hata=("cs", "median"),
                              ISF_medyan_hata=("isf", "median")).round(3).reset_index()


def main():
    d = run_study(n_sims=N_SIMS, days=DAYS, conf_mode='legacy')
    d["found"] = d.isf_est.notna()
    f = d[d.found].copy()
    f["ae"], f["ce"] = f.isf_rel_err.abs(), f.cs_rel_err.abs()

    t1 = d.groupby(["scenario", "behavior"]).agg(
        slot=("slot", "size"), ISF_bulundu=("found", "mean"),
        ISF_medyan_mutlak_hata=("isf_rel_err", lambda x: x.abs().median()),
        ISF_yanlilik=("isf_rel_err", "median"),
        CS_medyan_mutlak_hata=("cs_rel_err", lambda x: x.abs().median()),
    ).round(2).reset_index()

    rho_i = f[["conf", "ae"]].corr("spearman").iloc[0, 1]
    rho_c = f[["conf", "ce"]].corr("spearman").iloc[0, 1]
    f["Conf_aralığı"] = pd.cut(f.conf, [0, .3, .45, .6, .75, 1.0]).astype(str)
    t2 = f.groupby("Conf_aralığı").agg(
        slot=("ae", "size"), ISF_medyan_hata=("ae", "median"),
        ISF_hata_30_üstü=("ae", lambda x: (x > .3).mean()),
        CS_medyan_hata=("ce", "median"), CS_hata_30_üstü=("ce", lambda x: (x > .3).mean()),
    ).round(2).reset_index()
    v = f[f.visible == True]  # noqa: E712
    t3 = iob_experiment()

    text = f"""# Çözücü doğrulaması (sentetik veri)

*Bu dosya `python scripts/validate_solver.py` ile üretilir. Düzenlemeyin, betiği değiştirin.*

## Ne ölçüldü

Gerçek ISF ve CS değerleri bilinen sentetik CGM üretildi (`tipai/validation.py`), çözücü bunları ne kadar geri buldu. {N_SIMS} rastgele "hasta" × {DAYS} gün × 3 senaryo × 2 davranış profili = {len(d)//4} simülasyon, {len(d)} hasta-slotu.

- **ideal:** gürültüsüz, çözücünün varsaydığı eğriler
- **noisy:** CGM gürültüsü (SD 4 mg/dL), karaciğer etkisi, plansız glukoz yükselmeleri
- **mismatch:** noisy + gerçek insülin/karbonhidrat eğrileri çözücününkinden farklı (zirve 55 dk ve 45 dk, çözücü 75 ve 70 varsayar)
- **regular / spaced:** sık öğünlü / öğünler arası uzun boşluklu davranış

## Sınırlar (okumadan önce)

- Simülatör ve davranış varsayımları bana aittir; belirli bir hastadan veya yayından alınmadı. Sayılar gerçek hasta doğruluğu **değildir**.
- Simülatör çözücünün model yapısına yakındır (en iyi durum). Burada kötü çıkan bir şey gerçekte de kötüdür; burada iyi çıkan gerçekte iyi olmak zorunda değildir.
- ISF/CS gerçek aralıkları (ISF 20–60, ICR 8–15) kendi seçtiğim aralıklardır.

## 1. Geri kazanım hatası

"ISF_bulundu": çözücü bu slot için ISF üretebildi mi (üretemezse CS de başlangıç değerine düşer, tahmin edilmiş sayılmaz). Hatalar göreli ve mutlak değerdir, yalnızca ISF üretilen slotlar için medyan.

{md(t1)}

## 2. Conf skoru hatayı ayırt ediyor mu?

ISF üretilen {len(f)} slot için Conf ile mutlak hata arasındaki Spearman korelasyonu: **ISF {rho_i:.2f}, CS {rho_c:.2f}** (−1 olsaydı Conf hatayı mükemmel sıralardı, 0 ilişki yok demek).

{md(t2)}

Kullanıcıya **görünür** (Faz 2) {len(v)} slotta ISF hatası %30'un üstünde olanların oranı: **{(v.ae > .3).mean():.2f}**, %50'nin üstünde olanların oranı: **{(v.ae > .5).mean():.2f}**; CS hatası %30'un üstünde olanların oranı: **{(v.ce > .3).mean():.2f}**.

## 3. IOB sütunu etkisi

`pipeline.analyze_patient` çözücüyü `preprocess_base` çıktısıyla çağırır; bu çıktıda `IOB` sütunu yoktur, çözücü de bu durumda zirve anındaki IOB için `0,5 × yakın bolus` yaklaşımına düşer. InsulinDriver'dan hesaplanan IOB ile karşılaştırma (noisy senaryo, yalnızca `full` katmandaki slotlar):

{md(t3)}

## Okuma

Sayılar yukarıdadır; yorum ve önerilen işler `docs/DURUM.md` içindedir.
"""
    open(os.path.join(ROOT, "docs", "VALIDATION.md"), "w", encoding="utf-8").write(text)
    d.to_csv(os.path.join(ROOT, "docs", "validation_raw.csv"), index=False)
    print(text)


if __name__ == "__main__":
    main()
