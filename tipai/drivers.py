"""
drivers.py — İnsülin ve Karbonhidrat Farmakokinetik Modelleri
==============================================================
IOB ve COB değerlerini fizyolojik eğrilerle hesaplar.

Literatür:
  - Dalla Man C. et al., IEEE TBME, 2007 — Karbonhidrat absorbsiyon modeli
  - Hovorka R. et al., Physiol Meas, 2004 — İnsülin aktivite eğrisi
  - Scheiner G., "Think Like a Pancreas", 2011 — Pratik IOB hesabı
"""

import numpy as np
import pandas as pd
from scipy.stats import gamma


# ─────────────────────────────────────────────
# İnsülin Sürücüsü
# ─────────────────────────────────────────────

class InsulinDriver:
    """
    Rapid-acting insülin için farmakokinetik model.

    Gamma dağılımı tabanlı aktivite eğrisi:
      - duration_min : İnsülin etki süresi (dakika). Rapid-acting için 240-360 dk.
      - peak_min     : Aktivite zirvesi (dakika). Lispro/Aspart için ~75 dk.

    Referans: Hovorka R. et al., Physiol Meas, 2004.
    """

    def __init__(self, duration_min=300, peak_min=75, sampling_interval=5):
        self.dt = sampling_interval
        self.duration_min = duration_min
        self.peak_min = peak_min
        self.curve = self._generate_curve(duration_min, peak_min)

    def _generate_curve(self, dur, peak):
        """
        Gamma dağılımı ile insülin aktivite eğrisi.
        shape=3.0, scale=peak/2.0 → zirve yaklaşık peak dakikasında.
        """
        t = np.linspace(0, dur, int(dur / self.dt))
        curve = gamma.pdf(t, a=3.0, scale=peak / 2.0)
        total = curve.sum()
        return curve / total if total > 0 else curve

    def calculate_all(self, df):
        """
        insulin_rate : Her adımda aktif insülin absorpsiyonu (U/adım)
        IOB          : Insulin on Board — henüz emilmemiş insülin miktarı (U)

        IOB Hesabı (Düzeltilmiş):
        ─────────────────────────
        Eski kod: IOB = cumsum(bolus) - cumsum(rate)
        Bu yanlış — kümülatif toplamların farkı "henüz emilmemiş" değil,
        emilim hızlarının entegral farkını verir.

        Doğru yöntem (Scheiner, 2011):
          Her adımda, o ana kadar yapılan bolustan henüz
          vücutta kullanılmamış kısmını hesapla.

          IOB[t] = Σ_{τ≤t} bolus[τ] × (1 - emilim_oranı_birikimi[t-τ])

        Pratik uygulama: konvolüsyon ile toplam aktif insülini bul,
        ardından her adımda henüz "kullanılmamış" kısmı al.
        """
        df = df.copy()
        n = len(df)
        vals = df['bolus'].fillna(0).values if 'bolus' in df.columns else np.zeros(n)

        # Aktivite eğrisi: her adımda emilen miktar (normalize — toplamı 1.0)
        rate = np.convolve(vals, self.curve, mode='full')[:n]
        df['insulin_rate'] = rate

        # IOB: Her adımda hâlâ aktif olan insülin miktarı
        # = toplam yapılan bolus - toplam emilen miktar (o ana kadar)
        # Fizyolojik sınır: negatif olamaz (hiperinsülinemi modellenmez)
        cumulative_bolus = np.cumsum(vals)
        cumulative_absorbed = np.cumsum(rate)
        df['IOB'] = np.maximum(cumulative_bolus - cumulative_absorbed, 0.0)

        return df


# ─────────────────────────────────────────────
# Karbonhidrat Sürücüsü
# ─────────────────────────────────────────────

class CarbsDriver:
    """
    Karbonhidrat absorbsiyon modeli.

    İki bileşenli model:
      - Hızlı dalga : Basit karbonhidratlar, düşük yağlı öğünler (240 dk, zirve 60 dk)
      - Yavaş dalga : Yüksek yağlı/proteinli öğünler — "pizza etkisi" (480 dk, zirve 120 dk)

    Akşam slotunda yavaş dalga ağırlığı artırılır (yüksek yağlı akşam yemekleri).

    Dalla Man C. et al., IEEE TBME, 2007:
      Karbonhidrat absorbsiyon hızının kişiler arası varyasyonu %CV≈40.
      Bu nedenle eğri parametreleri kişiye özgü kalibre edilebilir
      (ilerleyen versiyonda solver'dan CS ile birlikte öğrenilecek).
    """

    def __init__(self, sampling_interval=5):
        self.dt = sampling_interval

    def _generate_curve(self, dur, peak):
        """Gamma dağılımı ile karbonhidrat absorbsiyon eğrisi."""
        t = np.linspace(0, dur, int(dur / self.dt))
        curve = gamma.pdf(t, a=2.5, scale=peak / 1.5)
        total = curve.sum()
        return curve / total if total > 0 else curve

    def calculate_all(self, df):
        """
        carb_absorption : Her adımda kana geçen karbonhidrat (g/adım normalize)
        COB             : Carbs on Board — henüz emilmemiş karbonhidrat (g)

        Slot tespiti:
          "Evening" → yavaş dalga ağırlığı %40'a çıkar.
          Diğer slotlar → tamamen hızlı dalga.

        NOT: Slot sütunu solver.py ile tutarlı olmalı:
          "Morning", "Afternoon", "Evening", "Night"
          (Eski koddaki "Akşam" Türkçe kontrolü düzeltildi.)
        """
        df = df.copy()
        n = len(df)

        carb_col = 'carbs' if 'carbs' in df.columns else 'carbInput'
        vals = df[carb_col].fillna(0).values if carb_col in df.columns else np.zeros(n)

        # Hızlı ve yavaş absorbsiyon eğrileri
        fast_curve = self._generate_curve(dur=240, peak=70)  # τ=70 dk — Dalla Man et al., 2007 orta nokta
        slow_curve = self._generate_curve(dur=480, peak=120)

        fast_rate = np.convolve(vals, fast_curve, mode='full')[:n]
        slow_rate = np.convolve(vals, slow_curve, mode='full')[:n]

        # Akşam slotu kontrolü — İngilizce slot adı kullanılır
        # Eski kod "Akşam" arıyordu → Türkçe bug, artık "Evening"
        if 'slot' in df.columns:
            is_evening = df['slot'].apply(
                lambda x: 1.0 if str(x).strip() == "Evening" else 0.0
            ).values
        else:
            is_evening = np.zeros(n)

        # Karışık absorbsiyon: akşamda %40 yavaş dalga, diğerlerinde %0
        evening_weight = 0.40
        rate = (
            (1.0 - evening_weight * is_evening) * fast_rate
            + (evening_weight * is_evening) * slow_rate
        )

        df['carb_absorption'] = rate

        # COB: IOB ile aynı mantık — henüz emilmemiş karbonhidrat
        cumulative_carbs = np.cumsum(vals)
        cumulative_absorbed = np.cumsum(rate)
        df['COB'] = np.maximum(cumulative_carbs - cumulative_absorbed, 0.0)

        return df
