"""
preprocessing.py — Ham CSV'den çözücü ve LSTM girdilerine
==========================================================
`preprocess_base`   : kolon adı normalizasyonu, temizlik, slot ve döngüsel zaman.
`preprocess_for_lstm`: çözücü çıktısını (ISF, CS, ICR, Conf) satırlara ekler,
                      IOB/COB hesaplar, özellikleri ölçekler.

Bu dosya TensorFlow gerektirmez; çözücü tek başına çalıştırılabilir.
"""

import pandas as pd

from .drivers import InsulinDriver, CarbsDriver
from .time_context import TimeContext


def preprocess_base(df):
    """
    Kolon normalizasyonu, tip dönüşümü, temel temizlik.
    Slot ataması TimeContext üzerinden yapılır (solver ile tutarlı).
    """
    df = df.rename(columns={
        'cbg': 'glucose', 'CGM': 'glucose',
        'carbInput': 'carbs', 'carb': 'carbs',
        'insulin': 'bolus',
    }).copy()

    df['glucose'] = pd.to_numeric(df['glucose'], errors='coerce')
    # CGM boşluklarını doldur — max 30 dk (6 adım) interpolasyon
    # Daha uzun boşluklar gerçek sensör kesintisi, doldurulmaz
    df['glucose'] = df['glucose'].interpolate(limit=6)
    df = df.dropna(subset=['glucose'])

    for col in ['bolus', 'carbs']:
        df[col] = pd.to_numeric(df.get(col, 0), errors='coerce').fillna(0)

    # Zaman indeksi
    df.index = pd.date_range(start='2022-01-01', periods=len(df), freq='5min')

    # Slot — TimeContext üzerinden (solver ile aynı adlar)
    df = TimeContext().add_context(df)

    return df


def preprocess_for_lstm(df, solver_results, scaler=None, fit=False):
    """
    LSTM için feature mühendisliği.

    Solver parametrelerini her satıra enjekte eder:
      ISF, ICR, CS → slot bazlı
      Conf         → o slot için güven skoru
      visible      → Faz 2'ye geçilmiş mi?

    Dinamik faktörler (literatür destekli):
      dyn_ICR_factor  : Hiperglisemide ICR düşer (insülin direnci)
      adapt_ISF_factor: Hızlı yükselen glukozda ISF azalır
    """
    df = df.copy()

    # Solver parametrelerini enjekte et
    def get_param(slot, key, default):
        return solver_results.get(slot, {}).get(key, default)

    df['ISF']  = df['slot'].map(lambda s: get_param(s, 'ISF', 45.0))
    df['CS']   = df['slot'].map(lambda s: get_param(s, 'CS', 3.0))
    df['ICR']  = df['slot'].map(lambda s: get_param(s, 'ICR', 15.0))
    df['Conf'] = df['slot'].map(lambda s: get_param(s, 'Conf', 0.3))

    # Faz bilgisi — Faz 1 verisi düşük ağırlık alacak
    df['visible'] = df['slot'].map(
        lambda s: solver_results.get(s, {}).get('visible', False)
    )

    # Fiziksel sürücüler
    df = CarbsDriver().calculate_all(df)
    df = InsulinDriver().calculate_all(df)

    # Glukoz türevleri
    df['glucose_rate'] = df['glucose'].diff().fillna(0)

    # Dinamik ICR faktörü — hiperglisemide insülin direnci artar
    # Referans: Bergman R.N. et al., J Clin Invest, 1981
    df['dyn_ICR_factor'] = 1.0
    df.loc[df['glucose'] > 180, 'dyn_ICR_factor'] = 0.9
    df.loc[df['glucose'] < 90,  'dyn_ICR_factor'] = 1.1

    # Dinamik ISF faktörü — glukoz hızla yükselirken insülin daha az etkili
    df['adapt_ISF_factor'] = 1.0
    df.loc[df['glucose_rate'] > 1.5, 'adapt_ISF_factor'] = 0.9

    # EMA özellikleri — kısa ve uzun vadeli trend
    df['ema_fast'] = df['glucose'].ewm(span=3).mean()
    df['ema_slow'] = df['glucose'].ewm(span=12).mean()
    df['ema_diff'] = df['ema_fast'] - df['ema_slow']

    # Ölçekleme
    scale_cols = [
        'insulin_rate', 'glucose_rate', 'IOB', 'COB',
        'bolus', 'carbs',
        'sin_time', 'cos_time',
        'ema_fast', 'ema_slow', 'ema_diff',
        'carb_absorption',
        'ISF', 'ICR', 'Conf',
        'dyn_ICR_factor', 'adapt_ISF_factor',
    ]

    # Eksik kolonları 0 ile doldur
    for col in scale_cols:
        if col not in df.columns:
            df[col] = 0.0

    if fit:
        df[scale_cols] = scaler.fit_transform(df[scale_cols])
    else:
        df[scale_cols] = scaler.transform(df[scale_cols])

    return df

