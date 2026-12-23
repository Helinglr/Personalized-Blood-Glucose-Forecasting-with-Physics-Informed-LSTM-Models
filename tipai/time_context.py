"""
time_context.py — Zaman Bağlamı Özellikleri
============================================
Döngüsel zaman özellikleri ve slot tanımları.

Slot adları solver.py ile tutarlı:
  "Morning", "Afternoon", "Evening", "Night"
"""

import numpy as np
import pandas as pd


class TimeContext:
    """
    Veri setine zaman bazlı özellikler ekler:
      - slot     : Fizyolojik zaman dilimi (4 slot)
      - sin_time : Günün döngüsel sin bileşeni
      - cos_time : Günün döngüsel cos bileşeni

    Döngüsel kodlama (sin/cos) LSTM'in gece yarısı geçişini
    süreksizlik olmadan öğrenmesini sağlar.
    """

    SLOT_MAP = {
        range(6, 11):  "Morning",
        range(11, 16): "Afternoon",
        range(16, 23): "Evening",
    }

    @staticmethod
    def hour_to_slot(h):
        if 6 <= h < 11:  return "Morning"
        elif 11 <= h < 16: return "Afternoon"
        elif 16 <= h < 23: return "Evening"
        else:              return "Night"

    def add_context(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Zaman damgası kaynağını belirle
        if isinstance(df.index, pd.DatetimeIndex):
            dates = df.index
        elif 'timestamp' in df.columns:
            dates = pd.to_datetime(df['timestamp'])
        else:
            dates = pd.date_range(start='2022-01-01', periods=len(df), freq='5min')

        hours = dates.hour
        minutes = dates.minute + hours * 60

        # Slot — solver.py ile aynı İngilizce adlar
        df['slot'] = [self.hour_to_slot(h) for h in hours]

        # Döngüsel zaman özellikleri (1440 dakika = 1 gün)
        df['sin_time'] = np.sin(2 * np.pi * minutes / 1440)
        df['cos_time'] = np.cos(2 * np.pi * minutes / 1440)

        return df
