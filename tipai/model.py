"""
model.py — Physics-Informed LSTM Glukoz Tahmin Modeli
======================================================
Solver'dan gelen ISF/CS/ICR parametrelerini feature olarak alır,
90 dakikalık glukoz değişimini P10/P50/P90 quantile ile tahmin eder.

Mimari:
  Conv1D (lokal örüntü) → LSTM (zamansal bağımlılık)
  + Slot embedding (circadian) → birleştirme → quantile çıktı

Literatür:
  - Martinsson J. et al., "Blood Glucose Prediction with LSTM", 2020
  - Fox I. et al., "Deep Multi-Output Forecasting for T1D", 2018
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Input, BatchNormalization,
    Concatenate, Flatten, Conv1D, Embedding
)
import tensorflow.keras.backend as K


# Slot adları — solver.py ve time_context.py ile tutarlı
SLOT_MAP = {
    "Morning":   0,
    "Afternoon": 1,
    "Evening":   2,
    "Night":     3,
}


class PhysicsLSTM:
    """
    Parametreler:
        look_back           : Geçmişe bakış penceresi (adım). 48 = 4 saat.
        prediction_horizon  : Tahmin ufku (adım). 18 = 90 dakika.

    Feature kolonları:
        Fiziksel sürücüler  : insulin_rate, IOB, COB, carb_absorption
        Ham girdiler        : bolus, carbs
        Glukoz türevleri    : glucose_rate, ema_fast, ema_slow, ema_diff
        Zaman               : sin_time, cos_time
        Solver parametreleri: ISF, ICR, Conf  ← kalibrasyona göre değişir
        Dinamik faktörler   : dyn_ICR_factor, adapt_ISF_factor

    Conf feature'ı:
        Solver'ın o slot için ne kadar emin olduğunu modele bildirir.
        Düşük Conf → model ISF/ICR'a daha az güvenir, ham verilere ağırlık verir.
        Bu sample_weight olarak da kullanılır (kalibrasyon fazında düşük).
    """

    FEATURE_COLS = [
        'insulin_rate', 'glucose_rate', 'IOB', 'COB',
        'bolus', 'carbs',
        'sin_time', 'cos_time',
        'ema_fast', 'ema_slow', 'ema_diff',
        'carb_absorption',
        'ISF', 'ICR', 'Conf',           # Solver parametreleri
        'dyn_ICR_factor', 'adapt_ISF_factor',
    ]

    def __init__(self, look_back=48, prediction_horizon=18):
        self.look_back = look_back
        self.prediction_horizon = prediction_horizon
        self.quantiles = [0.1, 0.5, 0.9]
        self.model = self._build_model()

    # ─────────────────────────────────────────────
    # Kayıp Fonksiyonu
    # ─────────────────────────────────────────────

    def _quantile_loss(self, y_true, y_pred):
        """
        Pinball (quantile) kaybı — her horizon için ağırlıklı.

        Yakın horizonlar daha önemli (alpha ile lineer artış):
          h=0  → ağırlık 1.00
          h=17 → ağırlık 1.85

        Referans: Koenker R. & Bassett G., Econometrica, 1978.
        """
        losses = []
        alpha = 0.05  # Horizon başına ağırlık artış oranı
        n_q = len(self.quantiles)

        for i, q in enumerate(self.quantiles):
            # Her quantile için tüm horizonlardaki tahminler
            pred_q = y_pred[:, i::n_q]       # shape: (batch, horizon)
            error = y_true - pred_q
            q_loss = K.maximum(q * error, (q - 1) * error)

            for h in range(self.prediction_horizon):
                horizon_weight = 1.0 + (alpha * h)
                losses.append(K.mean(q_loss[:, h]) * horizon_weight)

        return K.sum(losses)

    # ─────────────────────────────────────────────
    # Model Mimarisi
    # ─────────────────────────────────────────────

    def _build_model(self):
        """
        İki girdi:
          phys_input : (look_back, n_features) — fiziksel özellikler
          slot_input : (1,) — zaman dilimi kimliği (embedding için)

        Akış:
          Conv1D → lokal örüntüleri yakala (5 adım = 25 dakikalık pencere)
          BatchNorm → eğitim stabilitesi
          LSTM → zamansal bağımlılık
          Dropout → aşırı öğrenmeyi önle
          Embedding → slot'a özgü offset öğren
          Dense → quantile çıktı (horizon × 3 quantile)
        """
        n_features = len(self.FEATURE_COLS)
        n_output = self.prediction_horizon * len(self.quantiles)

        # Fiziksel özellik girdisi
        phys_input = Input(
            shape=(self.look_back, n_features),
            name="phys_input"
        )

        # Slot girdisi (0-3 arası tam sayı)
        slot_input = Input(shape=(1,), name="slot_input")

        # Slot embedding: 4 slot → 8 boyutlu temsil
        # Circadian ritmin slot'a özgü offset'ini öğrenir
        slot_emb = Embedding(input_dim=4, output_dim=8, name="slot_emb")(slot_input)
        slot_emb = Flatten()(slot_emb)

        # Conv1D: 5 adımlık (25 dk) lokal örüntüler
        x = Conv1D(32, kernel_size=5, activation='relu',
                   padding='same', name="conv1d")(phys_input)
        x = BatchNormalization(name="bn")(x)

        # LSTM: zamansal bağımlılık
        x = LSTM(64, return_sequences=False, name="lstm")(x)
        x = Dropout(0.2, name="dropout")(x)

        # Slot bağlamını birleştir
        combined = Concatenate(name="concat")([x, slot_emb])

        # Yoğun katman
        x = Dense(64, activation='relu', name="dense")(combined)

        # Çıktı: her horizon için 3 quantile (P10, P50, P90)
        # Aktivasyon 'linear' — delta_g negatif de olabilir
        output = Dense(n_output, activation='linear', name="output")(x)

        model = Model(
            inputs=[phys_input, slot_input],
            outputs=output,
            name="PhysicsLSTM"
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss=self._quantile_loss
        )
        return model

    # ─────────────────────────────────────────────
    # Veri Hazırlama
    # ─────────────────────────────────────────────

    def prepare_data(self, df):
        """
        LSTM için pencereli veri hazırlar.

        Döndürür:
            [X_phys, X_slot] : Model girdileri
            y_traj           : Hedef delta_g dizisi (horizon boyunca)
            weights          : Conf tabanlı örnek ağırlıkları

        Faz filtresi:
            Eğer 'visible' sütunu varsa ve False ise o slot'un verisi
            eğitimde düşük ağırlık alır (Faz 1 verisi).
            Bu sayede kalibrasyon tamamlanmadan LSTM yanıltıcı
            parametrelerle eğitilmez.
        """
        # Eksik feature kolonlarını 0 ile doldur
        for col in self.FEATURE_COLS:
            if col not in df.columns:
                df[col] = 0.0

        data_input = df[self.FEATURE_COLS].fillna(0).values
        glucose_values = df['glucose'].values

        X_phys, X_slot, y_traj, weights = [], [], [], []
        limit = len(df) - self.look_back - self.prediction_horizon

        for i in range(limit):
            # Fiziksel özellik penceresi
            X_phys.append(data_input[i: i + self.look_back])

            # Slot — pencere sonundaki slot kullanılır
            slot_label = df['slot'].iloc[i + self.look_back - 1]
            X_slot.append(SLOT_MAP.get(slot_label, 0))

            # Hedef: şimdiki glukozdan delta değişimler
            g_now = glucose_values[i + self.look_back - 1]
            y_traj.append([
                glucose_values[i + self.look_back + h] - g_now
                for h in range(self.prediction_horizon)
            ])

            # Örnek ağırlığı — Conf skorundan
            conf = df['Conf'].iloc[i + self.look_back - 1]

            # Faz 1 verisi düşük ağırlık alır
            # 'visible' sütunu solver'ın Faz 2'ye geçip geçmediğini gösterir
            if 'visible' in df.columns:
                visible = df['visible'].iloc[i + self.look_back - 1]
                if not visible:
                    conf *= 0.3  # Faz 1 verisi — parametreler güvenilmez

            weights.append(float(conf))

        return (
            [np.array(X_phys), np.array(X_slot)],
            np.array(y_traj),
            np.array(weights)
        )

    # ─────────────────────────────────────────────
    # Tahmin Yardımcıları
    # ─────────────────────────────────────────────

    def predict_at_horizon(self, preds, horizon_steps):
        """
        Belirli bir horizondaki P10/P50/P90 tahminlerini döndürür.

        horizon_steps: 90 dk = 18. adım → horizon_steps=17 (0-indexed)
        """
        h = min(horizon_steps, self.prediction_horizon - 1)
        n_q = len(self.quantiles)
        p10 = preds[:, h * n_q + 0]
        p50 = preds[:, h * n_q + 1]
        p90 = preds[:, h * n_q + 2]
        return p10, p50, p90
