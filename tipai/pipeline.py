"""
pipeline.py — Hasta bazlı uçtan uca analiz
===========================================
Her hasta için:
  1. Solver   → Kişiselleştirilmiş ISF/CS/ICR parametreleri
  2. Drivers  → IOB/COB fiziksel modelleme
  3. LSTM     → 90 dakikalık glukoz tahmini (P10/P50/P90)
  4. Calibration Manager → Faz yönetimi ve drift alarm

Çalıştırma (depo kökünden):  python scripts/run_analysis.py
"""

import os
import glob
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

from .preprocessing import preprocess_base, preprocess_for_lstm
from .solver import ParameterSolver
from .model import PhysicsLSTM, SLOT_MAP
from .calibration import CalibrationManager, UserProfile

warnings.filterwarnings('ignore')

DATA_FOLDER = 'data/'
pd.options.display.float_format = '{:.2f}'.format


# ─────────────────────────────────────────────
# Görselleştirme
# ─────────────────────────────────────────────

def plot_patient_results(pid, res, solver_results):
    """
    Hasta bazlı klinik izleme grafiği.
    Son 12 saatlik veriyi gösterir.
    """
    res_plot = res.tail(144)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10),
                                    gridspec_kw={'height_ratios': [3, 1]})

    # ── Üst panel: Glukoz ──
    ax1.plot(res_plot.index, res_plot['Actual'],
             label='Gerçek glukoz', color='black', linewidth=2.5, zorder=3)

    ax1.plot(res_plot.index, res_plot['Pred'], '--',
             label='AI 90dk tahmini (P50)', color='#1f77b4',
             linewidth=1.8, zorder=2)

    if 'P10' in res_plot.columns and 'P90' in res_plot.columns:
        ax1.fill_between(res_plot.index, res_plot['P10'], res_plot['P90'],
                         color='blue', alpha=0.15, label='%90 güven aralığı')

    ax1.axhline(y=70,  color='red',    linestyle='--', alpha=0.5, label='Hipo sınırı (70)')
    ax1.axhline(y=180, color='orange', linestyle='--', alpha=0.5, label='Hiper sınırı (180)')

    ax1.set_title(f"Hasta {pid} — 12 Saatlik Klinik İzleme (90dk Tahmin)")
    ax1.set_ylabel("Glukoz (mg/dL)")
    ax1.legend(loc='upper left', fontsize='small')
    ax1.grid(True, linestyle=':', alpha=0.4)

    # ── Alt panel: Solver parametreleri ──
    slots = ['Morning', 'Afternoon', 'Evening', 'Night']
    isf_vals = [solver_results.get(s, {}).get('ISF', 0) or 0 for s in slots]
    conf_vals = [solver_results.get(s, {}).get('Conf', 0) or 0 for s in slots]
    colors = ['green' if c >= 0.6 else 'orange' if c >= 0.4 else 'red'
              for c in conf_vals]

    bars = ax2.bar(slots, isf_vals, color=colors, alpha=0.7)
    ax2.set_ylabel("ISF (mg/dL/U)")
    ax2.set_title("Slot bazlı ISF (yeşil=güvenilir, turuncu=orta, kırmızı=düşük güven)")

    for bar, conf in zip(bars, conf_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'Conf={conf:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f'patient_{pid}_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Grafik kaydedildi: patient_{pid}_results.png")


# ─────────────────────────────────────────────
# Hasta Analizi
# ─────────────────────────────────────────────

def analyze_patient(pid, train_f, test_f,
                    initial_source='doctor_estimate',
                    initial_params=None,
                    force_lstm=False, epochs=50):
    """
    Tek hasta için tam analiz pipeline'ı.

    Parametreler:
        pid             : Hasta kimliği
        train_f         : Eğitim CSV dosyası
        test_f          : Test CSV dosyası
        initial_source  : Başlangıç parametre kaynağı
        initial_params  : Doktor değerleri (opsiyonel)
    """
    print(f"\n{'='*60}")
    print(f"  HASTA {pid} ANALİZİ")
    print(f"{'='*60}")

    try:
        raw_train = pd.read_csv(train_f)
        raw_test  = pd.read_csv(test_f)

        if raw_train.empty or raw_test.empty:
            raise ValueError("Boş dosya.")

        # ── 1. Ön İşleme ──
        df_train = preprocess_base(raw_train)
        df_test  = preprocess_base(raw_test)

        # ── 2. Solver — Kişiselleştirilmiş Parametreler ──
        print(f"\n  [1/4] Solver çalışıyor...")
        solver = ParameterSolver(
            tau_days=14,
            initial_source=initial_source,
            initial_params=initial_params or {},
        )
        solver_results = solver.analyze(df_train)

        # Kalibrasyon yöneticisi
        profile = UserProfile(
            user_id=str(pid),
            initial_source=initial_source,
            initial_params=initial_params or {},
        )
        manager = CalibrationManager(profile)
        status = manager.update(solver_results)

        # Drift kontrolü — test verisi mevcutsa
        df_recent = df_train.tail(14 * 288)
        df_hist   = df_train.iloc[-(42 * 288):-(14 * 288)]
        if len(df_hist) > 100:
            alarm_results = solver.check_drift_alarm(df_recent, df_hist)
            manager.update_drift_alarms(alarm_results)

        # Kullanıcı mesajları
        for msg in manager.get_user_messages():
            icon = '⚠️' if msg['severity'] == 'warning' else 'ℹ️'
            print(f"\n  {icon} {msg['message']}")

        # Parametre raporu
        print(f"\n  {'─'*55}")
        print(f"  {'Slot':12s} | {'ISF':>6} | {'CS':>5} | {'ICR':>6} | {'Conf':>5} | {'Faz':>13} | {'Görünür':>8}")
        print(f"  {'─'*55}")
        for slot in solver.SLOTS:
            r = solver_results.get(slot, {})
            isf  = r.get('ISF')
            cs   = r.get('CS')
            icr  = r.get('ICR')
            conf = r.get('Conf', 0)
            phase = r.get('phase', '?')
            vis  = '✓' if r.get('visible') else '✗'
            print(f"  {slot:12s} | {str(isf or 'N/A'):>6} | {str(cs or 'N/A'):>5} | "
                  f"{str(icr or 'N/A'):>6} | {conf:>5.3f} | {phase:>13} | {vis:>8}")
        print(f"  {'─'*55}")

        # Genel faz durumu
        overall = manager.get_overall_phase()
        if overall == 'calibration' and not force_lstm:
            print(f"\n  📊 Sistem Faz 1 (Kalibrasyon) — Parametreler henüz gösterilmiyor")
            print(f"  LSTM eğitimi başlatılamaz (yeterli veri yok).")
            return None

        # ── 3. LSTM Eğitimi ──
        print(f"\n  [2/4] LSTM verisi hazırlanıyor...")
        scaler = MinMaxScaler()
        df_lstm_tr = preprocess_for_lstm(
            df_train, solver_results, scaler=scaler, fit=True)
        df_lstm_ts = preprocess_for_lstm(
            df_test, solver_results, scaler=scaler, fit=False)

        ai = PhysicsLSTM()
        X_tr, y_tr, w_tr = ai.prepare_data(df_lstm_tr)
        X_ts, y_ts, w_ts = ai.prepare_data(df_lstm_ts)

        print(f"  [3/4] LSTM eğitimi ({epochs} epoch)...")
        ai.model.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            epochs=epochs,
            batch_size=32,
            verbose=0,
            validation_split=0.1,
        )

        # ── 4. Değerlendirme ──
        print(f"  [4/4] Değerlendirme...")
        preds = ai.model.predict(X_ts, verbose=0)

        # 90 dakika (17. horizon, 0-indexed)
        p10, p50, p90 = ai.predict_at_horizon(preds, horizon_steps=17)

        # Gerçek değerler
        look_back = ai.look_back
        last_g = df_lstm_ts['glucose'].values[
            look_back - 1: look_back - 1 + len(p50)
        ]

        res = df_lstm_ts.iloc[look_back: look_back + len(p50)].copy()
        res['Actual'] = last_g + y_ts[:, 5]
        res['Pred']   = last_g + p50
        res['P10']    = last_g + p10
        res['P90']    = last_g + p90

        # Performans metrikleri
        mae  = np.mean(np.abs(res['Actual'] - res['Pred']))
        rmse = np.sqrt(np.mean((res['Actual'] - res['Pred'])**2))
        mard = np.mean(
            np.abs(res['Actual'] - res['Pred']) / (res['Actual'] + 1e-3)
        ) * 100

        print(f"\n  📈 90dk Tahmin Performansı:")
        print(f"     MAE  = {mae:.1f} mg/dL")
        print(f"     RMSE = {rmse:.1f} mg/dL")
        print(f"     MARD = {mard:.1f}%")

        # Slot bazlı MARD
        print(f"\n  Slot bazlı MARD:")
        for slot in solver.SLOTS:
            mask = res['slot'] == slot
            if mask.sum() > 0:
                slot_mard = np.mean(
                    np.abs(res.loc[mask, 'Actual'] - res.loc[mask, 'Pred'])
                    / (res.loc[mask, 'Actual'] + 1e-3)
                ) * 100
                conf = solver_results.get(slot, {}).get('Conf', 0)
                print(f"     {slot:12s}: MARD={slot_mard:.1f}% | Conf={conf:.3f}")

        plot_patient_results(pid, res, solver_results)
        return res

    except Exception as e:
        import traceback
        print(f"\n  HATA: {str(e)}")
        traceback.print_exc()
        return None


# ─────────────────────────────────────────────
# Ana Giriş Noktası
# ─────────────────────────────────────────────

def main(argv=None):
    """
    data/ klasöründeki tüm hastaları analiz eder.
    Dosya adı formatı: {pid}_*training*.csv ve {pid}_*testing*.csv
    """
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-lstm", action="store_true",
                    help="Kalibrasyon kapısını atla (yalnızca LSTM hattını denemek için)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--only", default=None, help="Yalnızca bu hasta kimliği")
    args = ap.parse_args(argv)
    all_files = glob.glob(os.path.join(DATA_FOLDER, "*.csv"))
    pids = sorted({
        os.path.basename(f).split('-')[0].split('_')[0]
        for f in all_files
    })

    print(f"Bulunan hastalar: {pids}")

    for pid in pids:
        if args.only and pid != args.only:
            continue
        train_f = next(
            (f for f in all_files if pid in f and "train" in f.lower()), None
        )
        test_f = next(
            (f for f in all_files if pid in f and "test" in f.lower()), None
        )

        if not train_f or not test_f:
            print(f"Hasta {pid}: train veya test dosyası bulunamadı, atlanıyor.")
            continue

        analyze_patient(
            pid, train_f, test_f,
            initial_source='doctor_estimate',
            force_lstm=args.force_lstm, epochs=args.epochs,
            # initial_params örneği:
            # initial_params={
            #     "Morning":   {"ISF": 30.0, "CS": 3.5},
            #     "Afternoon": {"ISF": 35.0, "CS": 3.0},
            #     "Evening":   {"ISF": 28.0, "CS": 3.2},
            #     "Night":     {"ISF": 25.0, "CS": 3.0},
            # }
        )


