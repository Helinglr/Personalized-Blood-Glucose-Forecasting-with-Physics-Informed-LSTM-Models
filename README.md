# TipAI

Tip 1 diyabetli bir kişinin kendi CGM, insülin ve karbonhidrat verisinden **zaman dilimi (slot) bazlı ISF, CS ve ICR** değerlerini öğrenen ve glukoz değişimini 90 dakika ilerisi için aralık (P10/P50/P90) olarak tahmin etmeyi deneyen araştırma projesi.

> **Uyarı.** Araştırma ve eğitim amaçlıdır, tıbbi cihaz **değildir**. Doz önermez. Klinik kararlar bu çıktılara dayandırılmamalıdır. Parametreler doktor değerleri veya simülasyonla henüz doğrulanmadı.

## Hızlı başlangıç

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest tests            # çözücü duman testi (TensorFlow gerekmez)
python scripts/run_analysis.py    # data/ içindeki tüm hastalar; TensorFlow gerekir
```

Yalnızca çözücüyü denemek için:

```python
import pandas as pd
from tipai.preprocessing import preprocess_base
from tipai.solver import ParameterSolver

df = preprocess_base(pd.read_csv("data/540_ws_training_processed.csv"))
print(ParameterSolver().analyze(df))
```

## Depo yapısı

```
tipai/
  solver.py         çekirdek: slot bazlı ISF/CS/ICR, Conf skoru, drift, egzersiz/stres taslağı
  calibration.py    Faz 1 (kalibrasyon) / Faz 2 (aktif) yönetimi, yeniden kalibrasyon, kullanıcı mesajları
  reference.py      doktor referansı (önsel), Bayesyen büzülme, Conf dönüşümü
  drivers.py        insülin (IOB) ve karbonhidrat (COB) farmakokinetiği
  time_context.py   slot tanımı, sin/cos zaman özellikleri
  preprocessing.py  ham CSV -> çözücü ve LSTM girdileri
  model.py          PhysicsLSTM (Conv1D + LSTM + slot embedding, kuantil kaybı)
  pipeline.py       hasta bazlı uçtan uca akış, grafikler
scripts/run_analysis.py   komut satırı girişi
tests/                    duman testleri
data/                     Ohio T1DM işlenmiş CSV'leri (540, 544, 552, 567, 584, 596)
docs/                     mimari ve durum notları
legacy/                   Ocak 2026 sürümü (arşiv, kullanılmıyor)
```

## Belgeler

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modüller, veri akışı, sabitler
- [docs/DURUM.md](docs/DURUM.md): ne bitti, ne eksik, bilinen sorunlar
- [docs/LITERATUR.md](docs/LITERATUR.md): parametre tespiti, referans değerleri ve yeniden kalibrasyon için literatür taraması
- [docs/VALIDATION.md](docs/VALIDATION.md) ve [docs/VALIDATION_REFERANS.md](docs/VALIDATION_REFERANS.md): sentetik doğrulama sonuçları

## Katkı

Yeni gelen için önerilen okuma sırası: `tipai/solver.py` başlığı ve `analyze` → `_finalize` → `_compute_confidence` → `tipai/calibration.py`. Kodda anılan literatür yorumlarda verilmiştir; sayısal sabitleri değiştirmeden önce kaynağını kontrol edin.
