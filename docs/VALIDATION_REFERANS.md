# Doktor referansı, Conf ve yeniden kalibrasyon (sentetik doğrulama)

Bu dosya `scripts/validate_reference.py` ile üretilir. 20 sanal hasta × 4 senaryo/davranış kombinasyonu
(noisy/mismatch × regular/spaced) × 60 gün, her yöntem için 80 hasta, hasta başına 4 slot.

**Sınır:** simülatörü, doktor hatası dağılımını (log-normal, sd 0.2) ve her eşiği biz varsaydık.
Sonuçlar yöntemleri birbiriyle kıyaslar; gerçek hasta doğruluğu DEĞİLDİR. Gerçek veriyle ayrıca doğrulanmalı.
Referans değerlerinin kendi medyan hatası (D yönteminde): ISF 0.146, CS 0.19.

## 1. Yöntem karşılaştırması

| yöntem | slot | ISF üretilen | ISF medyan hata | CS medyan hata | ISF hata>%30 | CS hata>%30 | Spearman Conf~ISF hata | Spearman Conf~CS hata | Conf≥0.6 oranı | Conf≥0.6: ISF hata>%30 | Conf≥0.6: CS hata>%30 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A  eski Conf, referans yok | 320 | 0.63 | 0.149 | 0.208 | 0.24 | 0.31 | -0.08 | -0.09 | 0.38 | 0.22 | 0.24 |
| B  yeni Conf, referans yok | 320 | 0.99 | 0.171 | 0.237 | 0.31 | 0.39 | -0.29 | -0.18 | 0.18 | 0.22 | 0.26 |
| C  eski Conf, referans var (sd 0.2) | 320 | 0.64 | 0.15 | 0.216 | 0.24 | 0.33 | -0.09 | 0.07 | 0.38 | 0.22 | 0.41 |
| D  yeni Conf, referans var (sd 0.2) | 320 | 1.0 | 0.151 | 0.209 | 0.08 | 0.33 | -0.02 | -0.03 | 0.22 | 0.06 | 0.41 |
| E  yeni Conf, referans +%35 yanlı | 320 | 1.0 | 0.185 | 0.31 | 0.26 | 0.52 | -0.17 | -0.26 | 0.22 | 0.1 | 0.49 |
| F  yeni Conf, ref yok, karb-pencere ±2s | 320 | 1.0 | 0.156 | 0.216 | 0.21 | 0.33 | -0.28 | -0.12 | 0.3 | 0.14 | 0.25 |
| G  yeni Conf, ref yok, karb-pencere ±1.5s | 320 | 1.0 | 0.153 | 0.21 | 0.19 | 0.33 | -0.28 | -0.1 | 0.33 | 0.1 | 0.23 |

Ham veri: `docs/validation_reference_raw.csv`.

## 2. Yeniden kalibrasyon (40. günde gerçek ISF ×0.7, CS ×0.85 olur; hata yeni gerçeğe göre)

| yontem | slot | ISF_medyan_hata | CS_medyan_hata | ISF_hata_30_ustu |
|---|---|---|---|---|
| 1 yeniden kalibrasyon yok (eski referans) | 80 | 0.243 | 0.121 | 0.4 |
| 2 son 14 gün, referanssız | 73 | 0.339 | 0.278 | 0.521 |
| 3 son 14 gün + yeni doktor referansı | 80 | 0.113 | 0.137 | 0.15 |
