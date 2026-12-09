# Çözücü doğrulaması (sentetik veri)

*Bu dosya `python scripts/validate_solver.py` ile üretilir. Düzenlemeyin, betiği değiştirin.*

## Ne ölçüldü

Gerçek ISF ve CS değerleri bilinen sentetik CGM üretildi (`tipai/validation.py`), çözücü bunları ne kadar geri buldu. 20 rastgele "hasta" × 60 gün × 3 senaryo × 2 davranış profili = 120 simülasyon, 480 hasta-slotu.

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

| scenario | behavior | slot | ISF_bulundu | ISF_medyan_mutlak_hata | ISF_yanlilik | CS_medyan_mutlak_hata |
|---|---|---|---|---|---|---|
| ideal | regular | 80 | 0.72 | 0.16 | -0.15 | 0.24 |
| ideal | spaced | 80 | 0.65 | 0.08 | -0.03 | 0.2 |
| mismatch | regular | 80 | 0.66 | 0.15 | -0.08 | 0.2 |
| mismatch | spaced | 80 | 0.59 | 0.14 | 0.1 | 0.25 |
| noisy | regular | 80 | 0.71 | 0.12 | -0.03 | 0.23 |
| noisy | spaced | 80 | 0.57 | 0.19 | 0.17 | 0.21 |

## 2. Conf skoru hatayı ayırt ediyor mu?

ISF üretilen 313 slot için Conf ile mutlak hata arasındaki Spearman korelasyonu: **ISF -0.17, CS -0.16** (−1 olsaydı Conf hatayı mükemmel sıralardı, 0 ilişki yok demek).

| Conf_aralığı | slot | ISF_medyan_hata | ISF_hata_30_üstü | CS_medyan_hata | CS_hata_30_üstü |
|---|---|---|---|---|---|
| (0.0, 0.3] | 39 | 0.17 | 0.33 | 0.31 | 0.56 |
| (0.3, 0.45] | 70 | 0.15 | 0.29 | 0.24 | 0.39 |
| (0.45, 0.6] | 78 | 0.13 | 0.14 | 0.21 | 0.28 |
| (0.6, 0.75] | 20 | 0.17 | 0.3 | 0.12 | 0.1 |
| (0.75, 1.0] | 106 | 0.11 | 0.15 | 0.19 | 0.22 |

Kullanıcıya **görünür** (Faz 2) 126 slotta ISF hatası %30'un üstünde olanların oranı: **0.17**, %50'nin üstünde olanların oranı: **0.02**; CS hatası %30'un üstünde olanların oranı: **0.20**.

## 3. IOB sütunu etkisi

`pipeline.analyze_patient` çözücüyü `preprocess_base` çıktısıyla çağırır; bu çıktıda `IOB` sütunu yoktur, çözücü de bu durumda zirve anındaki IOB için `0,5 × yakın bolus` yaklaşımına düşer. InsulinDriver'dan hesaplanan IOB ile karşılaştırma (noisy senaryo, yalnızca `full` katmandaki slotlar):

| v | slot_sayısı | CS_medyan_hata | ISF_medyan_hata |
|---|---|---|---|
| IOB sütunu yok (pipeline'ın şu anki hali) | 42 | 0.157 | 0.139 |
| IOB, InsulinDriver'dan | 42 | 0.235 | 0.139 |

## Okuma

Sayılar yukarıdadır; yorum ve önerilen işler `docs/DURUM.md` içindedir.
