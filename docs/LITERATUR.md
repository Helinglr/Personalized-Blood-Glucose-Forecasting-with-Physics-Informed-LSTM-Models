# TipAI — Literatür Taraması: Parametre Tespiti, Güven Skoru, Doktor Referansı, Yeniden Kalibrasyon

Bu not, `docs/VALIDATION.md` ve `docs/DURUM.md` dosyalarındaki sentetik doğrulamada çıkan hataların literatürde nasıl ele alındığını özetler. Hiçbir doz önerisi içermez; TipAI parametre gösteren bir karar destek sistemidir.

**Okuma düzeyi.** "(tam okunmadı)" işareti, makalenin yalnızca özetini, kayıt bilgisini veya otomatik bir özetini gördüğüm anlamına gelir. Aşağıdaki sayısal ifadeler, işaretsiz olanlarda bile makalenin kendi metni değil, tam metin sayfasının otomatik özetinden gelir. Bir sayıyı koda veya sunuma almadan önce makaleden kontrol edin.

## 1. Çıkan hatalar (kendi doğrulamamız, sentetik)

- ISF çözücü slotların yalnızca yaklaşık %57–72'sinde üretiliyor; ±3 saat karbonhidratsız düzeltme kuralı sabah/öğle slotlarında neredeyse hiç olay bırakmıyor.
- Ortanca |ISF hatası| %8–19, |CS hatası| %20–25.
- Conf ile gerçek hata arasındaki Spearman korelasyonu yalnızca yaklaşık −0,17 (ISF) ve −0,16 (CS): Conf hatayı izlemiyor.
- Conf'u en yüksek dilimde (0,75–1,0) bile slotların ~%15'inde ISF hatası %30'un üzerinde.
- Çözücüye InsulinDriver'dan IOB verilince CS hatası kötüleşti (n=42, küçük örnek, nedeni bilinmiyor).

Bunlar en iyi durum simülatöründen (kendi varsayımlarımızla) çıkan sonuçlardır; gerçek hasta doğruluğu değildir.

## 2. Literatürün söyledikleri

### 2.1 Serbest yaşam verisinden ISF/ICR tahmini kolay değil ve olay filtresi gerekiyor

- Schiavon ve ark., SISP: CGM ve pompa verisinden öğün başına cebirsel bir insülin duyarlılığı indeksi; kalitesiz öğünleri atan kapılar kullanıyor (öğün anında CGM aralık dışı, hızlı glukoz değişimi, zayıf glukoz sapması gibi). Silikoda öğünlerin yaklaşık %91'inden tahmin üretip R≈0,82; gerçek gençlerde R≈0,83 bildiriyor. Yazarlar öğün içeriğinin SI'yi %20–30 kaydırabildiğini, %20'lik bir SI değişimini ayırt etmek için ~8, %10 için ~32 tahmine ihtiyaç olduğunu ve egzersiz/hasta günlerinde kullanılamayacağını belirtiyor. [Schiavon 2023](https://doi.org/10.1089/dia.2022.0397) (tam metin sayfasının otomatik özeti okundu)
  - **TipAI için çıkarım:** "Karbonhidratsız ±3 saat" gibi katı bir kural yerine, SISP tarzı kalite kapıları (başlangıç glukozu, değişim hızı) kullanılabilir; her tahminin ne kadar belirsiz olduğu açıkça tutulmalı. Bu bizim mühendislik yorumumuzdur, makalenin önerisi değildir.
- Schiavon, Dalla Man, Cobelli: SI indeksine dayalı ICR optimizasyonu, silikoda. [Schiavon 2018](https://doi.org/10.1089/dia.2017.0248) (tam okunmadı)
- Visentin ve ark.: insülin duyarlılığının gün içi (sirkadiyen) değişkenliği. [Visentin 2015](https://doi.org/10.1089/dia.2014.0192) (tam okunmadı)
- Visentin ve ark.: UVA/Padova simülatörünün tek öğünden tek güne taşınması. [Visentin 2018](https://doi.org/10.1177/1932296818757747) (tam okunmadı)
- Kontrol amaçlı T1D modellerinin tanımlanabilirlik analizi (yapısal/pratik). [Gaz ve ark. 2018](https://doi.org/10.1177/1932296818788873) (tam okunmadı; yalnızca başlık ve kayıt görüldü)

### 2.2 Doktor/popülasyon başlangıç değerleri ve kural tabanlı sanity aralıkları

- Walsh, Roberts, Bailey: karbonhidrat faktörü (g/U) = 5,7 × kilo(kg) / TDD (veya 2,6 × lb / TDD) ve düzeltme faktörü (mg/dL/U) = 1960 / TDD. 396 pompa verisinden, glukoz kontrolü en iyi üçte birlik dilimden türetilmiş; 1960 sabiti yüksek ortalama glukozda ~1500, normale yakınken ~2200 olabilir; yetişkin T1D içindir; yazarlar prospektif doğrulama gerektiğini söylüyor. [Walsh 2011](https://doi.org/10.1177/193229681100500118) (tam metin sayfasının otomatik özeti okundu)
  - **TipAI için çıkarım:** Kodumuzdaki `rule_1800` başlangıcı bu ailenin bir üyesidir ve 1800 sabiti yerine yaklaşık 1500–2200 aralığında bir belirsizlik bandı olarak ele alınmalı. Yalnızca yetişkin verisi olduğundan çocuk hastalarda geçerli sayılmaz.
- Sonuç: doktorun verdiği değer en güvenilir önsel; kural formülü yalnızca doktor değeri yoksa yedek.

### 2.3 Çalıştırmalı ayar (run-to-run) ve güvenli adaptasyon

- Zisser, Palerm ve ark.: ICR günlük güncelleniyor, güncelleme υ(k+1) = υk + K(ψr − ψk) biçiminde; öğün sonrası glukoz 250 mg/dL üzerindeyse doz değiştirilmiyor (geç/eksik bolus veya karbonhidrat eksik tahmini varsayımı); hipoglisemide (<60) azaltma yapılıyor; 8 kişi tamamladı, yakınsama ~3–6 gün. Yazarlar küçük, açık etiketli, randomize olmayan bir çalışma olduğunu ve düşük karbonhidratlı beslenmenin sonuçları etkileyebileceğini belirtiyor. [Zisser 2009](https://doi.org/10.1177/193229680900300312) (tam metin sayfasının otomatik özeti okundu; özetteki süre ifadesi kendi içinde tutarsız çıktı)
- Herrero ve ark., ABC4D: vaka tabanlı akıl yürütme + run-to-run; yeni ICR, art arda iki adaptasyonun ve mevcut değerin ortalaması (yani değişiklik yavaş ve filtreli); hedef aralıkta adaptasyon yok; silikoda 3 ayda metrikler ~8 haftada oturuyor; yazarlar gerçek hayatta daha yavaş yakınsama bekliyor. [Herrero 2017](https://doi.org/10.1016/j.cmpb.2017.05.010) (tam metin sayfasının otomatik özeti okundu)
  - **TipAI için çıkarım:** Yeniden kalibrasyonda tek adımda büyük sıçrama yerine filtreli, sınırlı adımlı güncelleme; belirsiz durumlarda (çok yüksek glukoz, eksik kayıt) adaptasyonu atlama. Bu sistemler doz hesaplar; biz yalnızca parametreyi güncelliyoruz, doz önermiyoruz.

### 2.4 Bayesian önsel + veri (büzülme / shrinkage)

- Haidar ve ark.: rutin deney verisinden "stokastik e-klonlama": parametre sonsulları ve ilişkili belirsizlik. [Haidar 2013](https://doi.org/10.1109/tbme.2013.2272736) (tam okunmadı; yalnızca özet kaydı görüldü)
- Visentin ve ark.: tek günlük Bayesyen klonlama (simülatör önsellerine dayalı MAP). [Visentin 2016](https://doi.org/10.1109/tbme.2016.2535241) (tam okunmadı)
- Siket ve ark. 2026: 10 hastanın 500 günlük dizisiyle hiyerarşik Bayesyen stokastik sanal popülasyon (PLOS ONE, doi 10.1371/journal.pone.0341034; DOI'si bu oturumda ayrıca doğrulanmadı, tam okunmadı).
- Ruan, Wilinska, Hovorka ve ark.: 12 haftalık verinin hiyerarşik Bayesyen modeli, günden güne değişkenliği tanımlıyor (PAGE 2016 özeti ve ön baskı özeti görüldü; tam okunmadı, DOI doğrulanmadı).
  - **TipAI için çıkarım:** Doktor referansını sabit bir "başlangıç" yerine önsel dağılım olarak, veriyi olabilirlik olarak ele almak literatürle uyumludur. Sınırlı veride tahmin önsele doğru çekilir (büzülme), veri arttıkça önselin ağırlığı azalır. Burada kullanacağımız basit normal-normal büzülme bizim seçimimizdir; yukarıdaki makalelerin yöntemi değildir (onlar tam fizyolojik modeller kullanıyor).

### 2.5 Seçilim yanlılığı: aşırı değerler seçildiğinde ortalamaya dönüş

- Barnett, van der Pols, Dobson: ortalamaya dönüş (regression to the mean), uç ölçümlerin sonraki ölçümlerde ortalamaya yaklaşması olgusudur ve doğal değişkenliği gerçek bir değişim gibi gösterebilir. [Barnett 2005](https://doi.org/10.1093/ije/dyh299) (yalnızca özet ve kayıt görüldü, tam okunmadı)
  - **TipAI için çıkarım (bizim yorumumuz):** Düzeltme bolusu olaylarını "g0 ≥ 140" gibi yüksek başlangıçla seçmek, olay sonrası düşüşün bir kısmını ISF'ye yüklüyor olabilir. Bunu sentetik doğrulamada ölçüp ölçmediğimiz belli değil; ayrı bir deneyle sınanmalı.

### 2.6 Güven skoru kalibrasyonu

- Guo, Pleiss, Sun, Weinberger: modern sinir ağlarının güven skorları kalibre olmayabilir; sıcaklık ölçekleme gibi basit sonradan kalibrasyonlar önerilir. [arXiv:1706.04599](https://doi.org/10.48550/arXiv.1706.04599) (tam okunmadı; özet bilgisi hafızadan, doğrulanması gerekir)
- Angelopoulos ve Bates: dağılımdan bağımsız, sonlu örneklemde kapsama garantisi veren konformal tahmin girişi. [arXiv:2107.07511](https://doi.org/10.48550/arXiv.2107.07511) (tam okunmadı)
  - **TipAI için çıkarım:** Conf'un formülü (n/(n+10))·(1/(1+CV)) sezgisel; hatayı izlediği gösterilmedi ve doğrulamamız izlemediğini gösterdi. Önerilen yol: bootstrap ile parametre belirsizliği çıkarmak ve Conf'u bu belirsizlikten üretmek, sonra sentetik doğrulamada "tahmin edilen belirsizlik vs. gerçek hata" kalibrasyonunu ölçmek. Bu, kalibrasyon fikrini uygular, tam bir konformal garanti vermez.

## 3. Bulgulardan çıkan tasarım kararları (bizim mühendislik seçimlerimiz)

| # | Karar | Dayanak |
|---|-------|---------|
| 1 | Doktor referansı (slot başına ISF/CS/ICR + kaynak) önsel olarak alınır; veriyle normal-normal büzülme | §2.2, §2.4 |
| 2 | Referans yokken yedek: Walsh tipi formülden aralık, geniş belirsizlikle | §2.2 |
| 3 | Conf, bootstrap belirsizliğinden ve olay sayısından üretilir; doğrulamada hata ile korelasyonu ölçülür | §2.6 |
| 4 | Kapı kuralları: başlangıç glukozu / değişim hızı kontrolü; ±3 s kuralı yumuşatılır ve etkisi ölçülür | §2.1 |
| 5 | Yeniden kalibrasyon kullanıcı tarafından tetiklenebilir; güncellemeler adım sınırlı ve filtreli | §2.3 |
| 6 | Tahmin referanstan çok saparsa yalnızca uyarı ("doktorunuzla görüşün"), doz önerisi yok | güvenlik |

Bu kararların doğru olup olmadığı literatürden değil, `scripts/validate_solver.py` ile ölçülür; sonuçlar `docs/VALIDATION.md` içinde güncellenir.

## 4. Kapsam ve sınırlar

Bu tarama web araması ve dört makalenin (SISP, Zisser, Herrero, Walsh) otomatik tam-metin özeti üzerinden yapıldı; kalan kaynaklar yalnızca başlık/özet düzeyindedir. Literatür bağlantıları (PubMed, OpenAlex vb.) bu oturumda bağlı değildi. T1D dışında ve çocuklarda geçerlilik ayrıca kontrol edilmedi. Klinik bir iddia veya sayı kullanmadan önce asıl makalelere bakılmalıdır.
