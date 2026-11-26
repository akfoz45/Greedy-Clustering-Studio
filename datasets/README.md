# Veri kümeleri

`sample_*.csv` dosyaları **sentetik demo verisidir** (`scripts/make_sample_data.py`); ödevin
benchmark verisi değildir. Ödev için 18 veri kümesinden en az 10'unu (A'dan ≥6, B'den ≥4)
buraya kopyalayın.

**A grubu** (University of Eastern Finland - Clustering Datasets sayfasından, başlıksız `x y [etiket]`):
Aggregation, Compound, Pathbased, Spiral, Jain, Flame, R15, Asymmetric, Overlap, Skewed.

**B grubu** (gerçek dünya; CSV/TXT olarak): Old Faithful, Mall Customers, Iris, Seeds,
Wholesale Customers, Facebook Metrics, Raisin, Banknote Authentication.
Raisin Excel (`.xlsx`) olarak dağıtılıyorsa CSV olarak dışa aktarın.

## Dosya adı kuralı

Toplu deneyler (`python -m clustering_studio.experiments`) ve uygulamadaki otomatik özellik
seçimi, veri kümesini **dosya adından** tanır (büyük/küçük harf ve ayraç önemsiz):
`Aggregation.txt`, `R15.txt`, `iris.data`→`iris.csv`, `Mall_Customers.csv`,
`faithful.csv`, `seeds_dataset.txt`, `Wholesale customers data.csv`, `dataset_Facebook.csv`,
`Raisin.csv`, `data_banknote_authentication.txt` gibi adlar tanınır.

Etiket / sınıf sütunları algoritmaya girmez; X/Y yalnızca seçilen iki özelliktir.
Lisans nedeniyle veri dosyalarını repoya eklemek yerine `.gitignore`'a almak isteyebilirsiniz.
