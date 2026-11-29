# Deney Sonuçları ve Görseller Eki

**Proje:** Greedy Clustering Studio — Kruskal Tabanlı Graf Kümeleme  
**Hazırlayan:** Akif Özdemir (230401073)  
**Algoritma ve Metrik:** Kruskal (Single-Linkage, $n - k$ kenar) — Öklid ($L_2$)  
**Ölçüm Yöntemi:** `time.perf_counter()` (yalnızca algoritma çekirdeği, 3 tekrarın medyanı; ölçeklenme testinde 5 tekrar) ve `tracemalloc` (tepe bellek).

---

## 1. 11 Veri Kümesi Özet Sonuçları (Tablo 1)

A grubundan 7 (UEF Benchmark) ve B grubundan 4 (UCI / Kaggle) olmak üzere toplam 11 veri kümesi üzerinde elde edilen deney sonuçları aşağıdadır. Ham veri dosyası: [`summary.csv`](summary.csv).

| Veri Kümesi | Grup | $n$ | Özellikler (X / Y) | Ölçekleme | $k$ | Küme Boyutları | Medyan Süre (ms) |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| Aggregation | A | 788 | $x$ / $y$ | `none` | 7 | 307 / 232 / 167 / 45 / 34 / 2 / 1 | 57.74 |
| Compound | A | 399 | $x$ / $y$ | `none` | 6 | 174 / 139 / 83 / 1 / 1 / 1 | 13.26 |
| Pathbased | A | 300 | $x$ / $y$ | `none` | 3 | 298 / 1 / 1 | 6.63 |
| Spiral | A | 312 | $x$ / $y$ | `none` | 3 | 106 / 105 / 101 | 7.14 |
| Jain | A | 373 | $x$ / $y$ | `none` | 2 | 347 / 26 | 10.94 |
| Flame | A | 240 | $x$ / $y$ | `none` | 2 | 238 / 2 | 3.18 |
| R15 | A | 600 | $x$ / $y$ | `none` | 15 | 199 / 42 / $40 \times 5$ / $39 \times 2$ / 38 / 37 / 3 / $1 \times 3$ | 28.02 |
| Mall Customers | B | 200 | Annual Income / Spending Score | `zscore` | 5 | 195 / 2 / 1 / 1 / 1 | 2.59 |
| Iris | B | 150 | PetalLengthCm / PetalWidthCm | `zscore` | 3 | 99 / 50 / 1 | 1.39 |
| Wholesale Customers | B | 440 | Milk / Grocery | `zscore` | 3 | 438 / 1 / 1 | 34.82 |
| Banknote Auth.* | B | 1000 | Variance / Skewness | `zscore` | 2 | 999 / 1 | 97.36 |

*\*Banknote Authentication (1.372 nokta), sabit tohumlu ($\text{seed}=42$) tekrarsız rastgele örnekleme ile $n=1.000$ noktalık alt küme üzerinde çalıştırılmıştır. R15'te "$40 \times 5$", beş adet 40 elemanlı kümeyi ifade eder.*

---

## 2. Farklı $k$ Değerlerinin Etkisi (Tablo 2)

`Aggregation`, `Compound` ve `Spiral` veri kümelerinde $k$ değeri değiştirilerek küme dağılımı ve çalışma süresi üzerindeki etkisi incelenmiştir. Ham veri dosyası: [`k_effect.csv`](k_effect.csv).

| Veri Kümesi | $k$ | Küme Boyutları | Medyan Süre (ms) |
| :--- | :---: | :--- | :---: |
| Aggregation | 2 | 743 / 45 | 59.97 |
| Aggregation | 4 | 341 / 232 / 170 / 45 | 61.92 |
| Aggregation | 6 | 307 / 232 / 168 / 45 / 34 / 2 | 49.23 |
| Aggregation | 10 | 307 / 232 / 164 / 45 / 34 / 2 / $1 \times 4$ | 49.23 |
| Compound | 2 | 257 / 142 | 11.85 |
| Compound | 3 | 174 / 142 / 83 | 11.82 |
| Compound | 6 | 174 / 139 / 83 / 1 / 1 / 1 | 11.81 |
| Compound | 10 | 174 / 124 / 83 / 6 / 4 / 4 / 1 / 1 / 1 / 1 | 11.60 |
| Spiral | 2 | 211 / 101 | 7.18 |
| Spiral | 3 | 106 / 105 / 101 | 8.44 |
| Spiral | 5 | 106 / 104 / 99 / 2 / 1 | 6.22 |
| Spiral | 10 | 104 / 96 / 95 / 9 / 2 / 2 / $1 \times 4$ | 6.28 |

### Farklı $k$ Değerleri Görsel Karşılaştırmaları

![Aggregation k etkisi](k_effect_aggregation.png)
![Compound k etkisi](k_effect_compound.png)
![Spiral k etkisi](k_effect_spiral.png)

---

## 3. Nokta Sayısına ($n$) Göre Ölçeklenme ve Bellek Analizi (Tablo 3)

Tam graf kenar sayısı $m = \frac{n(n-1)}{2}$ olmak üzere, $n \in \{100, 250, 500, 1000\}$ alt kümelerinde çalışma süresi ($O(n^2 \log n)$) ve tepe bellek tüketimi ($O(n^2)$) ölçülmüştür. Ham veri dosyası: [`scaling.csv`](scaling.csv).

| Veri Kümesi | $n$ | Kenar Sayısı ($m$) | $k$ | Medyan Süre (ms) | Tepe Bellek (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Banknote Authentication | 100 | 4.950 | 2 | 0.66 | 0.40 |
| Banknote Authentication | 250 | 31.125 | 2 | 3.72 | 2.50 |
| Banknote Authentication | 500 | 124.750 | 2 | 22.56 | 13.89 |
| Banknote Authentication | 1000 | 499.500 | 2 | 95.84 | 63.77 |
| Aggregation | 100 | 4.950 | 7 | 0.62 | 0.40 |
| Aggregation | 250 | 31.125 | 7 | 3.18 | 2.50 |
| Aggregation | 500 | 124.750 | 7 | 19.46 | 13.89 |
| R15 | 100 | 4.950 | 15 | 0.54 | 0.40 |
| R15 | 250 | 31.125 | 15 | 3.34 | 2.50 |
| R15 | 500 | 124.750 | 15 | 18.76 | 13.89 |

### Ölçeklenme Grafiği

![Süre ve bellek ölçeklenmesi](scaling.png)

---

## 4. Veri Kümesi Bazlı Kümeleme Görselleri

Her bir veri kümesinin 3 panelli (Orijinal Veri, Seçilen Kruskal Kenarları + Kümeler, Yalnızca Kümeler) çıktıları [`figures/`](figures/) dizininde yer almaktadır:

- **A Grubu (Sentetik Benchmark):** `Aggregation`, `Compound`, `Pathbased`, `Spiral`, `Jain`, `Flame`, `R15`
- **B Grubu (Gerçek Dünya):** `Mall Customers`, `Iris`, `Wholesale Customers`, `Banknote Authentication`
