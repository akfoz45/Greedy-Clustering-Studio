# Greedy Clustering Studio

Kruskal algoritmasının kümelemeye uyarlanmasıyla (single-linkage) graf tabanlı kümeleme yapan
masaüstü uygulaması. **PySide6 + Matplotlib** arayüzü; algoritma (Union-Find, uzaklık metrikleri,
Kruskal) bu repodaki kendi kodumuzdur, hazır MST/kümeleme kütüphanesi kullanılmaz.

*Algoritma Analizi ve Tasarımı — 2. Bireysel Ödev*

- **Teknik Rapor:** [docs/teknik_rapor.pdf](docs/teknik_rapor.pdf)
- **Deney Sonuçları ve Grafikler:** [results/README.md](results/README.md)

## Özellikler

- CSV/TXT yükleme (ayraç ve başlık otomatik algılanır), veri tablosu, toplam nokta sayısı
- İkiden fazla özellik varsa X/Y seçimi; etiket sütunları algoritmaya girmez
- k, uzaklık metriği (Euclidean / Manhattan / Chebyshev) ve ölçekleme (Yok / Min-Max / Z-score) seçimi
- Üç görünüm: orijinal veri, kümeleme sonucu, graf (Kruskal kenarları, aç/kapa); yakınlaştırma/kaydırma
- Küme üyelikleri (tabloda "Küme" sütunu + CSV dışa aktarma), küme başına nokta sayısı, çalışma süresi
  (yalnızca algoritma; dosya yükleme ve çizim hariç)
- 1000 noktadan büyük veride sabit tohumlu (42) tekrarlanabilir alt örnekleme
- Toplu deney betiği: tablo (CSV/Markdown) ve görseller

## Kurulum ve çalıştırma

Python 3.10+ gerekir.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                      # uygulamayı başlatır
```

`datasets/` içindeki `sample_3blobs.csv` ve `sample_two_moons.csv` ile hemen deneyebilirsiniz.
Ödev veri kümeleri için bkz. [datasets/README.md](datasets/README.md).

Alternatif: `pip install -e .` sonrası `clustering-studio` veya `python -m clustering_studio`.

## Toplu deneyler (ödev §4)

```bash
python -m clustering_studio.experiments --data-dir datasets --out results
```

`results/` içine yazılır: `summary.csv|md` (veri kümesi, n, algoritma, metrik, k, küme boyutları,
süre), `figures/*.png`, `k_effect.csv` + `k_effect_*.png` (en az 3 veri kümesi), `scaling.csv` +
`scaling.png` (n = 100/250/500/1000 için süre ve tepe bellek). Seçenekler: `--metric`, `--repeats`,
`--scale-a`, `--scale-b` (varsayılan: A grubu ölçeksiz, B grubu z-score), `--max-points`.

## Testler

```bash
pip install -r requirements-dev.txt
pytest
ruff check src tests scripts run.py
```

## Algoritma

Kruskal kenarları ağırlığa göre artan sırada ekler ve döngü yaratanları atlar. Kümeleme için
**n − k kenar seçilince durulur**; kalan k bağlı bileşen kümelerdir. Bu, MST'den en ağır k−1 kenarı
silmeye ve single-linkage hiyerarşik kümelemeye eşdeğerdir. Ayrıntı: [docs/ALGORITHM.md](docs/ALGORITHM.md).

| | |
|---|---|
| Zaman | O(m log m) = O(n² log n), m = n(n−1)/2 |
| Bellek | O(n²) (kenar listesi) |
| Veri yapısı | Union-Find (path compression + union by rank), amortize ≈ O(α(n)) |

## Proje yapısı

```
src/clustering_studio/
├── core/         dsu.py, metrics.py, kruskal.py
├── data/         loader.py, preprocess.py, datasets.py
├── gui/          main_window.py (PySide6), plots.py (Matplotlib)
├── experiments.py
└── __main__.py
tests/  results/ datasets/  docs/  scripts/  run.py
```

## Geliştirme akışı

`main` (kararlı) ← `develop` (entegrasyon) ← `feature/*`. Bkz. [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md).
