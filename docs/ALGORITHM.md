# Algoritma notları

## Greedy karar
Her adımda, şu an **farklı kümelerde** bulunan nokta çiftleri arasındaki en küçük uzaklıklı
kenar seçilir ve iki küme birleştirilir. Aynı kümedeki uç noktalar döngü yaratacağı için atlanır.

## Sözde kod
```
KruskalCluster(points, k, metric):
    E ← tüm (i, j, d(Pi, Pj)), i < j ; ağırlığa göre artan sırala
    DSU ← n elemanlı Union-Find ; seçilen ← []
    for (i, j, w) in E:
        if |seçilen| = n − k: break
        if DSU.find(i) ≠ DSU.find(j):
            DSU.union(i, j) ; seçilen.append((i, j))
    return DSU bileşenleri → etiketler 0..k−1, seçilen
```

## Doğruluk (özet)
Kruskal'ın kesme özelliği: ağırlığa göre sıralı kenarlarla birleştirme, her adımda en yakın iki
kümeyi (aralarındaki minimum mesafe) birleştirir; bu tanım gereği single-linkage'dır.
`tests/test_core.py` içinde bağımsız bir O(n³) naif single-linkage ile eşdeğerlik test edilir.

## Karmaşıklık
- Kenar üretimi: O(n²) · Sıralama: O(m log m) = O(n² log n) · Birleştirme: O(m α(n))
- Bellek: m kenar için indeks ve ağırlık dizileri + sıralama permütasyonu = O(n²)
- Alternatif: dizi tabanlı Prim O(n²) zaman, O(n) ek bellek; sonra en ağır k−1 kenar silinir.

## Uzaklık ve ölçekleme
Euclidean varsayılan; Manhattan ve Chebyshev seçenektir. B grubunda özellikler farklı
ölçeklerde olduğundan (örn. Mall Customers: Area ≈ 10⁵, Perimeter ≈ 10³) z-score önerilir; A grubu
benchmark'larda ölçekleme genellikle gerekmez.

## Bilinen sınırlar
Single-linkage gürültü ve köprü noktalarında zincirleme etkisi gösterir (aşırı dengesiz
kümeler, tek noktalık kümeler). Küresel olmayan şekillerde (Spiral, Jain) başarılıdır.
