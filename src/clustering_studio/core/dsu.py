"""Union-Find (Disjoint Set Union) veri yapısı.

Path compression + union by rank ile işlem başına amortize O(alpha(n)).
Kendi gerçeklememizdir; hazır kütüphane kullanılmaz.
"""

from __future__ import annotations


class DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components = n

    def find(self, x: int) -> int:
        """x'in kökünü döndürür (iteratif, path compression)."""
        root = x

        while self.parent[root] != root:
            root = self.parent[root]

        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
            
        return root

    def union(self, a: int, b: int) -> bool:
        """a ve b'nin kümelerini birleştirir. Zaten aynı kümedeyse False döner."""
        ra, rb = self.find(a), self.find(b)

        if ra == rb:
            return False

        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra

        self.parent[rb] = ra

        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

        self.components -= 1

        return True
