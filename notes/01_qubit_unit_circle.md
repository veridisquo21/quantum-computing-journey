\# 01 - Tek Kübit Geometrisi, Born Kuralı ve Kapı Yansımaları



\*\*Kaynak:\*\* 3Blue1Brown - \*But what is quantum computing? (Grover's Algorithm)\*



\## Temel Çıkarımlar

\- Tek kübit, 2B reel kesitte birim çember üzerinde uzunluğu 1 olan bir durum vektörüdür ($\\alpha^2 + \\beta^2 = 1$).

\- Ölçüm olasılıkları doğrudan genlik değil, genliklerin karesidir ($P(0) = \\alpha^2$, $P(1) = \\beta^2$).

\- `H|0>` (`|+>`) ve `H|1>` (`|->`) aynı ölçüm olasılıklarını (%50 / %50) verir; ancak `|->` vektörünün $y$ bileşeni negatiftir.

\- İkinci kez `H` uygulandığında bu işaret farkı girişim yaratarak `H(H|0>) = |0>` ve `H(H|1>) = |1>` sonucunu üretir.

\- `H · Z · H = X` kimliği, `Z` işaret çevirme kapısının iki Hadamard arasında bir bit çevirme (`NOT`) işlemine dönüştüğünü gösterir.



\## Statik Grafik (Born Kuralı ve Girişim)

!\[Tek kübit durum vektörleri ve Born kuralı](../projects/01\_qubit\_unit\_circle/qubit\_states.png)



\## Animasyon (H → Z → H = X)

!\[H-Z-H ve X kapısı animasyonu](../projects/01\_qubit\_unit\_circle/qubit\_animation.gif)

