NESTED SECIMIN BAGIMSIZ YENIDEN HESAPLANMASI (29 Kasim 2026)

Amac: 20 Kasim taslagindaki nested (ic ice) secim sonuclarinin kodu/ciktisi
pakette yoktu. Ayni veri (data/features.npz, splits.json), ayni 25 dis kat ve
ayni 4 sabit model ile nested karsilastirma bastan yazildi.

Calistirma (DATA_DIR: features.npz, feature-manifest.json, splits.json):
  python3 nested.py DATA_DIR nested_shuffle --workers 2        # ana analiz
  python3 nested.py DATA_DIR nested_plain --inner plain        # karistirmasiz ic katlar
  python3 nested.py DATA_DIR nested_off1000 --offset 1000      # alternatif 1
  python3 nested.py DATA_DIR nested_off2000 --offset 2000      # alternatif 2
  python3 nested_summary.py DATA_DIR nested_shuffle nested_shuffle.json
  python3 make_figures.py nested_shuffle.json review-summary.json figures/

Ic secim: 3 katli recipe-gruplu GroupKFold; ana analizde shuffle=True,
random_state = dis seed + kat no. Aday sayisi Ra icin 13 (ayar) / 60 (sensor),
Rz ve cap hatasi icin 8 / 40. Secilen model tum dis egitim kumesinde yeniden
egitilip ayni test kesimlerinde degerlendirilir. Bootstrap: kesim bazinda 5 seed
ortalamasi, 149 recipe uzerinden 10000 (%95) ve 120000 (%98,33) yeniden ornekleme.

Sonuc (kazanc = ayar MAE - sensor MAE, um; %95 GA):
  Ic bolme        Ra                          Rz                      Cap hatasi
  ana (shuffle)   +0.0030 [-0.0006, 0.0066]   +0.013 [-0.010, 0.034]  -0.185 [-0.283, -0.095]
  karistirmasiz   +0.0023 [-0.0012, 0.0061]   +0.013 [-0.010, 0.038]  -0.228 [-0.354, -0.112]
  alternatif 1    +0.0035 [-0.0003, 0.0077]   -0.004 [-0.028, 0.017]  -0.115 [-0.192, -0.039]
  alternatif 2    +0.0058 [ 0.0024, 0.0095]   +0.021 [ 0.001, 0.043]  -0.165 [-0.259, -0.075]

20 Kasim taslagi: Ra +0.00396 [0.00095, 0.00763]. Bu degerler hicbir bolmeyle
birebir uretilemedi (orijinal ic bolme kodu bilinmiyor). Ra kazanci her bolmede
pozitif, ama araligin sifiri dislamasi ic bolmeye bagli. Cap cezasi her bolmede
belirgin.

Not: sklearn 1.9.1 ile calistirildi (orijinal paket 1.8.0).
