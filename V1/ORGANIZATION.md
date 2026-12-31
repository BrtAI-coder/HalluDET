# V1

Eski HalluDET modelinin korunan sürümü. Düz klasörde önceki `v4` kaynakları,
encoder/beş başlık ve ikili calibrator araçları bulunur. `Train.ipynb` artık
varsayılan olarak encoder eğitimini seçer; `testv1.ipynb` eski modeli değerlendirir.

`legacy/`, düzenlemeden önceki yayımlanmış depo kaynaklarını (orijinal `v4`, kök eğitim
defterleri, eski `v2`/`v3`, birleşik RAG denemesi) korur. Ağırlıklar ve yerel çıktılar
çalışma makinesinde ayrıca saklanabilir. Buradaki dosyalar yeni V2 tarafından kullanılmaz. Eski kaynakların aslı
`legacy/v4` içinde değişmeden tutulur.

Yeni çıktı/önbellek varsayılanları V1 altında kalır. Mevcut bir checkpoint'e
devam ederken taşınmış gerçek klasörünü `RESUME_OUTPUT_DIR` veya `--output-dir`
ile belirtin; örneğin eski yerel çıktı `V1/legacy/artifacts/` altında bulunur.
