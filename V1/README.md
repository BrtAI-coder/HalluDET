# V1 — Eski HalluDET skorlama modeli

Önceki `v4` paketinin encoder + **beş tahmin başlığı** burada korunur. Token ve cevap riskleri üretilir. Yeni web doğrulama sistemi ayrı **[V2](../V2/README.md)** klasöründedir.

## Jupyter ve terminal

- `Train.ipynb`: varsayılan `TRAINING_WORKFLOW='encoder'`; encoder ve beş başlığın eğitimini açar. Önceki iki ikili calibrator için `legacy_calibrator` seçilebilir.
- `testv1.ipynb`: `MODEL_DIR` alanında mevcut checkpoint klasörünü göstererek değerlendirme yapar.
- `ORGANIZATION.md`: arşiv, eski dosyalar ve taşınmış çıktıların konumu.

```powershell
python -m pip install -r V1/requirements.txt
python V1/verify_files.py
python V1/train.py --mode T --resume auto
python V1/train.py --mode U --checkpoint "checkpoint-klasoru" --question "Sorunuz" --answer "Denetlenecek cevap."
```

Eski ikili calibrator eğitimi:

```powershell
python V1/train.py --mode C --base-model bertug1911/HalluDET --max-train-samples 1000 --output-dir V1/outputs/ilk_deneme_calibrator
```

Yerel yeni çıktılar varsayılan `V1/outputs`, model/token önbellekleri `V1/.cache` altındadır. Daha önceki çıktılara devam etmek için taşınmış klasörün gerçek yolunu `--output-dir` / notebook `RESUME_OUTPUT_DIR` alanında belirtin. Checkpoint ayarları, veri protokolü, encoder ve beş başlığın mimarisi değiştirilmedi. Eski çıktı veya ağırlıklar silinmedi.

## Önceki depo

`legacy/` düzenleme öncesindeki yayımlanmış depo kaynaklarını korur: orijinal `v4`, `Train-v4.ipynb`, eski `v2` ve `v3`, kök modüller ve birleşik RAG denemesi. Yerel çalışma ortamında önceki model ve deney çıktıları da bu klasörde bulunabilir. Orijinal V4 belgeleri `legacy/v4/README.md` içindedir. Düz klasördeki eski RAG paket dosyaları uyumluluk için korunmuştur; V1 eğitim defteri bunları çağırmaz ve yeni V2 bunları kullanmaz.

Testler ayrı çalıştırılır:

```powershell
python -m pytest -c V1/pytest.ini V1
```

Bu komut arşiv testlerini toplamaz. Depo kökündeki varsayılan `python -m pytest`, yalnız V2 testlerini çalıştırır.
