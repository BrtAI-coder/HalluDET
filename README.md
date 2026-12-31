# HalluDET / HalluGuard

Yapay zekâ yanıtlarındaki olgusal iddiaları web kaynakları ve doğal dil çıkarımı (NLI) kullanarak inceleyen araştırma projesi. HalluGuard, HalluDET V2 motorunu Windows masaüstü uygulaması ve Chrome/Edge uzantısı üzerinden kullanıma sunar.

## Windows ve tarayıcı kurulumu

[**v2.0.0 sürümünü indir**](https://github.com/BrtAI-coder/HalluDET/releases/tag/v2.0.0)

1. Sürüm sayfasından `HalluGuard.exe.part1`, `HalluGuard.exe.part2`, `HalluGuard.exe.part3`, `HalluGuard.exe.part4` ve `HalluGuard-Kur.cmd` dosyalarını aynı klasöre indirin. Dosya adlarını koruyun. Toplam indirme yaklaşık 2,32 GB'dır.
2. `HalluGuard-Kur.cmd` dosyasını çift tıklayın. Dört parça birleştirilir, SHA-256 kontrolü yapılır ve `HalluGuard.exe` oluşturulur. Uygulamayı açın. İlk açılış çalışma ortamını kullanıcı profiline çıkarır. Python kurulumu gerekmez.
3. `HalluGuard-Extension.zip` dosyasını indirin ve bir klasöre çıkarın. Chrome'da `chrome://extensions` veya Edge'de `edge://extensions` sayfasını açın. Geliştirici modunu açın, **Paketlenmemiş öğe yükle** seçeneğiyle `manifest.json` dosyasının bulunduğu klasörü seçin.
4. Masaüstü uygulamasında **Tarayıcı uzantısı** bölümündeki eşleştirme anahtarını kopyalayın. Uzantı açılır penceresine yapıştırıp bağlantıyı kaydedin ve açık sohbet sekmelerini yenileyin.
5. ChatGPT, Claude, Gemini veya DeepSeek üzerinde bir yanıtı denetleyin. Masaüstü uygulaması açık olmalıdır. İlk denetimde model ağırlıkları internetten indirilir. Süre, kullanılan modele ve donanıma bağlıdır.

Kurulum için ağ bağlantısı ve model ağırlıkları ile çıkarılan çalışma ortamına yetecek boş disk alanı gerekir. Yerel API `127.0.0.1:8765` adresinde çalışır. İddia sorguları web aramasına iletilir. Ayrıntılar, model seçenekleri ve kaynak koddan derleme adımları için [masaüstü kılavuzuna](Desktop/README.md) bakın. Sürüm dosyalarının bütünlük değerleri `SHA256SUMS.txt` dosyasındadır.

## Proje kaynakları

- [V1](V1/README.md) — Önceki encoder ve kalibratör tabanlı deneyler, eğitim ve değerlendirme defterleri. Eski yayımlanmış kaynaklar `V1/legacy/` altındadır.
- [V2](V2/README.md) — Qwen ile iddia ve sorgu üretimi, web kanıtı toplama, hazır NLI modelleri ve karar kuralları. Projeye özgü model eğitimi gerekmez.
- [Desktop](Desktop/README.md) — Windows uygulaması, Chromium uzantısı ve paketleme kaynakları.
- [Deneyler](V2/evaluation/README.md) — Kontrollü ve yayımlanmış veri kümeleriyle yapılan değerlendirmeler, deney betikleri ve arşivlenmiş ölçümler.

## Kaynak koddan çalıştırma

Python 3.11 veya uyumlu sürümle bir sanal ortam oluşturun:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r V2/requirements.txt
.venv/Scripts/python.exe V2/verify.py models
.venv/Scripts/python.exe V2/verify.py verify --planner-model qwen3.5-2b --question "Sorunuz" --answer "Denetlenecek cevap." --output V2/results/verification.json
```

V2 testleri için `.venv/Scripts/python.exe -m pip install -r V2/requirements-dev.txt` ve `.venv/Scripts/python.exe -m pytest` komutlarını kullanın. V1 testleri ayrı olarak `python -m pytest -c V1/pytest.ini V1` ile çalıştırılabilir.

HalluGuard bir araştırma prototipidir. Sonuçları kanıt ve belirsizlik göstergeleriyle birlikte değerlendirin. Yayımlanmış deneylerde ölçülen başarı veri kümesine ve göreve göre değişmektedir.
