# HalluGuard — Windows masaüstü uygulaması

V2'nin Qwen → web araması → NLI doğrulama hattını kullanan masaüstü uygulaması ve Chromium uzantısı.

## GitHub sürümü ile kurulum

Hazır Windows paketi ve uzantı [v2.0.0 sürüm sayfasından](https://github.com/BrtAI-coder/HalluDET/releases/tag/v2.0.0) indirilebilir. `HalluGuard.exe.part1`, `HalluGuard.exe.part2`, `HalluGuard.exe.part3`, `HalluGuard.exe.part4` ve `HalluGuard-Kur.cmd` dosyalarını aynı klasöre kaydedin. Kurulum komut dosyasını çift tıklayarak bütünlüğü SHA-256 ile doğrulanan `HalluGuard.exe` dosyasını oluşturun. `HalluGuard-Extension.zip` arşivini ayrı bir klasöre çıkarın. İlk çalışma için aşağıdaki adımları uygulayın.

## Başlangıç

1. İndirilen ve birleştirilen `HalluGuard.exe` dosyasını (kaynak koddan derlenmişse `dist/HalluGuard.exe`) açın. İlk açılış Python, PyTorch/CUDA ve uygulama dosyalarını kullanıcı profiline çıkarır. Bu işlem birkaç dakika sürebilir. Python kurulumu gerekmez.
2. Açtığınız uzantı ZIP'inin klasörünü kullanın veya uygulamada **Tarayıcı uzantısı** düğmesine tıklayıp **Uzantı klasörünü dışa aktar** düğmesiyle klasörü çıkarın. Kaynak klasörü `extension/` da doğrudan yüklenebilir.
3. Chrome için `chrome://extensions`, Edge için `edge://extensions` sayfasını açın. Geliştirici modunu etkinleştirip **Paketlenmemiş öğe yükle** ile uzantı klasörünü seçin.
4. Masaüstündeki eşleştirme anahtarını kopyalayın, uzantı simgesine tıklayın, anahtarı yapıştırın ve bağlantıyı kaydedin. Açık sohbet sekmelerini yenileyin.
5. Yeni tamamlanan cevaplar uygulamaya gönderilir. Cevabın altında durum kutusu ve işlem tamamlandığında iddia bazında sonuç, kaynaklar ve karar görünür. Geçmişteki cevapları kutudaki **Yanıtı denetle** düğmesiyle gönderebilirsiniz.

Desteklenen siteler ChatGPT, Claude, Gemini ve DeepSeek'tir. Sitelerin sayfa yapısı değişirse uzantının ilgili seçicileri güncellenebilir. Uygulama açık olmalıdır. İddia ve sorgu üretimi ile web araştırması birkaç dakika sürebilir.

## Uygulama

- Soru-cevap kaydı, tarayıcı kaynağı ve tam V2 JSON raporu SQLite geçmişinde kalıcı tutulur.
- En son kayda otomatik geçiş, geçmiş araması, iddia sonuçları, NLI skorları, kanıt metinleri, sorgular, hatalar ve JSON dışa aktarımı.
- Ayarlardan iddia/sorgu modeli (Qwen3.5-0.8B, Qwen3-1.7B, Qwen3.5-2B), yerel hesaplama cihazı ve NLI modeli seçilebilir. Varsayılanlar Qwen3.5-0.8B ve DeBERTa-v3-large modelidir. Her iki menüde **Özel model (Ollama)** seçildiğinde Ollama model kimliği girilir.
- NLI seçenekleri DeBERTa-v3-large, mDeBERTa-v3-base MNLI/XNLI, mDeBERTa multilingual NLI 2mil7, ERNIE-M-large INT8 (ONNX CPU), Ollama Qwen3.5-4B ve Qwen3.5-0.8B / Qwen3-1.7B / Qwen3.5-2B hakemleridir. Hazır sınıflandırıcılar NLI skorları üretir, Qwen ve özel Ollama hakemleri üç kategoriden birini seçer. Raporlar hakem kararını ayrı işaretler.
- Ollama seçildiğinde yerel Ollama sunucusu (`127.0.0.1:11434`) açık olmalı ve girilen model kimliği Ollama'ya önceden yüklenmiş olmalıdır. Model seçimi her yeni denetimin kaydında sabit tutulur. Aynı Qwen ya da Ollama modeli iki görev için seçildiğinde aynı model örneği kullanılır.
- İlk çalıştırmada model ağırlıkları gerekirse Hugging Face'den indirilir. Proje yanındaki mevcut V2 model önbelleği varsa gerekli model dosyaları yazılabilir yerel önbelleğe kopyalanır. Ağırlıklar EXE içinden ayrıca çıkarılmaz.
- Yerel API yalnızca `127.0.0.1:8765` adresini dinler ve eşleştirme anahtarı gerektirir. Geçmiş `%LOCALAPPDATA%/HalluGuard/history.sqlite3` altında tutulur. Web aramasına modelin ürettiği iddia sorguları gönderilebilir. Bu nedenle hassas cevapları göndermeden önce otomatik denetimi kapatabilirsiniz.
- Yerel model sohbetlerine bağlantı bu sürümde yoktur.

## Geliştirici

Windows'ta V2'nin mevcut Python 3.11 çalışma ortamı ve CustomTkinter ile yeniden paketleme:

```powershell
.venv/Scripts/python.exe -m pip install customtkinter onnxruntime
.venv/Scripts/python.exe Desktop/build.py all
```

Yalnızca masaüstü, uzantı veya başlatıcı kodu değiştiyse mevcut EXE'nin sıkıştırılmış çalışma ortamını kullanmak için `Desktop/build.py refresh` çalıştırılabilir.

```powershell
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe -m pytest Desktop/tests/test_service.py
```


