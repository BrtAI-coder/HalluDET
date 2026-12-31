# Doğrulama kapsamı

2026-12-10 tarihinde Python 3.11.9, PyTorch 2.15.0+cu132 ve Transformers 5.24.1 ile kontrol edildi.

- Yeni V2: **111 test geçti**. Üç modelin resmî checkpoint ve doğru yükleyici seçimi, JSON/alıntı doğrulaması, kaynak konumları, sorgu turları, hata/kapsama/çatışma davranışı, NLI sırası, sayfa okuyucu sınırları, sınırlı DNS beklemesi ve endpoint sözleşmesi kapsanır.
- V1: **135 test geçti, 1 test atlandı**. Önceki encoder/beş başlık, checkpoint, eğitim devamı ve yeni klasör/defter ayarları kontrol edildi.
- V1 paket manifesti: **49/49 dosya doğrulandı**. Eğitim defterinin klasör bulma ve gömülü manifesto hücresi ayrıca çalıştırıldı; eğitim başlatılmadı.
- Önceki deponun takip edilen **208 dosyası**, `V1/legacy` altında içerik kaybı olmadan bulundu. Git'in Windows satır sonu dönüşümleri hariç içerikler aynı.
- V2, V1 veya depo üst klasörü bulunmayan geçici bir yükleme klasöründen `models` komutunu çalıştırdı.
- V2 çalışma paketinde eski HalluDET köprüsü, MLP calibrator veya eğitim modülü yok. CLI eski checkpoint/calibrator seçeneklerini kabul etmez.
- Canlı bileşen kontrolü: DuckDuckGo iki NASA sayfası buldu; HTML okuma ve hazır NLI çıkarımı hatasız tamamlandı. Kontrollü Türkçe destek çiftinde NLI `support=0.9972` verdi. Canlı sayfalardan yalnız birer lexical parça seçilen bu bileşen denemesinde ilişki `unknown` kaldı; bu, tam Qwen araştırma akışı veya doğruluk başarısı olarak sunulmaz.

Testlerdeki model taklitleri gerçek Türkçe tespit başarımı veya model kalibrasyonu ölçümü değildir. Gerçek Qwen/NLI denemesi ayrı `validate_runtime.py` ile çalıştırılır; ayrıntılar `results/runtime-smoke.json` dosyasına yazılır. 2B/1.7B/0.8B kalite sıralaması bu testlerden çıkarılamaz.

## Gerçek modelle son çalışma

RTX 4050 Laptop GPU üzerinde **Qwen3.5-0.8B + hazır DeBERTa-v3-large NLI** ile çalıştırıldı. İki görev aynı Qwen örneğini kullandı. Sonuçlar:

| Örnek | Sonuç |
|---|---|
| Türkçe birleşik doğru cevap; gaz devi ve yaklaşık 12 Dünya yılı | İki atomik iddia, `support` |
| Aynı yörüngeyi 12 Dünya günü olarak veren cevap | Bir iddia, `contradiction` |
| Qwen sorguları → DuckDuckGo → canlı sayfalar → NLI | `support` |

Kontrollü örneklerde sayı/birim kuralı kapalıydı; çelişkiyi hazır NLI verdi. Bu birkaç örnek benchmark veya genel doğruluk garantisi değildir. 2B ve 1.7B'nin yükleyici/yapılandırma yolları test edildi; bu bilgisayarda ağırlıkları indirilip kalite karşılaştırması yapılmadı.

DNS bekleme sınırı eklendikten sonraki son koşu, önbellekteki model yüklemeleri dahil **60,33 saniye** sürdü. Kontrollü örnekler 14,33 / 5,33 saniye, canlı doğrulama 22,78 saniyeydi. Canlı koşuda bir sayfa okuma hatası kaydedildi; kalan kanıtlarla destek kararı verildi. Bu süreler bu bilgisayardaki bu örneklere aittir.

0.8B'nin resmî ağırlık dosyası SHA256 ile doğrulandı: `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. Yerel NLI için mevcut hazır model önbelleği kullanıldı; eski HalluDET modeli yüklenmedi. Son raporda varsayılan Qwen revision alanı null olabilir; deney tekrarı için açık `--planner-revision` kullanılabilir.

Gerçek küçük model denemesi, birebir iddialarda tekrar alıntı yazdırmanın gereksiz biçim hatalarına yol açabildiğini gösterdi. Birebir iddia artık doğrudan özgün metne bağlanır; yeniden yazılan iddia yine geçerli alıntı gerektirir. JSON üretimi ilk tamamlanmış nesnede durdurulur. Biçim/alıntı hataları başarısız olursa sonuç belirsiz kalır; kural tabanlı iddia/sorgu üretimi yapılmaz.

Varsayılan NLI modeli `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` olarak değiştirildi; ilk kullanımda ağırlıkları indirilir. Önceki `mDeBERTa-v3-base-mnli-xnli` modeli `--nli-model` ile seçilebilir. Aşağıdaki 10 Aralık deneme süreleri daha önceki mDeBERTa ağırlıklarına aittir.

30 vakalık NLI karşılaştırma setinde (`nli-comparison-30.json`, eşik 0.70, tüm pasajlar tek premise, günlük yok) DeBERTa-v3-large CUDA'da **23/30 doğru (accuracy 0.767, macro-F1 0.755, 24 kararlı, 6 hatalı karar, 4 yanlış contradiction)** verdi; sonuç `results/nli-comparison-30-deberta-large.json` dosyasındadır. Gruplar: tr_multi 5/6, tr_single 3/6, en_multi 5/6, en_single 6/6, tr_claim_en_evidence 4/6. Önceki kayıtlı sonuçlar: mDeBERTa-v3-base 20/30 (0.567), 2mil7 25/30 (0.767), Ollama qwen3.5:4b 28/30 (0.933), qwen3.5:9b 27/30 (0.900). Bellek/doğruluk ödünleşimi nedeniyle en yüksek skor 4B hakemdedir.

İlk 370 vakalık `difficulty-suite` (TR/EN kolay-orta-zor, TR iddia + EN kanıt, kodlama; tüm kanıt tek premise, iddialar tek hypothesis) DeBERTa-v3-large CUDA ile tüm dosyalarda koşuldu: **281/370 doğru (accuracy 0.760, macro-F1 0.556)**; hata dağılımı: support→unknown 41, contradiction→unknown 23, contradiction→support 16, support→contradiction 8, unknown→support 1. Dosyalar: tr-easy 0.778, tr-medium 0.694, tr-hard 0.750, en-easy 0.917, en-medium 0.833, en-hard 0.861, tr-claim-en-evidence-easy 0.583, medium 0.750, hard 0.806, coding-easy 0.667, coding-medium 0.600, coding-hard 0.688. Ayrıntılar `results/difficulty-suite-deberta-large-summary.json` ve `results/difficulty-<dosya>-deberta-large.json` içindedir.

`difficulty-suite` kümesi 30 yeni kayıt eklenerek 400 vakaya genişletildi (249 support, 129 contradiction, 22 unknown). İlk 370 kayıt içerik ve kimlik olarak korunmuştur. 281/370 sonucu önceki DeBERTa-v3-large deneyinin kaydıdır.

26 Aralık 2026'da ilk varsayılan NLI modeli `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (278.811.651 parametre) 400 vakanın tamamında RTX 4050 Laptop GPU üzerinde, yerel ağırlıklarla ve 0,70 karar eşiğiyle değerlendirildi. **304/400 doğru (accuracy 0,760, macro-F1 0,625, weighted-F1 0,769, macro recall 0,694)**. Kesin karar kapsamı %84,5 ve kesin kararların doğruluğu %85,50 oldu. Sınıf F1 değerleri support 0,867, contradiction 0,650, unknown 0,357. Çalışma sırasında çıkarım hatası oluşmadı. Her vakaya ait tahmin, üç NLI skoru, grup ve sınıf ölçümleri, veri ve ağırlık özetleri `results/difficulty-suite-mdeberta-base-400.json` dosyasında yer alır.

Aynı 400 vaka, aynı veri dosyası SHA-256 özetleri, aynı cihaz, aynı 512 token sınırı ve 0,70 karar eşiğiyle güncel varsayılan `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (435.064.835 parametre) modeli üzerinde de değerlendirildi. **301/400 doğru (accuracy 0,7525, macro-F1 0,6359, weighted-F1 0,7903, macro recall 0,7185)**. Kesin karar kapsamı %79,75 ve kesin kararların doğruluğu %89,66 oldu. Sınıf F1 değerleri support 0,8432, contradiction 0,7733, unknown 0,2913. Çıkarım hatası oluşmadı. Kimlikler, referans etiketleri ve dosya özetleri mDeBERTa deneyindeki 400 örnekle birebir eşleştirildi. Ayrıntılı deney kaydı `results/difficulty-suite-deberta-large-400.json` dosyasında yer alır.

26 Aralık 2026 tarihinde `Xenova/ernie-m-large-mnli-xnli` modelinin yerel INT8 ONNX sürümü de aynı 400 vaka, veri dosyası SHA-256 özetleri, 512 token bağlam sınırı ve 0,70 karar eşiğiyle değerlendirildi. ONNX Runtime 1.32.0, Intel Core i5-14500HX ve dört CPU iş parçacığı kullanıldı. **286/400 doğru (accuracy 0,7150, macro-F1 0,5581, weighted-F1 0,7347, macro recall 0,5869)**. Kesin karar kapsamı %83,75 ve kesin kararların doğruluğu %82,69 oldu. Sınıf F1 değerleri support 0,8337, contradiction 0,6337, unknown 0,2069. Çıkarım hatası oluşmadı. Sonuçlar `results/difficulty-suite-ernie-m-large-int8-400.json` dosyasında saklanmaktadır. ERNIE-M süreleri CPU'da, önceki iki modelin süreleri GPU'da ölçülmüştür.

`qwen3.5:4b` (4,2 milyar parametre, Q4_K_M), Ollama 0.40.16 ile aynı 400 sabit kanıt örneğinde değerlendirilmiştir. Kaynak dosyalarının SHA-256 özetleri, iddia kimlikleri ve referans etiketleri diğer model deneyleriyle eşleşmektedir. GPU üzerinde düşünme kapalı, temperature 0, seed 42, bağlam 2048 token ve yapılandırılmış JSON etiket çıktısı kullanıldı. Üretici hakem doğrudan üç etiket arasından seçim yaptığı için NLI karar eşiği uygulanmadı. **356/400 doğru (accuracy 0,8900, macro-F1 0,7970, weighted-F1 0,8848, macro recall 0,7467)**. Kesin karar kapsamı %97,25 ve kesin kararların doğruluğu %88,95 oldu. Sınıf F1 değerleri support 0,9195, contradiction 0,8653, unknown 0,6061. Çıkarım hatası veya yeniden deneme olmadı. Toplam çalışma süresi 372,15 saniyedir. Ayrıntılı çıktı `results/difficulty-suite-qwen3.5-4b-400.json` dosyasındadır. Dört modelin Word raporları V2 klasöründedir.

```powershell
python -m pytest
python -m pytest -c V1/pytest.ini V1
python V1/verify_files.py
python V2/validate_runtime.py --planner-model qwen3.5-0.8b --device cuda --live
```

`validate_runtime.py` yalnız seçilen Qwen modelini indirir, hazır NLI'yi kullanır ve birkaç kontrollü/canlı örnek çalıştırır. Genel doğruluk benchmark'ı değildir; NLI için mevcut yerel ağırlık klasörü `--nli-model` ile verilebilir. Kontrollü iki örnekte astronomik sayı/birim kuralı kapalıdır; NLI'nin kendi çıktısı görünür. Canlı örnekte normal varsayılanlar kullanılır.
