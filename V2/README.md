# V2 — Web kanıtıyla doğrulama

Sistem **hazır Qwen → iddialar/sorgular → web kanıtı → hazır NLI → karar kuralları** akışını kullanır. Önceki HalluDET encoder, beş risk başlığı, 16 özellikli MLP, calibrator checkpoint'i veya eğitim komutu yoktur. Projeye özel eğitim gerekmez; modeller ilk kullanımda indirilir.

## Kurulum ve kullanım

Python 3.11+ ve `requirements.txt` kullanın. Uyumlu mevcut CUDA PyTorch kurulumu korunabilir. Qwen3.5 desteği için test edilen Transformers alt sınırı 5.24.1'dir. `V1` kaynaklarına veya ağırlıklarına ihtiyaç yoktur.

```powershell
python -m pip install -r V2/requirements.txt
python V2/verify.py models
python V2/verify.py verify --planner-model qwen3.5-2b --question "Jüpiter'in yörünge süresi nedir?" --answer "Jüpiter Güneş etrafındaki turunu yaklaşık 12 Dünya yılında tamamlar." --output V2/results/jupiter.json
```

`V2` içindeyseniz `python -m web_verifier verify ...` de kullanılabilir. Jupyter için **[Verify.ipynb](Verify.ipynb)** dosyasını açın; eğitim hücresi yoktur.

| `--planner-model` | Resmî model |
|---|---|
| `qwen3.5-2b` (varsayılan) | `Qwen/Qwen3.5-2B` |
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` |
| `qwen3.5-0.8b` | `Qwen/Qwen3.5-0.8B` |

1.7B seçeneği Qwen3 ailesindedir. Aynı model bir kez yüklenir; iddia çıkarma ve sorgu üretme için ayrı çağrılarla tekrar kullanılır. Thinking kapalıdır. Qwen3.5'in yalnız metin bileşeni yüklenir; görsel encoder kullanılmaz. Qwen için CUDA varsa otomatik seçilir; `--device cpu` veya `--device cuda` ile değiştirilebilir. NLI varsayılan CPU'dadır; böylece GPU belleği Qwen'e kalır. Yeterli GPU belleği varsa `--nli-device cuda` seçilebilir. Ağırlıklar varsayılan olarak `V2/.cache/models` altında saklanır. Bellek kullanımı model, hassasiyet ve bağlam uzunluğuna bağlıdır; burada quantization zorunlu tutulmaz.

Yerel veya kendi barındırdığınız bir vLLM/SGLang sunucusu da kullanılabilir:

```powershell
python V2/verify.py verify --planner-model qwen3.5-0.8b --planner-endpoint http://localhost:8000/v1 --question "Sorunuz" --answer "Mevcut cevap." --output V2/results/result.json
```

Sunucu seçilen resmî model kimliğini sunmalı; JSON çıktısını ve `chat_template_kwargs.enable_thinking=false` parametresini desteklemelidir. Gerekirse `QWEN_API_KEY` ortam değişkeni kullanılır. Bu seçenekte soru, cevap ve sonraki turlardaki kanıt parçaları belirtilen sunucuya iletilir. NLI yerel çalışır. Sunucunun ağırlık revision'ı istemci tarafından doğrulanamaz; raporda `planner_revision=null` olur. Yerel yüklemede `--planner-revision` / `--nli-revision` ile ağırlık sürümleri sabitlenebilir.

## Kanıt ve karar akışı

1. Qwen, soru ve mevcut cevaptan bağımsız doğrulanabilir iddialar üretir. Sayı, birim, tarih, olumsuzluk ve atıfları koruması istenir. Her iddia cevapta geçen birebir alıntılara bağlanır.
2. `text`, bağımsız iddiadır. `source_spans`, özgün cevapta bir veya daha fazla karakter aralığıdır. Modelin ürettiği iddia cevaptan birebir alıntıysa konumu doğrudan eşleştirilir; yeniden yazılan iddia için modelin birebir kaynak alıntısı vermesi gerekir. Aynı özne birden fazla iddiada paylaşılabilir; iddianın özgün cevapta tek parça olarak bulunması gerekmez. Bu konum eşleştirme işlemi yeni iddia veya sorgu üretmez.
3. Qwen iddia başına turda en fazla iki sorgu üretir. Sonraki turlarda önceki sorguları ve seçili kanıtları görür. Noktalama tabanlı iddia çıkarma veya sabit kelime sorgularına sessiz dönüş yoktur.
4. Varsayılan DuckDuckGo anahtarsız canlı aramadır. Alternatifler `--search brave` (`BRAVE_SEARCH_API_KEY`) ve `--search searxng --searxng-url http://localhost:8080`.
5. Sayfa metinleri 200 kelime / 40 kelime örtüşme ile bölünür. Sorgu başına 5 sonuç, iddia başına toplam 10 URL denemesi, 20 aday ve en fazla 5 seçili parça sınırları vardır. Aynı içerik kopyaları ayıklanır.
6. Varsayılan sıralama kelime örtüşmesidir. İsteğe bağlı `--dense` (BGE-M3) veya `--rerank` (BGE reranker v2 M3) için `requirements-search.txt` kurulur. İlgililik skoru doğruluk skoru sayılmaz.
7. Hazır `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, **premise=kanıt, hypothesis=iddia** çiftinden `support`, `contradiction`, `unknown` skorlarını üretir. 512 token penceresinde uzun kanıt kırpılır; iddia korunur. Bu sınırı tek başına aşan iddiada çalışma hatası görünür ve sonuç belirsiz kalır.
8. Mevcut dar kapsamlı astronomik süre/birim kontrolü korunur. Açık eşleşen süre çatışmasında ilgili kanıtın NLI skoru düzeltilir ve aslı saklanır. Genel sayısal doğrulama değildir; `--no-numeric-checks` ile kapatılır.
9. Güçlü destek ve güçlü çelişki birlikteyse belirsizlik; aksi durumda en güçlü belirleyici kanıt kullanılır. Varsayılan eşik 0,70; en fazla üç araştırma turu vardır. MLP kullanılmaz.
10. Bir çelişkili iddia bütün cevabı `contradiction` yapar. Çelişki yoksa belirsiz/kapsanmayan iddia `unknown`; tüm iddialar destekli ve metin kapsanmışsa `support` olur. Olgusal iddia bulunamaması `unknown` olarak kalır.

Sayfa metinleri komut olarak yürütülmez. Okuyucu özel ağ adreslerini ve tehlikeli yönlendirmeleri engeller; süre/boyut sınırları uygular. DNS beklemesi ayrıca 5 saniyeyle, arka plandaki DNS işleri 4 çalışanla sınırlandırılır; DNS sonucu önbelleğe alınmaz ve gerçek bağlantı adresleri yeniden doğrulanır. PDF veya JavaScript gerektiren sayfaları mevcut okuyucu açmaz. Arama bot kontrolü veya hız sınırı gerçek hata olarak kaydedilir.

## Girdi ve çıktı

`--input` tek JSON nesnesi kabul eder:

```json
{"question":"Sorunuz", "answer":"Denetlenecek cevap."}
```

Kontrollü kanıt değerlendirmesi için aynı nesneye `evidence` ekleyip `--search snapshot` seçilebilir:

```json
{"question":"Sorunuz", "answer":"Denetlenecek cevap.", "evidence":[{"url":"https://example.org/source", "text":"Kaynak metni."}]}
```

Snapshot seçeneğinde kanıt URL'lerine ağ isteği yapılmaz; Qwen/NLI yerel modelleri ilk kullanımda yine indirilebilir. Harici etiketler veya hazır iddia listesi girişten alınmaz; iddiaları Qwen çıkarır.

JSON raporu iddiaları, kaynak aralıklarını, NLI dağılımlarını, URL/metin/tarihleri, sorgu turlarını, hataları, model sürümlerini ve cevap kararını içerir. Çıktı UTF-8'dir. `probabilities` NLI'nin kalibre edilmemiş skorlarıdır. Eşik altında kalınca etiket `unknown` olabilir; `unknown` skorunun en yüksek olması gerekmez. Tek bir genel cevap olasılığı hesaplanmaz.

`span_scores`, iddia kararlarının özgün cevap konumlarına yansıtılmasıdır; öğrenilmiş token sınıflandırıcısı değildir. Non-factual metin ayrı raporlanır, doğrulanmış olgu sayılmaz ve kelime işaretlemesinde `unknown` kalır. Qwen'in olgusal metni yanlışlıkla non-factual sayması veya yanlış ayrıştırması mümkündür; alıntı doğrulaması anlam sadakatini garanti etmez.

Yerel üretimde JSON açılışı önceden verilir ve ilk tamamlanmış JSON nesnesinde üretim durdurulur; yarım nesne tamir edilmez. Geçersiz JSON/alıntıda modelden en fazla iki kez geçerli çıktı istenir (`--planner-attempts`). Başarısız ayrıştırma veya sorgu üretiminde `unknown` ve hata raporlanır; heuristik iddia/sorgu üretilmez. `--max-input-tokens` sınırı aşılırsa cevap sessizce kırpılmaz. Uzun cevaplarda `--max-new-tokens` ve `--max-claims` ayarlanabilir.

## Kontroller

```powershell
python -m pip install -r V2/requirements-dev.txt
python -m pytest
```

Testler üç model seçimini, alıntı konumlarını, yeniden yazılan iddiaları, JSON yeniden denemesini, kanıt çatışmasını, kapsama/hata davranışını, NLI yönünü ve ağ okuyucusunun sınırlarını denetler. Birim testlerindeki model taklitleri gerçek Türkçe başarı ölçümü değildir. Gerçek model/web denemelerinin kapsamı `VALIDATION.md` içinde raporlanır.

Model kaynakları: [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), [NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli).
