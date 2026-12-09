# HalluDET-RAG kullanımı

Sistem mevcut cevabı kanıtlarla denetler: **HalluDET + çok dilli NLI + 16 → 128 → 64 → 3 evidence MLP**. Encoder ve beş eski başlık dondurulur; yeni MLP 10.627 parametrelidir. Proje kökünde `python -m rag`, taşınabilir V4 paketinde `python rag_runtime.py --action ...` kullanılır. `v4/Train.ipynb` güncel RAG eğitimini başlatır; `v4` üst proje klasörlerine ihtiyaç duymaz. ZIP yalnız kod içerir ve açılması gerekmez.

## Veri ve eğitim

İddia–kanıt kaynaklarında `question` boş olabilir. V4'ün soru-cevap başlıkları boş soru kabul etmediğinden bu örneklerde çağrılmaz: beş başlık girdisi sıfır ve `halludet_present=0` olur; çıktı `halludet_status='question_missing'` taşır. NLI ve kanıt özellikleri çalışmaya devam eder. Soru uydurulmaz; gerçek soru bulunan kayıtlarda beş başlık ve `halludet_present=1` kullanılır. MLP bu eksik özellik maskesiyle eğitilir.

NLI-TR hariç seçilen **16 kaynağın uzak okuma ve adaptörleri bağlıdır**. Kaynak manifestosu `configs/rag_sources.json`, taşınabilir V4 kopyası `v4/rag_sources.json` içindedir. Sabit toplam veya kaynak kotası yoktur: `first_n=null`, `streaming=true`, `persist_dataset=false`. Korpus, kanıt metinleri ve özellikler varsayılan olarak diske yazılmaz; RAM'de işlenir. Model ağırlıkları, model önbelleği ve sayısal raporlar saklanabilir. Sınırsız çalışmada RAM kullanımı veriyle büyür.

```powershell
python -m pip install -r requirements-rag.txt
python -m rag.prepare --check-config
python -m rag.train_remote --config configs/rag_sources.json --halludet-checkpoint bertug1911/HalluDET --output artifacts/rag/evidence_mlp.pt
```

`--check-config` ağ veya model indirmeden bağlantı/adaptör yapılandırmasını kontrol eder; gerçek kaynaklar eğitim çalıştırıldığında okunur. Kısa deneme için eğitim komutuna `--first-n 1000` eklenir. Bu seçenek birleştirilmiş akışın ilk N geçerli benzersiz kaydını sınırlar; kaynak başına kota veya küresel rastgele örneklem değildir. Taban model alanı Hub deposunu veya yerel checkpoint'i kabul eder; `--base-revision` ve `--nli-revision` ile sürüm sabitlenebilir. GPU için `--device cuda` kullanılır.

Kaynaklar aynı tür hedef sağlamaz:

- Açık destek/çelişki/belirsizlik ilişkileri, kaynak insan/silver/sentetik bilgisi korunarak kullanılır.
- Yalnız “desteklenmiyor” bilgisi bulunan örnekler `allowed_labels=["contradiction", "unknown"]` taşır. Model izin verilen olasılıkların toplamından marginal NLL öğrenir; eksik alt tür uydurulmaz.
- FCTR/FACTurk/X-Fact dünya-doğruluğu hükümleri metadata'da kalır. Bunların kanıt-saklama alıştırmaları `constructed_abstention`, `unknown` ve 0,2 ağırlıkla işaretlenir; insan NLI altın etiketi olarak sunulmaz.
- Regulation Retrieval belgeleri `evidence_pool`, `training_weight=0` rolündedir. Relevance etiketi doğruluk etiketi değildir; bu kayıtlar MLP loss ve değerlendirme başarımına katılmaz.

Kaynak bazlı ayrıntılar: [RAG_SOURCE_PLAN.md](RAG_SOURCE_PLAN.md). Ortak şema ve anotasyon kuralları: [RAG_DATASETS.md](RAG_DATASETS.md).

## Bölme ve sonuçlar

İlişkili iddia, çeviri ve belge aileleri bir arada tutularak **%90 train / %5 validation / tam %5 test** ayrımı yapılır. Tam girdinin sığmadığı durumda kesin %5'i sağlayan en büyük uygulanabilir, grupları bozmayan 20'nin katı kohort kullanılır. Dışarı ayrılan gruplar veya fazla resmî test bileşenleri sayıları ve nedenleriyle raporlanır; resmî testler eğitime geçmez. Bu normalizasyon sabit bir örnek sayısı sınırı değildir.

Validation kaybı en iyi epoch'u seçer. Ardından kaydedilen model %5 test üzerinde değerlendirilir; `.report.json` hem validation hem test metrikleri, kaynak/grup sayıları ve provenance içerir. Üç sınıflı metrikler tam etiketli pozitif ağırlıklı hedeflerde hesaplanır; kısmi hedeflerin izin verilen küme doğruluğu ve marginal loss'u ayrıca verilir. Test kayıtları eğitime veya model seçimine girmez. Gerçek ağ/şema hataları açıkça raporlanır; kaynaklar sessizce başka veriyle değiştirilmez.

Yalnız veri dosyasını özellikle dışa aktarmak isteyenler `rag.prepare --export-dataset --output-dir ...` kullanabilir. Eski `rag features --input ... --output ...` ve `rag.train_calibrator --train ... --validation ...` arayüzleri isteğe bağlıdır; normal `train_remote` bunları gerektirmez.

## Canlı web doğrulaması

```powershell
python -m rag verify --search duckduckgo --question "Sorunuz" --answer "Denetlenecek mevcut cevap." --halludet-checkpoint bertug1911/HalluDET --calibrator artifacts/rag/evidence_mlp.pt --output artifacts/rag/web.json
```

DuckDuckGo anahtar gerektirmez. Alternatif olarak `--search brave` için `BRAVE_SEARCH_API_KEY`, `--search searxng --searxng-url http://localhost:8080` için SearXNG servisi kullanılır. Varsayılan `snapshot` yalnız sağlanan kanıt metinlerini arar. Canlı sayfalar sistem talimatı veya çalıştırılacak kod olarak alınmaz. Okuyucu scriptleri çıkarır, özel adresleri ve tehlikeli yönlendirmeleri engeller; süre/boyut sınırları uygular. Arama sağlayıcısının hız sınırı veya bot kontrolü hata olarak bildirilir.

İddia başına en fazla üç tur araştırma yapılır. Sayfalar 200 kelimelik, 40 kelime örtüşmeli parçalara ayrılır; bu kelime bütçesidir. Lexical sıralama varsayılandır; `--dense` BGE-M3, `--rerank` BGE reranker v2 M3 açar. NLI girdisi **premise=kanıt, hypothesis=iddia** sırasındadır. Etiket sırası model yapılandırmasından okunur. NLI 512 token penceresinde uzun kanıtı kırpar, iddiayı korur.

Boş kanıt, çalışma hatası veya güçlü kaynak çatışması `unknown` olur. Eğitilmemiş MLP kullanılmaz; MLP verilmezse NLI eşik tabanlı başlangıç kararı vardır. Cevapta açık çelişki varsa cevap çelişki; diğer durumda belirsiz/kapsanmayan iddia varsa belirsizlik; tüm iddialar desteklenirse destek raporlanır. Skorlar bağımsız olasılık kalibrasyonu garantisi değildir.

V2 özellik sözleşmesi aynı HalluDET/NLI/retriever ağırlıklarıyla snapshot eğitiminden canlı kanıta geçişe izin verir. `calibrator_compatibility.distribution_shift=true`, arama dağılımının değiştiğini ve ampirik değerlendirme gerektiğini bildirir. Bu yazılım uyumudur; doğruluk veya kalibrasyon kanıtı değildir. Farklı model/özellik sözleşmeleri reddedilir; eski checkpoint'lerin katı karşılaştırması korunur.

JSON sonucu iddia aralıkları, kanıt URL/metin/tarihleri, araştırma turları, hatalar, özellikler ve kararları içerir. V4 token riskleri `halludet.token_scores` alanında iddiaya göre yerel konumdadır. Üstteki `span_scores`, özgün cevap konumlarına iddia kararının yansıtılmasıdır; `claim_projection_not_trained_token_classifier` etiketi taşır. Hatalı tek sayı/kelimeyi öğrenmiş yeni bir token başlığı değildir.

## Doğrulanan kapsam ve kalan ölçüm

16 kaynağın küçük gerçek örneklerinde uzak okuma ve RAM dönüşümü; anahtarsız web arama/sayfa okuma ve hazır çok dilli NLI kontrolleri çalıştırılmıştır. Bunlar tam üretim korpusuyla MLP eğitimi veya genel doğruluk benchmark'ı değildir. Yeni üretim MLP eğitimi ve kanıta bağlı ince token başlığı için tam eğitim sonucu henüz yoktur; PDF'deki F1 hedefleri gerçekleşmiş kazanım sayılmaz.

Kural tabanlı iddia ayrımı birleşik cümlelerde birden fazla olguyu bir arada bırakabilir. Kaynak doğruluğu, zaman, sayı/birim, tablo hesabı ve çok parçalı çıkarım ayrıca değerlendirilmelidir. Gerçek web dağılımında belirsiz kalma oranı ve kaynak yeterliliği ölçülmeden sonuçlar garanti olarak sunulmaz.

```powershell
python -m rag.dataset validate data/rag/examples.jsonl
python -m pytest tests/test_rag_pipeline.py tests/test_rag_dataset.py tests/test_rag_providers.py tests/test_rag_calibrator.py tests/test_rag_runtime_data.py -q
```

`data/rag/examples.jsonl` biçimi gösteren sentetik örneklerdir; gerçek eğitim veya başarım verisi değildir. Teknik kaynaklar: [NLI model yapılandırması](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/blob/main/config.json), [BGE reranker model kartı](https://huggingface.co/BAAI/bge-reranker-v2-m3).
