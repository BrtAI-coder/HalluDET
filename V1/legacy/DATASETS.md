# Veri setleri ve iki düzeyli eğitim

Encoder birleşimi güncellemesi: 26 Kasım 2026. PsiloQA + TokenHD + RAGTruth-TR artık `data/encoder/` altında toplam 211.692 kullanılabilir kayıtla hazırdır; 190.523 eğitim ve 21.169 test kaydı bulunur. Türkçe kaynak için `prepare_ragtruth_tr.py`, tam veri hazırlama ve etiket politikası için `ENCODER.md` kullanılır. Aşağıdaki sinyal/calibrator açıklamaları önceki mimariye aittir; güncel encoder ek bir LLM'den sayısal sinyal çıkarmaz.

Önceki kaynak araştırmasının kontrol tarihi: 2 Kasım 2026. Hedef kodlama: `0 = doğru/desteklenmiş`, `1 = halüsinasyon`. Aşağıdaki sıralama bu projenin cevap ve token/span sınıflandırma ihtiyacına göre mühendislik önerisidir; veri setlerinin deneysel olarak birbirinden üstün olduğunu gösteren bir sıralama değildir.

Bu kaynakların çoğu hazır `hidden_state + entropy + NLL + tüm tutarlılık sinyalleri` tabloları sunmaz. Etiketli metin, kaynak belgeler, hata aralıkları veya alternatif cevaplar sağlarlar. Sayısal sinyaller hedef model/checkpoint ile çıkarılmalıdır. Hazır span aralıkları çoğu zaman karakter indeksidir; projemiz token indeksleri bekler.

## Öncelikli kaynaklar

| Veri seti | Kapsam ve kullanım | Etiket dönüşümü / sınır |
|---|---|---|
| [LongFact++ annotations](https://huggingface.co/datasets/obalcells/longfact-augmented-annotations) ve [LongFact annotations](https://huggingface.co/datasets/obalcells/longfact-annotations) | Açık uçlu uzun cevaplarda varlık/span anotasyonları. Token probe için ana adayım. | `Supported → 0`, `Not Supported → 1`. `Insufficient Information` için açık politika gerekir; varsayılan önerim etiketsiz bırakmak. Araştırmanın desteklenmeme hedefini aynen izlerseniz bunu 1 saymayı ayrıca belgeleyin. Cevabın tamamına ilişkin etiket kapsamını ayrıca denetleyin. |
| [RAGTruth](https://github.com/ParticleMedia/RAGTruth) | Yaklaşık 18 bin cevap; QA, özetleme ve veriden metne üretim; insan anotasyonlu hata spanları. Kaynağa bağlılık için güçlü ana aday. | Hatalı span tokenları 1; eksiksiz etiketlenmiş kalan bölüm 0. Cevap etiketi, kapsam tam ise herhangi bir hata spanı bulunmasına göre türetilebilir. `implicit_true`, gerçek dünyada doğru ama bağlamda desteklenmeyen bilgiyi ayırır; dünya doğruluğuyla kaynak bağlılığını karıştırmayın. |
| [FAVA](https://huggingface.co/datasets/fava-uw/fava-data) | Sentetik eğitim verisi ve ayrı insan anotasyonlu değerlendirme; entity, relation, contradictory, invented, subjective, unverifiable hata türleri. | Hata türlerini hedefe göre ikili etikete indirin. Düzeltilmiş/işaretli metin yerine asıl hatalı cevabı skorlayın; düzeltme etiketleri modele girdi olmasın. `subjective`/`unverifiable` otomatik olarak olgusal yanlış demek değildir. [Resmî işlem akışı](https://github.com/abhika-m/FAVA). |
| [HalluEntity](https://huggingface.co/datasets/samuelyeh/HalluEntity) | Biyografi cevaplarında varlık konumları ve etiketler. Küçük, ince taneli kontrol/değerlendirme için uygun. | `entity_label=false → 1`, `true → 0`. Etiket yönü ters çevrilmeli. Varlık etiketleri arka planın bütünüyle doğrulandığı anlamına gelmez. |
| [HaluEval](https://github.com/RUCAIBox/HaluEval) | 35 bin örnek; QA, diyalog, özetleme ve genel cevaplar. Cevap calibrator'ı için çeşitlilik sağlar. | Doğru cevap 0, üretilmiş halüsinasyonlu cevap 1; genel bölümde `Yes → 1`, `No → 0`. Orijinal task verisinde güvenilir token etiketleri hazır değildir; cevap etiketini her tokena kopyalamayın. |
| [SelfCheckGPT / WikiBio](https://huggingface.co/datasets/potsawee/wiki_bio_gpt3_hallucination) | 238 değerlendirme kaydı, cümle anotasyonları ve kayıt başına 20 alternatif pasaj. Tutarlılık sinyallerini denemek için özellikle uygun. | `accurate → 0`, `minor_inaccurate/major_inaccurate → 1` seçilebilir. Cümle etiketi gerçek ince taneli token etiketi değildir. Ana eğitim havuzu yerine ayrı değerlendirme için öneririm. |
| [HaluBench](https://huggingface.co/datasets/PatronusAI/HaluBench) | 14.900 değerlendirme örneği; finans, biyomedikal ve diğer bağlamlı QA alanları. Cevap düzeyinde alan dışı kontrol. | `PASS → 0`, `FAIL → 1`; token spanları yok. Resmî bölüm testtir. HaluEval/RAGTruth kökenli kayıtlar içerdiğinden bu kaynaklarla eğitilmiş modelde örtüşmeleri temizlemeden bağımsız test saymayın. Kartta CC-BY-NC-2.0 lisansı belirtiliyor. |
| [HealthBench annotations](https://huggingface.co/datasets/obalcells/healthbench-annotations) | Sağlık konuşmalarında varlık anotasyonları; burada önerilen kaynak ham HealthBench değil, probe projesinin anotasyonlu türevidir. | Token/span alan dışı testi için ayırın. Görünen resmî bölüm testtir; eğitim havuzuna katmayın. Desteklenmiş/desteklenmemiş/belirsiz etiket politikasını LongFact ile tutarlı tutun. |
| [RAGTruth-TR](https://huggingface.co/datasets/newmindai/RAGTruth-TR) | Birleşik encoder verisine eklendi: 17.790 ham kayıttan 17.608 kullanılabilir Türkçe kayıt. RAGTruth-processed verisinin Gemma ile çevrilmiş türevi. | Karakter aralıkları doğrulanır; çeviride anotasyon sayısı değişen veya aralığı bozuk 182 kayıt ayrı raporlanır. Satır içi özgün `split` korunur; birleşik protokol yaklaşık 90/10'dur. Çevirisi farklılaşan prompt'lar özgün İngilizce kaynak kimlikleriyle aynı grupta tutulur. Tam kaynak prompt'u girdide saklanır; kısa encoder'da kırpılma raporlanır. |

Türkçe sürümün kartındaki açıklayıcı örnek ile gerçek alan şeması aynı değil; gerçek görünümde `prompt`, `answer`, `labels`, `split` alanları yer alıyor. Bu nedenle dönüştürmeden önce alanlar ve ofsetler doğrulanmalı. [Veri kartı](https://huggingface.co/datasets/newmindai/RAGTruth-TR/raw/main/README.md).

## Hangi sinyaller nereden gelir?

| Sinyal ailesi | Gerekli girdi | Bu kaynaklardan elde edilmesi |
|---|---|---|
| Token NLL, entropy, olasılık, margin, gini | Hedef modelde aynı prompt ve sabit cevap üzerinde forward | Listelenen metinlerden yeniden hesaplanır; genellikle hazır değil |
| Token hidden-state ve cevap pooled hidden-state | Aynı hedef model/checkpoint/katman | Yeniden çıkarılır; başka modelin ham hidden koordinatları kopyalanmaz |
| Anlamsal/sözcüksel tutarlılık | Aynı soruya alternatif cevaplar | SelfCheckGPT hazır alternatifler sağlar; diğerlerinde yoksa eksik bırakılır veya hedef modelden ayrıca örneklenir |
| Kaynakla desteklenme/benzerlik gibi ek özellikler | Cevap ve referans bağlamı | RAGTruth, HaluEval ve FAVA gibi kaynaklı örneklerden hesaplanabilir; bunlar metin/veri imkânıdır, hazır sayısal sinyal değildir |
| Belirsizlik tekrarı / öz değerlendirme | Hedef model üzerinde ek geçişler | MC dropout destekleniyorsa ve öz değerlendirme açıksa yeniden hesaplanır |

Kaynağa bağlılık sinyalleri üretmek için bir NLI/retrieval modeli kullanmak isterseniz bunu ayrıca bağlamalısınız; datasetin referans metin içermesi bu kodun otomatik NLI hesabı yaptığı anlamına gelmez. Dinamik özellikler `features` veya `context_features` yoluyla sağlanabilir.

## Birleşik CSV ve eğitim

PsiloQA'nın tam sürümü `data/raw/psiloqa` altında, 63.040 eğitim ve 7.004 test kaydıyla hazırdır. Hazır akış için `python llm_hall_v1.py --config configs/psiloqa.json` kullanın. Otomatik sinyal çıkarma, ilk N sınırı ve test modu [PSILOQA.md](PSILOQA.md) içinde açıklanır. Bu kullanıcıya özel %90/%10 ayrımında kaynak/soru grupları korunur; özgün resmî bölümler birleştirilip yeniden ayrılmıştır.

Kendi veriniz için `configs/datasets.json`, `data/raw/train.csv` dosyasını okuyan genel bir yerel kaynak tanımıdır. CSV başlangıçta yalnız `question,answer,label` başlıklarını içerir; kendi kayıtlarınızla doldurun. `label=0` doğru/desteklenmiş, `label=1` halüsinasyonlu cevap anlamındadır. Yalnız genel cevap modeli için aşağıdaki komutları kullanın. Dil modeli sabit kalır.

```powershell
python prepare_datasets.py --manifest configs/datasets.json --score-model LiquidAI/LFM2.5-230M
python llm_hall_v1.py --config configs/train_answer.json
```

İlk komut mevcut cevaplardan forward ile sinyalleri çıkarıp `data/prepared/merged.csv` dosyasını yazar; ikinci komut yalnız cevap calibrator'ını eğitir. Çıktılar `artifacts/answer_only` klasörüne yazılır. Kullanım: `python llm_hall_v1.py --config configs/train_answer.json --mode U --scoring C --no-token-log`. Önceki RAGTruth/HaluEval örnekleri ve harici veri setlerine sabitlenmiş deney ayarları temizlenmiştir.

İki modeli birlikte eğitmek için kaynağınızda ayrıca token/span etiketleri bulunmalıdır. Uygun kaynağı manifestte tanımladıktan sonra sinyal çıkarma komutuna `--include-hidden` ekleyebilir ve eğitimde `--config configs/train_joint.json` kullanabilirsiniz. Yalnız genel cevap etiketi tokenlara kopyalanmaz. Başlangıç CSV'si tek başına birlikte eğitim için yeterli değildir.

**Yeni kaynak eklemek.** Manifestin `sources` listesine her kaynak için bir kayıt ekleyin. `path` manifestin klasörüne göre çözülür. CSV, TSV, JSON dizileri, JSONL ve Parquet desteklenir. Parquet için `pyarrow` gerekir. Hugging Face Hub’dan akışla okumak için `datasets` paketini kurun ve `path` yerine `hf_dataset` belirtin. Örneğin `{"name":"LongFact++","adapter":"longfact","hf_dataset":"obalcells/longfact-augmented-annotations","hf_config":"Llama-3.3-70B-Instruct"}`. `revision` ile veri sürümünü sabitleyebilirsiniz. Her model alt kümesi için ayrı bir kayıt eklenebilir.

HF kimliklerini doğrudan liste olarak da verebilirsiniz. Aşağıdaki yer tutucuları kendi veri seti kimliklerinizle değiştirin.

```powershell
python prepare_datasets.py --hf-datasets sahip/veri-A sahip/veri-BC sahip/veri-ABC --output data/prepared/merged.csv
python llm_hall_v1.py --mode T --train-target answer --train-csv data/prepared/merged.csv --calibrator artifacts/calibrator.json
```

Aynı listeyi bir JSON dosyasında `["sahip/veri-A", "sahip/veri-BC", "sahip/veri-ABC"]` olarak saklayıp `--manifest` ile kullanabilirsiniz. Bilinen HF kimlikleri ilgili dönüştürücüyü seçer. Diğer kimlikler genel şemayı kullanır. Özel sütun adları, etiket yönü veya varsayılanı olmayan HF konfigürasyonu için aşağıdaki gibi kaynak nesnesi kullanın.

```json
{
  "name": "yerel-qa",
  "adapter": "generic",
  "path": "../data/raw/qa.jsonl",
  "split": "train",
  "columns": {"question": "query", "answer": "reply", "label": "verdict", "model_id": "generator"},
  "label_map": {"SUPPORTED": 0, "UNSUPPORTED": 1, "UNKNOWN": null},
  "signal_fields": {"retrieval_score": "similarity", "retriever_type": "retriever"}
}
```

`generic` kaynaklarında standart sütunlar doğrudan kullanılır. Tüm dönüştürücülerde, açık bir `signal_fields` eşlemesi verilmemişse ek sayısal sütunlar keşfedilir. JSON nesnelerindeki `signals` ve `features` da okunur. Bildirilmiş sinyaller sayı, boolean, kategori, liste veya nesne olabilir. Örneğin `{"backend":"dense","rerank":[0.2,0.7]}` verisi `backend=dense`, `rerank/0`, `rerank/1` sütunlarını üretir. Kategori alanlarını düşük çeşitlilikte tutun. Ham metinler `question`, `answer` veya `context` alanına aittir. Kullanımda harici sinyaller için aynı ad ve kodlamayı sağlayın. Bir kaynaktaki eksik ölçümler CSV’de boş kalır.

`top_k`, `top_p`, `temperature` ve tanınan diğer üretim ayarları sabit metadata sütunlarında saklanır. Bu değerler kaynakta veya `generation_config` nesnesinde varsa taşınır. Kaynağa özel sayısal kimlikleri ve ek metadata alanlarını `"metadata_fields": ["experiment_id", "batch"]` ile bildirebilirsiniz. Bunlar birleşik CSV’nin `metadata` sütununda JSON olarak saklanır ve sinyal keşfinden çıkarılır.

Yalnızca etiket ve hazır sinyal içeren kayıtlar da birleştirilebilir. Soru veya cevap metni bulunmayan satırlarda ilgili sütun boş kalır. Cevap metninden hesaplanan ölçümler için özgün cevap, karakter anotasyonlarını eşlemek için de anotasyonun ait olduğu metin gerekir.

Hazır dönüştürücüler `ragtruth` (özgün sürümde `source_info` yolu gerekli, işlenmiş İngilizce ve Türkçe sürümler de desteklenir), `halueval`, `halubench`, `longfact`, `healthbench`, `halluentity`, `selfcheck` ve `fava` adlarıyla seçilir. `fava` yayımlanmış sentetik referans/pasaj şablonunda düzeltmeleri ayırır ve özgün cevabı doğrular. `selfcheck` cümle anotasyonlarını cevap etiketi için kullanır. Kişi adları, alıntılar ve çevrilmiş spanlarda ofsetleri örnekleyerek kontrol edin. Varsayılan işlem hatalı bir kayıtta durur ve önceki CSV’yi korur. Geçerli kayıtlarla devam etmek için `--rejects data/prepared/rejected.json` kullanın. Bu rapor kaynak, kayıt numarası ve nedeni içerir.

**Sinyaller ve etiketler.** İlk dört sütun `model_id,question,answer,label` olur. `model_id` cevabı üreten modeldir ve bilinmiyorsa boş kalır. `model` aktivasyonların kaynak modelini belirtir. Özgün genel etiketi olmayan kayıtlar token eğitimine katılabilir. Kısmi anotasyonlarda yalnız bilinen tokenlar loss’a girer. Karakter aralıkları özgün cevap üzerinde doğrulanır ve fast tokenizer ofsetleriyle token aralıklarına çevrilir. Sıfır ve bir, sırasıyla desteklenmiş ve halüsinasyon olarak etiketlenmiş örneği gösterir. `target_kind` veri setinin etiket tanımını saklar.

- Parametresiz hazırlama metin ölçümlerini hesaplar, mevcut sayısal sinyalleri, aktivasyonları ve token kayıtlarını taşır. Hazır token kayıtları yoksa karakter anotasyonları CSV’de saklanır.
- `--tokenizer MODEL` karakter anotasyonlu cevaplarda token kayıtlarını ve sözcüksel özellikleri oluşturur.
- `--score-model MODEL` özgün, etiketli cevabı sabit tutarak NLL, entropi ve olasılık sinyallerini çıkarır. `--include-hidden` eklenirse pooled ve token aktivasyonları da saklanır. `--revision` model sürümünü sabitler. Vektörlü CSV’nin disk ve eğitim belleği ihtiyacı yüksek olabilir.
- Farklı modellerin ham aktivasyonları aynı koordinat sisteminde toplanmaz. Birleşik veride birden çok koordinat sistemi varsa karma eğitim hedef modele uyan tek sistemi kullanır. Eşleşme belirsizse ortak skaler sinyalleri kullanır. Ham vektörler CSV’de kalır.

**Veri bölümleri.** Satır ve dosya düzeyindeki resmî test/validation bölümleri korunur. Bölümü belirtilmemiş yerel satır `unspecified` olarak yazılır. Yalnız gerçekten eğitim için seçtiğiniz kaynaklara `split: train` verin. Aynı soru, ortak kaynak veya açık `group_id` ile bağlanan kayıtlar birlikte tutulur. Testle çakışan grup testte kalır. Metinleri farklı çeviriler için ortak `group_id` sağlayın. Tam yinelenen satırlar tekilleştirilir. Bu kontrollerin ardından her iki eğitici yalnız `split=train` satırlarını kullanır. Ayrı cevap CSV’si veya token JSONL dosyası kullanan eski akış CLI üzerinden desteklenir.

Başarılı birlikte eğitim (`configs/train_joint.json`) `artifacts/calibrator.json`, `artifacts/token_calibrator.json` ve ikisini hash ile eşleyen `artifacts/model_bundle.json` dosyalarını üretir. Yalnız cevap eğitimi (`configs/train_answer.json`) `artifacts/answer_only` altında cevap modeli ve raporlarını üretir. Veri çeşitliliğinin katkısını ayrı tutulan modeller ve kaynaklar üzerinde ölçün. Token sınıfları dengesiz olabildiği için doğrulukla birlikte pozitif sınıf recall, F1 ve kalibrasyonu da okuyun.

İki modeli birlikte kullanmak için:

```powershell
python llm_hall_v1.py --config configs/train_joint.json --mode U
```

Model paketi iki dosyanın varlığını/hash'ini kontrol eder ve cevap ile token için eğitilmiş modelleri zorunlu yükler. `model`/`revision` ayarlarının özellikleri çıkarırken kullandığınız hedefle aynı olmasını sağlayın. Ham hidden-state için uyum ayrıca kodda denetlenir.

Sonuçta aynı yanıtta:

```json
{
  "answer_hallucination_score": 0.63,
  "token_scores": [
    {"index": 0, "hallucination_score": 0.08},
    {"index": 1, "hallucination_score": 0.79}
  ]
}
```

Bu sayılar yalnız biçim örneğidir. Genel cevap skoru token skorlarının ortalaması veya maksimumuyla değiştirilmez. Önceki `hallucination_probability` alanı da korunur. Yalnız bir modeli eğitmek isteyenler `--train-target answer` veya `token` kullanabilir; bununla birlikte model paketi üretmeyin. CLI varsayılan eğitim hedefi artık `both`.
