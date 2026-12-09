# LLM halüsinasyon risk dedektörü

**Yeni HalluDET-RAG eklentisi:** mevcut V4 checkpoint'ini web/snapshot kanıtları ve üç sınıflı NLI + MLP ile birleştiren `rag/` modülü eklendi. Kullanım: [RAG.md](RAG.md). Güncellenen veri seti şeması ve örnekler: [RAG_DATASETS.md](RAG_DATASETS.md), `data/rag/examples.jsonl`. V4'ün taşınabilir `Train.ipynb` defteri bu akışı da çalıştırır; tam korpus üzerinde yeni üretim MLP eğitimi henüz tamamlanmamıştır.

**Güncel RAG veri seçimi:** NLI-TR hariç 16 kaynak, varsayılan örnek sınırı olmadan çalışma anında uzak kaynaktan okunur; veri seti varsayılan olarak yerel diske yazılmaz. İsteğe bağlı `--first-n N` ilk N sınırıdır. %5 bağımsız test ve %5 validation korunur. 16 kaynağın okuma/dönüşüm adaptörleri bağlıdır. Doğrudan, kısmi, kurulmuş belirsizlik ve sıfır ağırlıklı kanıt havuzu rolleri korunur; ayrıntılar [RAG_SOURCE_PLAN.md](RAG_SOURCE_PLAN.md), manifest `configs/rag_sources.json` içindedir. Eğitimden sonra ayrılan %5 test kaydedilen modelle değerlendirilir. Anahtarsız canlı web için `--search duckduckgo` kullanılabilir; snapshot→canlı geçişinde aynı özellik sözleşmesi korunur ve dağılım değişimi raporlanır.

Önceki encoder akışının giriş dosyası **`encoder_hallucination.py`**: soru ve mevcut cevabı işleyen ortak çok dilli encoder, beş ayrı tahmin başlığı ve dört çıktı kullanır: token riski, cevap riski, token güveni ve cevap güveni. Encoder ve başlıklar birlikte eğitilir. PsiloQA + TokenHD + Türkçe RAGTruth-TR birleşik veri seti hazırdır. Önceki sayısal sinyal/calibrator sistemi `llm_hall_v1.py` içinde ayrı olarak korunmuştur.

Toplam **soru + kaynak + cevap + özel token** penceresi 1024 tokendır. Varsayılan encoder, uzun bağlamı doğal olarak destekleyen `jhu-clsp/mmBERT-small` modelidir; yerel dosyalar `models/multilingual-mmbert-small` içindedir. Hızlı sürüm GPU üzerinde otomatik BF16/FP16, fused AdamW, küçük belge batch'leri, token önbelleği ve CPU ön hazırlığı kullanır. Encoder, beş başlık, üç epoch ve tüm seçilmiş eğitim verisi korunur. Yeni eğitim çıktıları `artifacts/encoder-fast` altına yazılır; eski checkpoint'ler kendi tokenizer ve pencere ayarlarıyla kullanılabilir.

## Önceki encoder sistemi: hızlı başlangıç

PowerShell'de sanal ortamı etkinleştirmeden çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-encoder.txt

# NVIDIA GPU için; bu bilgisayarda kurulmuş ve doğrulanmıştır.
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt --use-feature=truststore

# Karıştırılmış birleşik eğitim verisinin ilk N örneği; N burada 1000
.\.venv\Scripts\python.exe encoder_hallucination.py --config configs/encoder.json --max-train-samples 1000

# Ayrılmış test kümesinin ilk 100 örneği
.\.venv\Scripts\python.exe encoder_hallucination.py --config configs/encoder.json --mode E --max-test-samples 100

# Soru ve cevabı vererek dört skoru al
.\.venv\Scripts\python.exe encoder_hallucination.py --config configs/encoder.json --mode U --question "Türkiye'nin başkenti neresidir?" --answer "İstanbul."
```

Eğitim başlangıcındaki `[AYGIT]` satırında `device=cuda` ve `precision=bf16` görülmelidir; NVIDIA GPU'yu zorunlu tutmak için `--device cuda` ekleyin. Sanal ortamdaki PyTorch sürümü `2.15.0+cu132` olarak kurulmuştur. Önbellek `artifacts/token_cache` altındadır; metin, etiket, tokenizer veya pencere politikası değişirse eski girdiler yeniden kullanılmaz. İlk N sınırı tokenlaştırmadan önce uygulanır. `training_report.json` gerçek hız, GPU belleği, cache hit/miss ve kullanılan hesaplama yollarını içerir. Optimizasyonlar eğitim hedefini korur; karma hassasiyet ve dropout batch sırası nedeniyle sayısal sonuçlar birebir aynı olmak zorunda değildir.

`--max-train-samples` verilmezse 190.523 eğitim kaydı kullanılır; test bölümü 21.169 kayıttır. Toplam kullanılabilir 211.692 kayıt vardır: 70.013 PsiloQA, 124.071 TokenHD ve 17.608 Türkçe RAGTruth-TR. İlk 1.000 eğitim örneği 325 PsiloQA, 591 TokenHD ve 84 RAGTruth-TR kaydı içerir. PsiloQA'daki 31 ve RAGTruth-TR'deki 182 şüpheli/geçersiz anotasyon nedenleriyle `data/encoder/rejects.json` içinde ayrılmıştır. Kaynak/soru grupları eğitim ve test arasında örtüşmez. Veri hazırlanmıştır; tam eğitim kendiliğinden başlatılmış değildir.

`[HAL]` işaretleri girdi metninden çıkarılır, yalnız etiket üretmek için kullanılır. Fast tokenizer `offset_mapping` ile etiketleri yeni encoder tokenlarına taşır. TokenHD'nin yumuşak token hedefleri korunur; kaynakların genel hedefi “cevap içinde halüsinasyon var mı?” olacak şekilde tanımlanmıştır. Güven değerleri başlık uyumu ve entropiden türetilen **kalibre edilmemiş** tahminlerdir; olgusal doğruluk garantisi değildir.

RAGTruth-TR'de kaynak bağlamını içeren tam `prompt`, soru girdisi olarak korunur; cevap içindeki hata aralıkları token etiketlerini sağlar. Buradaki hedef **kaynakta desteklenmeyen içerik**tir. Kaynak bütçesi dinamiktir: tüm soru ve cevap 1024 tokena sığıyorsa soru kırpılmaz; uzun cevaplarda yaklaşık 256 cevap tokenı ayrılır ve kalan alan soru/kaynağa verilir. Hâlâ sığmayan soruların kırpılması eğitim/test raporlarında sayılır; cevap tamamen örtüşen pencerelerle kapsanır. Veri yeniden gruplandığı için önceki bölümlerle eğitilmiş checkpoint'i yeni test kümesinde kullanmadan önce yeniden eğitin; örtüşme denetimi karışan kayıtları engeller.

Mimari, veri politikası, tam eğitim/test ve yeniden hazırlama: **[ENCODER.md](ENCODER.md)**.

## Önceki sayısal sinyal sistemi

Aşağıdaki bölümler `llm_hall_v1.py` ile çalışan önceki sistemi açıklar. Yeni encoder eğitimi için yukarıdaki komutları kullanın.

Bu araç model davranışından **risk tahmini** yapar. Kaynak taraması veya iddiaların olgusal doğrulamasını yapmaz. Bir model tutarlı ve kendinden emin biçimde yanlış cevap verebilir. Formül modu kalibre edilmemiş bir heuristiktir; eğitilmiş modelin çıktısının olasılık olarak güvenilirliği de temsil edici, bağımsız etiketli verilerle ölçülmelidir.

## Kurulum

Python 3.11 ile doğrulandı. Sanal ortam önerilir:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Yalnızca sayısal CSV eğitimi PyTorch gerektirir. Metinlerden anlamsal sinyal hesaplama veya canlı model kullanımı için:

```powershell
python -m pip install -r requirements-inference.txt
```

CUDA kullanacaksanız sisteminizle uyumlu PyTorch paketini kurun. GPU yoksa CPU seçilir. Transformers ve sentence-transformers yalnızca ilgili işlem başladığında içe aktarılır; modeller ilk kullanımda indirilebilir.

## PsiloQA ile hazır eğitim ve test akışı

Tam veri: **70.044 kayıt**, 14 dil. Kaynak/soru grupları korunarak **63.040 eğitim** ve **7.004 test** örneği ayrıldı. Veri dosyaları `data/raw/psiloqa` altındadır. Bu %90/%10 protokolü kullanıcının talebiyle özgün train/validation/test bölümlerini birleştirir; özgün benchmark ayrımı değildir. Türkçe bulunmaz. Kaynak ve lisans: [PsiloQA, CC BY 4.0](https://huggingface.co/datasets/s-nlp/PsiloQA).

```powershell
# Tam eğitim: yalnız genel cevap sınıflandırıcısı
python llm_hall_v1.py --config configs/psiloqa.json

# İlk N etiketli eğitim örneğiyle deneme
python llm_hall_v1.py --config configs/psiloqa.json --max-train-samples 1000

# Tüm test kümesinde eğitilmiş model ve formülü karşılaştır
python llm_hall_v1.py --config configs/psiloqa.json --mode E

# Eğitimden önce yalnız formülü test et
python llm_hall_v1.py --config configs/psiloqa.json --mode E --eval-scoring F

# Hızlı test: yalnız ilk 100 test örneği
python llm_hall_v1.py --config configs/psiloqa.json --mode E --max-test-samples 100

# Eğitilmiş modelle etkileşimli kullanım
python llm_hall_v1.py --config configs/psiloqa.json --mode U --no-token-log
```

Ham cevaplardan sinyaller T/E modunda otomatik çıkarılır ve `artifacts/psiloqa/signals` altında önbelleğe alınır. İlk N sınırı forward'dan önce uygulanır; sınır verilmezse tüm ilgili bölüm işlenir. Veri hazırdır; tam veri üzerinde sinyal çıkarma/eğitim komutu çalıştırıldığında başlar. Genel test skoru **Macro-F1 × 100**'dür; accuracy, pozitif sınıf precision/recall/F1, balanced accuracy, ROC-AUC, Brier, log loss, confusion matrix ve dil bazlı sonuçlar da `artifacts/psiloqa/evaluation.json` dosyasına yazılır. Test kayıtlarından yeni cevap üretilmez ve test sırasında ağırlıklar güncellenmez.

Kurulum, yeniden indirme, sinyal kapsamı ve protokol ayrıntıları: [PSILOQA.md](PSILOQA.md).

## Kendi verinizle genel cevap modelini eğitme

`data/raw/train.csv` dosyasını kendi `question,answer,label` kayıtlarınızla doldurun. `label=0` doğru/desteklenmiş, `label=1` halüsinasyonlu cevap demektir. UTF-8 CSV kullanın; virgül ve satır sonu içeren metinleri CSV kurallarına göre tırnaklayın. İsteğe bağlı `context` sütununa kaynak metni ekleyebilirsiniz. Eğitim verisinde iki sınıf da bulunmalı; aynı soruya ait cevaplar bağımsız test kümesine dağılmamalıdır. Hazır boş şablonla eğitim başlatılamaz.

```powershell
python -m pip install -r requirements-inference.txt
python prepare_datasets.py --manifest configs/datasets.json --score-model LiquidAI/LFM2.5-230M
python llm_hall_v1.py --config configs/train_answer.json
```

İlk komut bağımlılıkları kurar. İkinci komut veri setindeki mevcut cevapları değiştirmeden forward ile sinyalleri çıkarır ve `data/prepared/merged.csv` dosyasını üretir; yeni cevap ürettirmez. Üçüncü komut bu sinyallerden yalnız genel cevap sınıflandırıcısını eğitir. LLM ağırlıkları sabit kalır. Bu başlangıç akışında hidden-state toplanmaz ve token modeli eğitilmez. `configs/datasets.json` genel yerel veri kaynağını, `configs/train_answer.json` eğitim ayarlarını içerir.

Eğitimden sonra kullanım:

```powershell
python llm_hall_v1.py --config configs/train_answer.json --mode U --scoring C --no-token-log
```

Model dosyası ve raporlar `artifacts/answer_only` altında oluşur. Hedef modeli değiştirirseniz özellik çıkarma komutundaki `--score-model` ile eğitim ayarındaki `model` değerini birlikte güncelleyin. Sabit bir checkpoint için hazırlama komutunda `--revision`, eğitim ayarında `revision` kullanın. Ayar dosyalarındaki göreli yollar ilgili ayar dosyasının klasörüne göredir.

## Hazır sayısal sinyallerden eğitim

```powershell
python llm_hall_v1.py --mode T --train-target answer --train-csv train_data.csv --calibrator artifacts/calibrator.json --output-dir artifacts
```

Kaynak kodun başındaki ayarlar ve argümansız çalıştırma korunur. Kullanıcıya özel mutlak CSV yolu kaldırılmıştır; varsayılan dosya çalışma klasöründeki `train_data.csv` dosyasıdır. Bütün komutlar için `python llm_hall_v1.py --help` kullanılabilir.

Örnek ham CSV:

```csv
question,label,NLL_avg,avg_ent,custom_signal
Türkiye'nin başkenti nedir?,0,0.4,1.2,0.1
Örnek yanlış cevap,1,2.7,3.5,0.9
```

Bu iki satır yalnızca biçimi gösterir; güvenilir eğitim için yeterli değildir. `label=1` yanlış/halüsinasyon, `label=0` doğru anlamındadır. `true/false`, `yes/no`, `evet/hayır` gibi etiketler de desteklenir. Eksik özellikler boş bırakılabilir. Her etiketli satırda en az bir kullanılabilir özellik bulunmalıdır. Geçersiz etiketli satırlar sayıları bildirilerek atlanır; bozuk başlık/satır yapıları reddedilir.

Varsayılan olarak metadata dışındaki sayısal sütunlar keşfedilir. **Bilinmeyen bir sütunun hedefi dolaylı biçimde açıklayıp açıklamadığını kod otomatik anlayamaz.** Üretim verilerinde ham özellikleri açıkça seçebilirsiniz:

```powershell
python llm_hall_v1.py --mode T --train-target answer --train-csv train_data.csv --features NLL_avg,avg_ent,custom_signal
```

`--features` ham CSV sütunlarını sınırlar; bunlardan hesaplanan grup skorları, `sample_answers` kaynaklı sinyaller ve varsa ham hidden-state bloğu korunur. Ek metadata sütunları için `CSV_EXCLUDED_FEATURE_COLUMNS` ayarı da vardır.

- `sample_answers`: JSON metin listesi veya `|||` ile ayrılmış cevaplar. Varsa anlamsal/sözcüksel sinyaller yeniden hesaplanır; embedding modeli gerekir. Yalnızca etiket ve örnek cevaplardan oluşan CSV de kabul edilir.
- `hidden_state`: son katmandan cevap tokenları üzerinde ortalama alınmış ham vektörün JSON listesi. Bazı satırlarda boş olabilir. Dolu satırlarda `model` gereklidir; boyut, model ve `model_revision` aynı olmalıdır. Revizyon bilinmiyorsa checkpoint özdeşliği kanıtlanamaz.
- `vocab_size`: ilgili modelin vocab boyutu; yoksa `CSV_DEFAULT_VOCAB_SIZE` kullanılır.
- `group:*`: ham kaynak sinyaller mevcutsa grup yeniden hesaplanır; hesaplanamayan gruplarda CSV değeri korunur.

Aynı soru/prompt aynı doğrulama grubunda tutulur. Soru yoksa metadata dışındaki aynı kayıtlar birlikte tutulur. Tekil kayıtlarda sınıf oranına göre ayrım yapılır; tekrarlı gruplarda iki sınıfı da koruyan deterministik bir aday araması kullanılır. Uygun bağımsız bölme bulunamazsa doğrulama atlanır ve açıkça bildirilir. Doğrulama standardizasyonu yalnızca eğitim bölmesinden öğrenilir; yalnızca holdout'ta gözlenen özellik o değerlendirme modeline alınmaz. Son model önceki davranış gibi tüm veriyle yeniden eğitilir.

Çıktılar:

| Dosya | İçerik |
|---|---|
| `calibrator.json` | Ağırlıklar, ortalama/std, maskeler, projeksiyon, özellik şeması, doğrulama ve kaynak ayarları |
| `signal_report.csv` | Kapsama, tek özellik AUC, sınıf ortalamaları ve katsayılar |
| `train_features.csv` | Dönüştürülmüş model girdilerini inceleme raporu |

`train_features.csv` ham eğitim verisi değildir. Yeniden giriş yapılırsa ikinci kez log dönüşümü/hidden projeksiyonu uygulanmasını önlemek için reddedilir. Yeniden eğitimde ham CSV veya etiketlenmiş kullanım logunu kullanın. Tek özellik AUC raporu tüm eğitim verisinin betimsel analizidir; bağımsız başarı ölçümü değildir.

## Kullanım ve veri toplama

```powershell
python llm_hall_v1.py --mode U --scoring C --model LiquidAI/LFM2.5-230M --calibrator artifacts/calibrator.json --output-dir artifacts
python llm_hall_v1.py --mode U --scoring F --model LiquidAI/LFM2.5-230M --no-hidden-states
```

`--revision` belirli HF revision/commit seçer. Tokenizer chat template sunuyorsa uygulanır; `--raw-prompt` bunu kapatır. Prompt, üretime yer bırakmak için gerekirse soldan kırpılır ve uyarı verilir. Bağlamı aşan token bütçesi reddedilir. `exit`, `quit`, `q` ile çıkılır.

`--no-hidden-states` kullanımda hidden-state çıkarımını, eğitimde ise mevcut hidden sütununun kullanımını kapatır; CSV dosyasını değiştirmez. Hidden özellikli calibrator eksik bloğu availability maskesiyle işleyebilir. Hidden-only calibrator'a hiçbir ortak özellik sağlanmıyorsa skor üretilmez. Başka model veya bilinen farklı checkpoint'in hidden koordinatları reddedilir.

`signals_log_v5.csv` ham sinyalleri, cevapları, isteğe bağlı hidden vektörü ve sinyal üretim ayarlarını kaydeder. `label` alanını doldurup eğitim girdisi yapabilirsiniz. Yeni metadata için varsayılan log adı değiştirildi; eski v4 logları ham eğitim girdisi olarak kullanılabilir. Kaynak ayarları eski/harici veride bilinmiyorsa calibrator bunu doğrulanmış gibi göstermez. Dinamik özel sinyaller yerleşik modelden otomatik üretilemez; bunlar doğrudan Python API'sine verilmelidir.

```python
import llm_hall_v1 as detector

detector.CALIBRATOR_SAVE_PATH = "artifacts/calibrator.json"
calibrator = detector.load_calibrator()
report = detector.estimate_hallucination_percent(
    {"NLL_avg": 0.7, "avg_ent": 1.3}, vocab_size=65536, calibrator=calibrator,
)
```

Doğrudan ham hidden-state veriyorsanız `source_model` ve `source_revision` parametrelerini de sağlayın. Model, tokenizer ve embedding örneklerini tutan modül düzeyi durum geriye uyumluluk için korunmuştur; bu API aynı süreçte eşzamanlı farklı modelleri çalıştırmak için tasarlanmamıştır.

Örneğin üç eğitim kaynağı sırasıyla `a`, `b+c` ve `a+b+c` ölçüyorsa, birleşik CSV üç sinyal sütunu içerir. Cevap calibrator’ına tahminde yalnızca `{"a": 0.0, "b": 0.7}` verebilirsiniz. Maske `a` için ölçülmüş sıfır, `c` için eksiklik kaydeder. En az bir eğitim özelliği mevcut olmalıdır. Belirli bir alt kümenin doğruluğunu, o sinyallerle skorlanan bağımsız etiketli örneklerde ölçebilirsiniz.

## Doğrulama ve sınırlar

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Testler harici model indirmez. Temel testler PyTorch ile; ek entegrasyon testi kuruluysa gerçek Transformers `GPT2LMHeadModel` sınıfından oluşturulan çok küçük rastgele modelle forward/generate akışını doğrular. Testin amacı API ve tensör doğruluğudur, halüsinasyon tespit başarısı değildir.

Maskeleme hidden projeksiyonunu tek blok olarak tutar. Bir kaynak sinyal yapay olarak kaldırıldığında ondan türetilen grup skoru da maskelenir; bu nedenle rapordaki bırakılan grup sayısı bir üst sınırdır. Ham sinyaller arasındaki doğal korelasyonlar hâlâ vardır. Dropout içermeyen modellerde veya yalnızca functional attention dropout kullanan mimarilerde MC dropout sinyalleri eksik işaretlenir. Öz değerlendirme bütün etiket tokenlarının olasılığını karşılaştırır, fakat bağımsız bir doğruluk denetimi değildir.

Model dosyası biçimi v4 olarak korunur; yeni uygulama revizyonu `implementation_revision=5` olarak kaydedilir. Sinyal üretimi ve maskeleme düzeltmeleri nedeniyle yeni deneyler için güncel kodla veri toplama/eğitim önerilir. Eski dosyanın açılabilmesi bilimsel olarak aynı dağılımı temsil ettiğini göstermez.

İnceleme bulguları ve yapılan değişiklikler: [AUDIT.md](AUDIT.md).

## Token düzeyindeki yeni skorlar

Her cevap artık token başına 0–1 şüphe skoru içerir. Ayrı token/span etiketleriyle eğitilen doğrusal probe, opsiyonel span-max loss, bağımsız olasılık kalibrasyonu ve JSONL veri toplama eklendi. Eski cevap skoru ve eğitim akışı korunur. Ayrıntılar ve komutlar: [TOKEN_SCORING.md](TOKEN_SCORING.md).


## Cevap ve token modelini birlikte eğitme

Bu akış ayrıca gerçek token/span etiketleri gerektirir; yalnız `question,answer,label` içeren başlangıç CSV'si yeterli değildir. Token/span etiketli kaynağınızı `configs/datasets.json` içinde tanımlayın. Aşağıdaki komutlar etiketli cevapları ve sinyalleri tek CSV’de birleştirir, sonra cevap ve token calibrator’larını aynı dosyadan eğitir.

```powershell
python prepare_datasets.py --manifest configs/datasets.json --score-model LiquidAI/LFM2.5-230M --include-hidden
python llm_hall_v1.py --config configs/train_joint.json
```

Eğitilmiş iki modeli birlikte kullanmak için ikinci komuta `--mode U` ekleyin. Kaynak eşleme, bölümler, eksik sinyaller ve aktivasyon seçenekleri [veri kılavuzunda](DATASETS.md) açıklanır.
