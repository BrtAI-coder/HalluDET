# Encoder + beş başlık ile token ve cevap skorlama

Yeni giriş dosyası `encoder_hallucination.py`, model tanımı `encoder_detector.py`, ayarlar `configs/encoder.json` içindedir. Soru ve mevcut cevap doğrudan encoder'a girer; önceden NLL/entropy sinyali çıkarmak veya başka LLM'e cevap ürettirmek gerekmez. Hem ortak encoder hem tahmin başlıkları eğitilir.

## Mimari ve dört çıktı

```mermaid
flowchart LR
    Q[Soru + mevcut cevap] --> E[Ortak çok dilli encoder]
    E --> H[5 ayrı tahmin başlığı]
    H --> T[5 token olasılığının ortalaması]
    H --> A[5 cevap olasılığının ortalaması]
    T --> TC[Token riski ve token güveni]
    A --> AC[Cevap riski ve cevap güveni]
```

Varsayılan encoder `jhu-clsp/mmBERT-small`, sabit sürüm `abc32620dd4f6ab06f5fbe905dc25f310618e09f`'dir. Model doğal olarak 8.192 tokena kadar konum desteği sunar; bu projedeki toplam pencere **1024 token** ile sınırlandırılmıştır. Yaklaşık 140M parametreli çok dilli encoder'ın hidden boyutu 384'tür. Başlangıç ağırlıkları ve fast tokenizer `models/multilingual-mmbert-small` altında indirilmiştir; kaynak dosyalar SHA256 ile doğrulanır ve modelin lisansı MIT'dir. [Model kartı](https://huggingface.co/jhu-clsp/mmBERT-small). Her başlık ayrı başlatılır ve token/cevap için iki çıktı dalı içerir. Encoder temsilleri ortaktır. Cevap dalı yalnız cevap tokenlarının ortalama temsilini kullanır; soru encoder'ın dikkat bağlamındadır.

Her başlığın sigmoid çıktısı 0–1 aralığındadır:

1. `token_scores[i].hallucination_score`: token için beş başlığın olasılık ortalaması.
2. `answer_hallucination_score`: genel cevap için beş başlığın olasılık ortalaması.
3. `token_scores[i].confidence`: token kararının belirsizlik/başlık uyumu ölçümü.
4. `answer_confidence`: cevap kararının belirsizlik/başlık uyumu ölçümü.

Riskte 1 yüksek halüsinasyon riski, 0 desteklenmiş içerik tarafıdır. Ayrıca varsayılan 0,5 eşiğiyle `predicted_label` ve `answer_predicted_label` üretilir. Yüksek risk ile yüksek güven aynı şey değildir: sistem bir cevabın hatalı olduğunu da yüksek güvenle tahmin edebilir.

Beş başlığın olasılıkları `p1..p5`, ortalamaları `p`, popülasyon varyansı `v` olsun. Güven şu şekilde hesaplanır:

```text
risk = mean(p1, p2, p3, p4, p5)
confidence = (1 - binary_entropy(p) / log(2)) * max(0, 1 - 4*v)
```

Bu değer ayrıca eğitilmiş bir “doğru tahmin etme olasılığı” değildir. Başlıklar ortak encoder kullandığı için bağımsız beş model gibi yorumlanmaz; tüm başlıklar birlikte yanlış olabilir. Çıktı bu nedenle `confidence_kind="uncalibrated_entropy_and_head_agreement"` taşır. Başlıkların tek tek skorları ve standart sapmaları da inceleme için korunur. Gerçek doğruluk/olasılık kalitesi ayrılmış testte ölçülmelidir.

## Veri setleri ve etiketler

Birleşik veri, **211.692 kullanılabilir kayıt** içerir:

| Kaynak | Eğitim | Test | Toplam |
|---|---:|---:|---:|
| PsiloQA | 63.012 | 7.001 | 70.013 |
| TokenHD | 111.664 | 12.407 | 124.071 |
| RAGTruth-TR | 15.847 | 1.761 | 17.608 |
| Toplam | 190.523 | 21.169 | 211.692 |

TokenHD'de 82.191 matematik ve 41.880 kod kaydı vardır. PsiloQA 14 dilde genel QA sağlar; RAGTruth-TR ile Türkçe eklenmiş ve toplam dil sayısı 15 olmuştur. Özgün dosyalar indirilmiş ve korunmuştur. Yeni birleşik protokol yaklaşık %90 eğitim/%10 testtir; önceki resmî benchmark bölümleriyle aynı değildir. Aynı soru veya kaynak belgeye bağlı kayıtlar bir grupta tutulur. Grup boyutları kesin kotayı engellerse en yakın mümkün kota kullanılır; gerçek oran rapordadır. Mevcut çıktı 190.523/21.169 ile yuvarlanmış %90/%10 ayrımını karşılar. Sabit tohum 2026 ve kanonik kayıt sırası ile karıştırıldığından ilk N, kaynakların birleşiminden tekrarlanabilir biçimde seçilir. İlk 1.000 örnekte 325 PsiloQA, 591 TokenHD ve 84 RAGTruth-TR vardır.

Dosyalar:

- `data/encoder/train.jsonl`: birleşik, karıştırılmış eğitim verisi.
- `data/encoder/test.jsonl`: ayrılmış test verisi.
- `data/encoder/dataset_report.json`: sürüm, kaynak/dil/alan/sınıf sayıları ve etiket politikaları.
- `data/encoder/rejects.json`: kullanılamayan 31 PsiloQA ve 182 RAGTruth-TR kaydının nedeni.
- `data/raw/psiloqa/original/`: özgün üç PsiloQA parquet dosyası.
- `data/raw/tokenhd/original/`: özgün TokenHD matematik/kod JSONL dosyaları.
- `data/raw/tokenhd/tokenizer/`: TokenHD'nin yerel Qwen tokenizer dosyaları; Qwen model ağırlığı indirilmez.
- `data/raw/ragtruth_tr/original/`: tam Türkçe parquet ve kaynak gruplamasını doğrulamak için sabit sürümlü özgün İngilizce RAGTruth dosyaları.
- `data/raw/ragtruth_tr/source.json`: kaynak sürümleri, lisans, SHA256 ve dönüştürme politikası.

PsiloQA'da `annotated_span` alanındaki `[HAL]...[/HAL]` işaretleri ayrıştırılır. İşaretlerden temizlenen cevap özgün `llm_answer` ile doğrulanır; doğrulanabilen boşluk farkları yeniden eşlenir. İşaretli karakter aralıklarına değen encoder cevap tokenları 1, eksiksiz anotasyonun dışındaki tokenlar 0 alır. Bozuk/boş/eşleşmeyen anotasyon negatif etikete çevrilmez. Geçerli işaretli aralık varsa genel cevap etiketi 1 olur. Kullanılabilir kayıtlarda 67.174 tam metin eşleşmesi ve 2.839 doğrulanmış boşluk eşlemesi vardır.

TokenHD `[HAL]` etiketi kullanmaz. Hazır `token_ids` ve `token_weights` Qwen3-8B tokenizer'ına aittir. `token_weights` önem ağırlığı değil, **yumuşak halüsinasyon hedefidir**. Özgün tokenizer ile token ID dizisi birebir doğrulandı: 124.071 kaydın tamamı eşleşti. Native ofsetlerden karakter aralıkları oluşturulur; yeni encoder tokenizer'ına bu karakterler üzerinden geçilir. Yeni bir token farklı hedefli karakterlere değiyorsa örtüşme uzunluğuyla ağırlıklı ortalama hedef alır. Bilinmeyen kapsam `-100` ile loss dışında tutulur; örtüşen pencerelerde aynı encoder tokenının ağırlıkları toplam 1 olacak şekilde ayarlanır.

TokenHD'nin native `correctness` değeri son matematik/kod cevabının doğruluğudur; doğru sonuca ulaşan hatalı bir akıl yürütme yine token hataları içerebilir. İki kaynağın genel hedefini birleştirmek için TokenHD cevap etiketi **en az bir native token hedefi ≥0,5 ise 1** olarak türetilir. Native final cevap doğruluğu metadata'da ayrıca korunur. Bu iki hedef 8.120 kayıtta farklıdır; bu fark veri raporunda görünür. Bu sistem genel cevap skorunda “son sonuç doğru mu?” yerine “cevabın içinde işaretlenmiş halüsinasyon var mı?” hedefini öğrenir.

RAGTruth-TR'nin 17.790 ham kaydı indirilmiştir; 17.608'i kullanılabilir. Çeviri sonrası anotasyon sayısı özgün İngilizceyle farklılaşan 181 kayıt ve ek bir geçersiz karakter aralığı olan kayıt ayrılmıştır. Bunların içinde tüm pozitif anotasyonları kaybolmuş iki kayıt vardır; otomatik temiz negatif sayılmazlar. Cevap değiştirilmez; `labels` içindeki `[start,end)` karakter aralıklarının birleşimi `char_spans` olur. Aralıklara değen cevap tokenları 1, eksiksiz anotasyonun kalan tokenları 0 alır. Herhangi bir geçerli hata aralığı genel etiketi 1 yapar. Özgün hata türleri, model kimlikleri ve `source_split` metadata'da korunur.

Çeviriler nedeniyle 17.790 satırda 17.644 farklı normalize prompt bulunur; yalnız Türkçe prompt eşitliğiyle kaynakları gruplamak yeterli değildir. Sabit sürümlü İngilizce RAGTruth satırlarıyla toplam sayı, bölüm, görev ve cevap uzunluk oranı doğrulanarak özgün **2.965 kaynak kimliği** taşınır. Her kaynağın kullanılabilir cevapları aynı bölümde kalır. Türkçe ve İngilizce dosyaların SHA256 değerleri denetlenir. Bu eşleme yayın sırasına dayanır; kaynak sürümü değiştirilirse yeniden doğrulama gerekir.

Girdi **soru + temiz özgün cevap** içerir. RAGTruth-TR'de soru, kaynak kanıtlarını da içeren tam özgün `prompt` alanıdır. Bu kaynağın etiketi genel dünya doğruluğu yerine **verilen bağlam tarafından desteklenmeme** anlamına gelir. `[HAL]` işaretleri, referans/golden cevaplar, etiketler ve metadata modele girdi yapılmaz.

Kaynaklar: [PsiloQA](https://huggingface.co/datasets/s-nlp/PsiloQA) (CC BY 4.0), [TokenHD](https://huggingface.co/datasets/mr233/TokenHD-training-data) (MIT), [TokenHD makalesi](https://arxiv.org/abs/2605.12384), [RAGTruth-TR](https://huggingface.co/datasets/newmindai/RAGTruth-TR) (MIT), [özgün RAGTruth](https://github.com/ParticleMedia/RAGTruth). Sabit sürümler `dataset_report.json` içindedir.

## Kurulum ve eğitim

PowerShell'de proje klasöründen çalıştırın. Sanal ortamı etkinleştirmek gerekmez:

mmBERT'in bu sabit sürümü PyTorch `.bin` ağırlıkları yayımlar. Güvenli yükleme için encoder bağımlılığı PyTorch >=2.6 olarak tanımlanmıştır; eğitim checkpoint'leri yine safetensors biçiminde kaydedilir.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-encoder.txt
.\.venv\Scripts\python.exe encoder_hallucination.py --config configs/encoder.json --max-train-samples 1000
```

İlk 1.000 **belge/soru-cevap örneği** seçilir; pencere sayısı 1.000 değildir. Sınır dosyayı okurken, tokenlaştırma ve pencerelemeye başlamadan uygulanır. Dosyanın tamamı RAM'e yüklenmez. Küçük N her kaynağı veya her sınıfı içermek zorunda değildir. N verilmezse tüm 190.523 eğitim örneği kullanılır.

Varsayılan üç epoch'tur. `--epochs 1` ile değiştirilebilir. Varsayılan `validation_fraction=0` olduğu için N seçildiğinde N örneğin tamamı eğitime girer; test kümesine dokunulmaz. İç doğrulama istenirse `--validation-fraction 0.1` seçilmiş N içinden bağımsız soru/kaynak grupları ayırır; gerçek eğitim/doğrulama sayıları terminale ve rapora yazılır. Bu durumda eğitim N'den az olur.

Model token ve genel cevap için BCE loss kullanır; TokenHD token hedefleri yumuşak kalır. Sınıf ağırlıkları yalnız seçilmiş eğitim kayıtlarından hesaplanır. Her başlık her belgede bağımsız %80 olasılıkla loss'a katılır; en az bir başlık seçilir. Ayrı başlatma, dropout ve bu bootstrap maskesi başlıkların tamamen aynı şekilde öğrenmesini azaltmayı hedefler. Önceki sayısal sinyal maskelemesi bu yeni modelin girdisi değildir; burada eksik token etiketi maskesi, attention maskesi ve başlık örnekleme maskesi kullanılır.

Uzun cevaplar kaydırmalı pencerelerle tamamen kapsanır. Varsayılan toplam pencere **1024 token**, overlap 96'dır; bu sınır soru, kaynak, cevap ve özel tokenların toplamıdır. `max_question_tokens=null` dinamik bütçe kullanır: soru+cevap bütünü sığıyorsa soru kırpılmaz; uzun cevaplarda en fazla yaklaşık 256 cevap tokenı rezerve edilip kalan alan soru/kaynağa ayrılır. `--max-question-tokens 700` gibi açık bir üst sınır da verilebilir. Çok uzun soru soldan kırpılırsa çıktı bunu bildirir. Her pencere yalnız soru ve kendi cevap bölümünü görür; tüm uzun cevabın tek seferlik attention bağlamı yoktur. Cevap riski her başlıkta pencerelerin maksimumundan, sonra beş başlığın ortalamasından oluşur. Token riski örtüşen pencerelerde birleştirilir.

RAGTruth-TR'nin tam kaynak prompt'u veri dosyasında korunur. Önceki sabit 128 token kaynak sınırı kaldırılmıştır; yeni bütçe soru ve cevap uzunluklarına göre hesaplanır. 1024 toplam tokena sığmayan kaynaklar hâlâ kırpılabilir. Cevap pencereleri kaynak bağlamını ayrıca pencerelemez; dolayısıyla tüm uzun kaynakların eksiksiz görüldüğü varsayılmamalıdır. Eğitim bir kez uyarı basar ve `question_truncated_documents` / `question_truncated_by_dataset` sayılarını `training_report.json` içine yazar; test raporu da kırpılan belge sayısını içerir. Sadece uzunluk sayımı için yapılan tokenlaştırma gereksiz `983 > 512` uyarıları üretmez; gerçek model/tokenizer sınırını aşan pencere ayarları açık hata ile reddedilir.

Eski DistilBERT checkpoint'leri eski encoder/tokenizer dosyalarını ve kaydedilmiş 384 token pencere/üçte bir soru bütçesi politikasını korur. Yeni mmBERT modeli bu ağırlıkların devamı değildir; 1024 token sürüm için yeni eğitim başlatılır. Başlamış bir eğitim işlemi ayar dosyası sonradan değişince otomatik güncellenmez.

Bellek için aynı anda varsayılan dört pencere encoder'dan geçer (`--windows-per-forward 4`). Tek batch'e sığan kısa belgelerde token ve max-pooling cevap kaybı tek forward üzerinden hesaplanır; birden fazla küçük belge aynı forward'a alınabilir. Daha uzun belgelerde no-grad geçişi kazanan pencereleri bulur; aynı dropout RNG durumları ve aynı autocast politikasıyla tekrarlanan gradyan geçişi bütün token loss'larını ve yalnız kazanan cevap pencerelerinin loss'unu öğrenir. Her belgenin kayıp normalizasyonu ayrı kalır. Bir belgenin bütün pencere gradyanları bitmeden optimizer güncellenmez. Böylece çok uzun örnekler sessizce kesilmez ve bütün encoder aktivasyonları aynı anda RAM'de tutulmaz.

Varsayılan `--gradient-accumulation 4`, dört belge sonra optimizer güncellemesi yapar; son küçük grupta doğru ölçek kullanılır. `freeze_encoder=false` ile encoder da eğitilir. Yalnız başlıkları denemek için açıkça `--freeze-encoder` kullanılabilir; bu varsayılan değildir.

Hızlı sürümde `precision=auto`, CUDA destekliyorsa BF16, aksi durumda FP16 + GradScaler seçer; CPU'da FP32 kullanılır. BCE/reduction hesapları FP32 kalır. CUDA'da fused AdamW aktiftir. Aynı dört belgeli optimizer grubu içinde uzunluk gruplaması ve `document_batch_size=4` küçük batch'leri kullanılır; etkin batch ve öğrenme oranları değişmez. Başlık maskeleri gruplamadan önce üretilir. Dropout'un tüketim sırası ve düşük hassasiyet nedeniyle eğitim bit düzeyinde aynı değildir; kayıp hedefi ve gradyan eşdeğerliği FP32 testleriyle doğrulanır.

`token_cache=true`, tokenize edilmiş pencereleri `artifacts/token_cache` altında SQLite içinde sıkıştırılmış JSON olarak tutar; pickle kullanılmaz. Anahtarlar kaynak metin/etiketler, gerçek tokenizer, özel tokenlar ve pencere politikasını içerir; hasarlı kayıtlar yeniden üretilir. `prefetch=true` en fazla bir optimizer grubu ileriden CPU hazırlığı yapar ve tokenizer için ayrı backend kullanır. Modelin tüm eğitim verisi veya pencere aktivasyonları RAM'e yüklenmez. `--no-token-cache`, `--no-prefetch`, `--no-fast-path`, `--precision fp32`, `--document-batch-size 1` ve `--no-fused-optimizer` karşılaştırma seçenekleridir. Uzun belgelerde iki geçiş korunur. Bellek yetersizse yeni bir çalıştırmada `--windows-per-forward 2` kullanılabilir; başarısız adımın kısmi gradyanlarıyla sessiz tekrar yapılmaz.

Bu bilgisayarda RTX 4050 Laptop 6 GB, PyTorch `2.15.0+cu132` ve BF16 desteği doğrulanmıştır; CUDA kurulum raporu `artifacts/runtime/cuda_runtime.json` içindedir. Yeni makinede temel bağımlılıklardan sonra `.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt --use-feature=truststore` komutuyla NVIDIA sürümü kurulabilir. Başlangıç `[AYGIT]` satırı gerçek aygıt, hassasiyet ve batch sınırını gösterir. `training_report.json` epoch süreleri, örnek/saniye, cache sayaçları, forward sayıları, atlanan FP16 optimizer adımları ve en yüksek GPU belleğini kaydeder.

1 Aralık 2026 yerel pilotunda ilk 1.000 gerçek birleşik örnek iki epoch eğitildi: epoch süreleri 85,969 ve 91,609 saniye, hız 10,9–11,6 örnek/saniye, en yüksek ayrılmış CUDA belleği 4.328.952.832 bayttı (yaklaşık 4,03 GiB). Encoder tamamen eğitildi, 500 optimizer adımı tamamlandı ve hiçbir adım atlanmadı. Bu örnekler üzerinden üç epoch için doğrusal tahmin 100.000 kayıtta 7,48 saat, 190.523 kayıtta 14,25 saattir; tam veri uzunluk dağılımı ve laptop sıcaklığı süreyi değiştirebilir. Bu ölçüm tam modelin başarı eşdeğerliğini kanıtlamaz. Ölçüm ve tahminler `artifacts/fast_pilot_1000/benchmark.json`, ayrıntılar aynı klasördeki `training_report.json` içindedir. 278 birim/regresyon testi, gerçek CUDA BF16/FP16 backward kontrolleri, 100 ayrılmış test örneğinde değerlendirme ve dört çıktılı kullanım akışı doğrulandı.

CPU otomatik desteklenir; CUDA varsa kullanılır. CPU'da 1.000 uzun örnek ve üç epoch yine zaman alabilir. Hızlı akış kontrolü için ayrı çıktı klasörü seçin:

```powershell
.\.venv\Scripts\python.exe encoder_hallucination.py --config configs/encoder.json --max-train-samples 10 --epochs 1 --output-dir artifacts/encoder_trial
```

## Test

```powershell
# İlk 100 ayrılmış test örneği
.\.venv\Scripts\python.exe encoder_hallucination.py --config configs/encoder.json --mode E --max-test-samples 100

# Tüm 21.169 test örneği
.\.venv\Scripts\python.exe encoder_hallucination.py --config configs/encoder.json --mode E
```

Hem token hem genel cevap için ayrı accuracy, balanced accuracy, precision, recall, F1, Macro-F1×100, Brier ve log loss raporlanır. TokenHD'nin token sınıflandırma metrikleri soft hedef ≥0,5 ile hesaplanır; BCE/Brier hesapları soft hedefleri korur. AUC belleği sınırlamak için 4.096 histogram kutusundan yaklaşık hesaplanır ve raporda bu açıkça belirtilir. Bilinmeyen etiketler değerlendirmeye girmez; etiket kapsaması, pencere ve soru kırpılma sayıları rapordadır. PsiloQA, TokenHD ve RAGTruth-TR metrikleri ayrıca ayrılır.

Test sırasında encoder ağırlıkları veya sınıf ağırlıkları güncellenmez. Eğitimde kaydedilmiş soru/kaynak kimlikleriyle test örtüşmesi denetlenir. Tokenizer, pencere boyutları ve soru bütçesi politikası checkpoint'ten alınır. Sonuçlar `artifacts/encoder-fast/evaluation.json` dosyasına yazılır. `--threshold` karar eşiğidir; test sonuçlarına bakarak eşik seçmek test verisine uyarlama olur.

RAGTruth-TR eklenirken birleşik bölümleme yeniden üretilmiştir. Önceki bölümlemeyle eğitilmiş checkpoint ile yeni test kümesini kullanmak örtüşme yaratabilir; böyle bir checkpoint yeni veriyle yeniden eğitilmelidir. Örtüşme kontrolü kaldırılmaz.

## Soru + cevap ile kullanım

```powershell
.\.venv\Scripts\python.exe encoder_hallucination.py --config configs/encoder.json --mode U --question "Türkiye'nin başkenti neresidir?" --answer "İstanbul." --output-json artifacts/encoder-fast/result.json
```

Soru ve cevap verilmezse terminalden istenir. Çok satırlı/kodlu girdilerde `{"question":"...","answer":"..."}` içeren UTF-8 JSON dosyasını `--input-json input.json` ile verebilirsiniz. Bu mod cevap üretmez; verdiğiniz cevabı değerlendirir.

Çıktı yapısı, sayılar yalnız örnek olmak üzere:

```json
{
  "answer_hallucination_score": 0.8,
  "answer_confidence": 0.27,
  "answer_predicted_label": 1,
  "token_scores": [
    {"index": 0, "text": "İstanbul", "start": 0, "end": 8,
     "hallucination_score": 0.9, "confidence": 0.5, "predicted_label": 1}
  ],
  "num_heads": 5,
  "confidence_kind": "uncalibrated_entropy_and_head_agreement"
}
```

## Kayıtlar ve yeniden hazırlama

Eğitim çıktısı `artifacts/encoder-fast/model` altında yerel encoder, tokenizer, beş başlığın `heads.safetensors` dosyası ve `detector.json` manifestidir. `training_report.json` gerçek örnek/kaynak/epoch sayılarını içerir. Önceki `artifacts/encoder` ve `artifacts/encoder-1024` klasörleri yeni varsayılan eğitim tarafından kullanılmaz. Aynı çıktı klasöründe tekrar eğitim önceki checkpoint'i günceller; bağımsız denemeler için ayrı `--output-dir` kullanın. Varsayılan checkpoint yoksa kullanım/test açık dosya hatası verir; eski calibrator JSON'u bu model yerine yüklenmez.

Veri ve başlangıç encoder'ı şu an hazırdır. Yeniden indirmek/üretmek gerekirse:

```powershell
.\.venv\Scripts\python.exe prepare_encoder_model.py
.\.venv\Scripts\python.exe prepare_encoder_data.py

# Aynı doğrulanmış PsiloQA/TokenHD hedeflerini tekrar tokenlaştırmadan kullan;
# RAGTruth-TR kaynaklarını yeniden doğrula ve bütün birleşimi yeniden böl.
.\.venv\Scripts\python.exe prepare_encoder_data.py --reuse-prepared
```

Hazırlama sırasında hiçbir üretici LLM çalıştırılmaz. Tam eğitim başlatılmış değildir; çalışma akışı küçük gerçek veriyle ve offline küçük test modelleriyle doğrulanmıştır. Kaynak anotasyon hataları, diller/alanlar arası farklar ve başlıkların ortak yanılgıları nedeniyle yüksek başarı garanti edilmez.
