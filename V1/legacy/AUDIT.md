# Kod incelemesi ve iyileştirme raporu

Tarih: 2 Kasım 2026. İncelenen kaynak: başlangıçta tek dosyalı, yaklaşık 2.600 satırlık `llm_hall_v1.py`. Klasörde Git deposu, testler, bağımlılık manifesti veya gerçek eğitim CSV'si yoktu. İnceleme sırasında orijinal dosyanın yedeği korunmuştu; eski kod yedekleri daha sonraki çalışma alanı temizliğinde kaldırıldı.

25 Kasım 2026 çalışma alanı temizliği: ham/hazırlanmış veri setleri, eğitilmiş calibrator'lar, metrik ve özellik raporları, eski deney ayarları, kod yedekleri ve önbellekler proje dışına, Windows Geri Dönüşüm Kutusu'na taşındı. Yeni başlangıç için yalnız başlık içeren `data/raw/train.csv`, genel `configs/datasets.json` kaynağı ve yalnız cevap eğiten `configs/train_answer.json` bırakıldı. Testler sentetik verilerini geçici klasörlerde üretir. Aşağıdaki tarihli sonuçlar önceki geliştirme aşamalarının kaydıdır.

## Düzeltilen sorunlar

| Öncelik | Bulgu ve etkisi | Yapılan düzeltme |
|---|---|---|
| Yüksek | Hidden-state isteğe bağlı tanımlanmasına rağmen model yükleme, skorlama ve sonuç işleme bunu zorunlu tutuyordu. | Çıkarım isteğe bağlı; `None` uçtan uca destekleniyor. Hidden bloğu eksik calibrator availability maskesini kullanıyor. |
| Yüksek | Doğrudan tahminde model adı uyuşmazlığı kontrolü `pass` ile bitiyordu. Başka modelin koordinatları kullanılabiliyordu. | Yüklenen model kimliği ve açık `source_model`/`source_revision` doğrulanıyor; bilinen checkpoint uyuşmazlıkları reddediliyor. |
| Yüksek | Özelleştirilmiş etiket/metadata sütun adları otomatik sayısal özellik keşfine girebiliyordu. | Yapılandırılmış sütun adları da dışlanıyor; açık özellik listesi ve ek dışlama listesi eklendi. Özellik keşfi yalnızca etiketli satırları kullanıyor. |
| Yüksek | Kaynak sinyal maskelense bile türetilmiş grup skoru aynı bilgiyi taşıyordu. | Eğitim ve maskeli değerlendirmede kaynak bağımlılıkları birlikte maskeleniyor. Hidden projeksiyonu hâlâ tek blok. |
| Yüksek | Rastgele satır ayrımı aynı sorunun iki bölmede görünmesine, azınlık sınıfının kaybolmasına veya nadir özelliklerde çökmeye yol açabiliyordu. | Soru/kayıt grupları ayrık tutuluyor; sınıf dengeli ayrım, eğitim bölmesinde özellik keşfi filtresi ve yetersiz holdout için açık bildirim eklendi. |
| Yüksek | Calibrator boyutları denetleniyordu ama NaN/Inf, geçersiz bias/clip ve bazı tutarsız hidden alanları kabul edilebiliyordu. | Sayısal şema doğrulaması; projeksiyon/öğrenme/çıkarım taşma kontrolleri ve strict JSON yazımı eklendi. |
| Yüksek | JSON doğrudan hedef dosyaya yazılıyordu; başarısız yazma önceki modeli bozabilirdi. Girdiyle aynı çıktı yolu CSV'yi ezebilirdi. | Geçici dosya + `os.replace` ile atomik kayıt; girdi/çıktı ve çıktılar arası yol çakışmaları reddediliyor. |
| Orta | MC dropout tüm modeli `train()` durumuna getiriyor, önceki durumunu kaybediyor ve dropout bulunmamasını düşük belirsizlik gibi gösterebiliyordu. | Yalnız açık Dropout modülleri açılıyor; her alt modülün eski durumu `finally` ile geri yükleniyor. Desteklenmeyen durumda sinyal eksik kalıyor. |
| Orta | MC dropout her geçişin tam token×vocab olasılıklarını istifliyordu. | Olasılık ortalaması ve seçilen token varyansı çevrimiçi biriktiriliyor; geçiş sayısı kadar büyük tensör saklanmıyor. |
| Orta | Öz değerlendirmede `true/false` sözcüklerinin yalnızca ilk tokenı okunuyordu; ortak ilk token yanlış 0,5 üretebiliyordu. | Tam token dizilerinin koşullu log-olasılıkları karşılaştırılıyor; aynı token dizileri tekilleştiriliyor. |
| Orta | Chat template kullanılmıyor, bağlam bütçesi aşımları yeterince kontrol edilmiyor ve çoklu EOS kimlikleri korunmuyordu. | Template desteği, özel token çiftleme önlemi, bağlam kontrolleri, kırpma uyarısı ve modelin çoklu EOS listesi eklendi. |
| Orta | Örnek cevap bulunmayınca ana cevap örnek gibi tekrar kullanılarak yapay tutarlılık sinyali üretilebiliyordu. | Eksik örnekler eksik bırakılıyor. Tek örnekte küme yoğunluğu/entropi güven sinyali yapılmıyor. |
| Orta | Centroid kümelemesi örnek cevapların sırasına bağlı değişiyordu. | Metinler deterministik sıraya getiriliyor; kosinüs değerleri geçerli aralıkta tutuluyor. Bu hâlâ yaklaşık embedding kümelemesidir. |
| Orta | Yalnız metin örnekleri olan eğitim CSV'si erken reddediliyor; bozuk JSON örnek listesi sessizce metin olarak kullanılıyordu. | Metin tabanlı veri kabul ediliyor, geçersiz JSON/liste elemanları açık hata veriyor. |
| Orta | Tekrarlı CSV başlıkları/sütun sayısı hataları sessiz veri kaybı oluşturabiliyordu. Log eklemede okunan ayraç yazarken kullanılmıyordu. | CSV şema doğrulaması, tırnaklı başlıkları dikkate alan ayraç algılama ve mevcut log ayracını koruma eklendi. |
| Orta | CSV'deki eski grup skorları yeniden hesaplanan doğru değerleri ezebiliyordu. | Ham kaynaklar varsa güncel formül öncelikli; yoksa kayıtlı grup korunuyor. |
| Orta | Dönüştürülmüş özellik raporu yeniden eğitimde ham veri sanılarak ikinci log dönüşümü ve hatalı hidden işlemleri alabiliyordu. | Rapor `__feature_space` ile işaretleniyor ve ham veri olarak yeniden girişi açık mesajla reddediliyor. |
| Orta | Yalnız accuracy/AUC raporlanıyordu; olasılık hatası görünmüyordu. | Holdout için Brier skoru, log loss, precision/recall/F1 ve confusion matrix eklendi. |
| Düşük | Maskeleme iç döngülerinde grup indeksleri tekrar tekrar aranıyor, tensörlerden çok sayıda tekil değer okunuyordu. | Önbellekli grup yerleşimi ve toplu maske aktarımı kullanılıyor. |
| Düşük | Import işlemi çağıran uygulamanın RNG durumunu değiştiriyordu; CSV yolu kişiye özeldi; kurulum/kullanım belgelenmemişti. | Seed işlemi giriş noktasına taşındı; taşınabilir yol, CLI, bağımlılık dosyaları ve Türkçe kullanım kılavuzu eklendi. |

## Mimari kararlar

Mevcut fonksiyon adları, 38 skaler sinyal, formül/grup skorları, dinamik özellik keşfi, maskeli lojistik regresyon, hidden projeksiyonu, raporlar ve etkileşimli kullanım korundu. Eski giriş dosyası çalışmaya devam ediyor.

CSV okuma, modelden bağımsız şema doğrulama, atomik kayıt, doğrulama ayrımı ve olasılık metrikleri `detector_support.py` modülüne ayrıldı. Ortak özellik oluşturucu eğitim/çıkarım sözleşmesini destekliyor; kaynak ayarları log/model dosyasına ekleniyor. Bilinmeyen kaynak ayarları doğrulanmış gibi sunulmuyor; birden fazla bilinen kaynak profili uyarıyla birlikte korunuyor. Model dosyasının v4 şeması korunurken uygulama revizyonu 5 olarak yazılıyor.

Global model/ayar değişkenleri geriye uyumluluk için duruyor. Aynı süreçte eşzamanlı birden fazla model sunan bir servis için örnek başına durum tutan ayrı bir runtime sınıfına geçiş gerekir; mevcut uygulama CLI/tek model kullanımını hedefler.

## Yapılan doğrulama

- `python -m pytest -q`: **45 test geçti**.
- Testler eğitim → JSON kayıt → yükleme → risk skoru akışını, maske bağımlılıklarını, hidden bloklarını, veri ayrımını, veri bozulmalarını, token hizalamasını, öz değerlendirmeyi, logları ve ayraçları kapsıyor.
- Gerçek Transformers `GPT2LMHeadModel` sınıfından küçük, rastgele ağırlıklı bir modelle forward/generate, MC dropout ve hidden açık/kapalı akışları denendi. Harici model indirilmedi.
- CLI, geçici klasörde 24 satırlık **sentetik** CSV ile çalıştırıldı. Çıkış kodu 0; `calibrator.json`, `signal_report.csv`, `train_features.csv` üretildi; 4 satırlık holdout metrikleri kaydedildi. Geçici veriler kalıcı eğitim verisi olarak bırakılmadı.
- Python derleme kontrolü başarılı; `--help` çalışıyor.
- Ortam: Python 3.11, PyTorch 2.13.0+cpu, Transformers 5.15.1, sentence-transformers 6.2.0, pytest 8.3.5. Bağımlılık aralıklarının her sürümü ayrı ayrı test edilmedi.

Maskeleme mikro ölçümü: CPU üzerinde 64 satır × 109 özellik (64 hidden projeksiyon boyutu dahil), üç tekrarın medyanı. Eski fonksiyon **0,046169 s**, güncel fonksiyon **0,002389 s**, yaklaşık **19,33×** hız farkı. Bu tüm eğitimin veya LLM üretiminin hız ölçümü değildir; yeni maskeleme ek bağımlılık koruması da uygular.

## Deneysel olarak doğrulanmamış noktalar

Gerçek etiketli veri ve bağımsız test kümesi klasörde yoktu. Bu nedenle gerçek dünya accuracy/AUC, yanlış alarm oranı, kalibrasyon kalitesi veya önceki sürüme göre tespit başarısı artışı ölçülmedi. Varsayılan LiquidAI modeli indirilip uçtan uca denenmedi; GPU/büyük model bellek performansı da ölçülmedi.

Tutarlılık, token belirsizliği ve öz değerlendirme doğruluk kanıtı değildir. Random masking hedef sızıntısını, etiket hatasını veya veri azlığını kendi başına çözmez. Ham sinyaller arasındaki korelasyonlar devam eder. Bilinmeyen sayısal metadata için otomatik kara liste yeterli değildir; açık özellik seçimi gerekir. Soru gruplama yalnızca eşleşen metinleri yakalar; anlamca aynı ama farklı yazılmış sorular için veri hazırlığı gerekir.

Tek holdout küçük veri setlerinde oynaktır ve model seçimi için tekrar kullanılırsa artık bağımsız test değildir. Mevcut lojistik model, etkileşimleri veya modeli/veri dağılımını değiştiren durumları otomatik öğrenemez. Revizyonu `unknown` olan hidden-state kayıtlarında checkpoint özdeşliği kanıtlanamaz. Yalnız functional attention dropout içeren mimarilerde MC dropout eksik bırakılır. Düzeltilen sinyal davranışları nedeniyle eski kayıtlarla yeni çıkarım arasındaki dağılım farkı ayrıca değerlendirilmelidir.

## Başvurulan teknik belgeler

Chat template ve özel token davranışı [Hugging Face Transformers belgesi](https://huggingface.co/docs/transformers/chat_templating) ile kontrol edildi. `inference_mode` ile eval/train durumunun ayrı olduğu [PyTorch inference_mode belgesinden](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html), Dropout davranışı [PyTorch Dropout belgesinden](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.dropout.Dropout.html) doğrulandı.

## Token skorlaması ek çalışması — 2 Kasım 2026

Ana cevap için token düzeyinde skorlar ve ayrı `token_calibrator.py` modülü eklendi. Token logitleri önceki konumdan, hidden vektörleri tokenın kendi konumundan okunur. Seçilebilir hidden katmanı, skaler/hidden/hybrid probe, etiket maskeli BCE, kademeli span-max loss, cevap bazında mini-batch, hidden blok maskeleme ve bağımsız Platt kalibrasyonu uygulanır. Cevap düzeyi calibrator ve özellikler korunmuştur.

Token etiketi ile genel cevap etiketi ayrıdır. Bilinmeyen etiketler loss dışında tutulur. Eğitim, olasılık kalibrasyonu ve son doğrulama soru gruplarıyla ayrılır; token modeli kalibrasyondan sonra tüm veriyle yeniden eğitilmez. Kaynak çalışmanın doğrusal probe/loss fikirleri bağımsız uygulandı; LoRA, LM/KL ile temel model fine-tuning'i veya dış servisten otomatik etiketleme eklenmedi.

Son doğrulama: **77 test geçti**. Gerçek küçük, rastgele Transformers modelinin aktivasyonlarından sentetik token probe eğitilip yeniden üretilen cevapta skorlandığı entegrasyon testi de başarılı. Token-only CLI ile combined answer+token CLI geçici klasörde denendi; ikisi de çıkış kodu 0 ve geçerli model dosyaları üretti. Gerçek tespit başarısı ölçülmedi.

O aşamada önceki çalışır ana dosyanın ve ilk başlangıç dosyasının yedekleri tutulmuştu; bu yedekler ve bağımsız sentetik veri dosyası çalışma alanı temizliğinde kaldırıldı. Kullanım/etiketleme belgesi: [TOKEN_SCORING.md](TOKEN_SCORING.md).

## Dinamik token sinyalleri denetimi — 2 Kasım 2026

Token calibrator'ın sekiz sabit sinyale bağlı kaldığı bulundu ve düzeltildi. Öğrenilen sayısal özellikler artık eğitim bölmesinden dinamik keşfedilir. Eksik alt kümeler maskelenir; hybrid modelde ham token hidden-state ile birlikte kullanılır. Cevap sinyalleri `context:` ad alanıyla token girdilerine katılır; özel sinyal üreticisi API'si eklendi. Etiket/metadata özellik isimleri ve geçersiz sayılar denetlenir. Eski şema yükleme desteği korunurken yeni özellik şeması 2 olarak kaydedilir. Eğitimde belge/span gruplama tekrarları azaltıldı.

**87 test geçti.** Yeni testler sekizden fazla özel sinyalin öğrenilmesini, hem özel sinyal hem hidden değişiminin skora katkısını, farklı eksik alt kümeleri, holdout'taki yeni sinyalin eğitime sızmamasını, context/token hizalamasını ve eski modellerin uyumunu kapsar. Gerçek veri üzerinde yüksek doğruluk iddiası doğrulanmış değildir.

## Veri seti rehberi ve çift eğitim yapılandırması — 2 Kasım 2026

LongFact ailesi, RAGTruth, FAVA, HalluEntity, HaluEval, SelfCheckGPT, HaluBench, HealthBench annotations ve RAGTruth-TR birincil kaynaklarından incelendi. Kaynak, etiket yönü, span/cevap ayrımı, belirsiz etiketler, resmî bölüm ve hedef modelden sinyal çıkarma gereksinimleri [DATASETS.md](DATASETS.md) içinde kaydedildi. Ham veri indirilmedi veya gerçek eğitim yapılmadı.

`configs/train_joint.json` iki model için hazırlanmış girdi/çıktı yollarını, hybrid token özelliklerini ve loss ayarlarını içerir. `--config` göreli yolları ayar dosyasına göre çözer; CLI bunları geçersiz kılabilir. Varsayılan eğitim hedefi `both`, eski cevap-only yol ise açık `--train-target answer` seçeneğidir. Başarılı eğitim iki model dosyasını hash ile bağlayan model manifesti üretir; `--mode U --model-bundle ...` iki eğitilmiş modeli zorunlu yükler.

Hem cevap hem token veri okuma yolunda açık test/validation/evaluation bölümlerinin eğitime girmesi reddedilir. `group_id` veya `source_id` varsa kaynak bazında ayrım kullanılır; bu metadata özellik olarak öğrenilmez. Token verisi ilk model eğitilmeden önce okunur ve iki sınıfı içerdiği kontrol edilir. Çıktıya açık `answer_hallucination_score` alanı eklendi; eski genel skor ve ayrı `token_scores` korunur.

Son sonuç: **102 test geçti**. Konfigürasyon, göreli yollar, model paketi bütünlüğü, resmî test bölümü koruması, ortak kaynak gruplama, birlikte CLI eğitimi ve birbirinden bağımsız iki skorun aynı çıktıda bulunması doğrulandı.
