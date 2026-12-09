# V4 — JupyterLab / Colab için HalluDET-RAG

**Train.ipynb** artık varsayılan olarak yeni RAG evidence calibrator akışını seçer. Mevcut HalluDET encoder ve beş başlığı ile harici NLI dondurulur; **16 → 128 → 64 → 3**, **10.627 parametreli** yeni MLP destek / çelişki / belirsizlik kararını öğrenir. Önceki encoder eğitimi ve iki ikili calibrator akışı da ayrı seçenekler olarak korunur.

`v4` tek başına taşınabilir bir düz klasördür. `rag_runtime.zip` yalnız Python kaynaklarını içerir; açmanız gerekmez. `rag_runtime.py` bu paketi yükler, `rag_sources.json` kaynak ayarlarını taşır. Projenin üst klasöründeki `rag/` veya `configs/` klasörlerine ihtiyaç yoktur. `v4` içindeki dosyaları birlikte yükleyin; notebook ve manifest doğrulaması gerçek dosya adlarını ve SHA256 değerlerini denetler.

Soru içermeyen iddia–kanıt örneklerinde eski soru-cevap başlıkları atlanır; beş skor sıfır ve `halludet_present=0` olarak temsil edilir. Çıktı `halludet_status='question_missing'` bildirir. NLI ve kanıt özellikleri çalışır; soru uydurulmaz. Gerçek soru varsa eski beş başlık skoru ve varlık maskesi normal şekilde kullanılır.

Veri setleri burada saklanmaz. Kaynaklar çalıştırma sırasında uzak adreslerden okunur; canonical örnekler, grup ayrımı ve özellikler RAM'de tutulur. Diskte model ağırlıkları, model önbelleği ve sayısal eğitim raporu bulunabilir. Korpus veya özellik JSONL dosyası varsayılan olarak üretilmez. Korpus büyüdükçe RAM gereksinimi artar; `FIRST_N` denemeyi sınırlandırmak için kullanılabilir.

## Başlatma

1. Yeni dosyaları yükledikten sonra **kernel'ı yeniden başlatın** ve `Train.ipynb` dosyasını açın. Klasör otomatik bulunamazsa `PROJECT_DIR` alanına tam yolunu yazın.
2. Paket doğrulama hücresini çalıştırın. Colab'da eksik dosya varsa tüm V4 dosyalarını birlikte seçin; zip'i açmayın.
3. RAG ayarlarında `TRAINING_WORKFLOW='rag'`, `FIRST_N=None` ve `RAG_BASE_MODEL='bertug1911/HalluDET'` varsayılandır. Taban model alanı yerel checkpoint yolunu da kabul eder. `FIRST_N=1000`, birleştirilmiş akıştaki ilk 1.000 geçerli benzersiz iddiayı sınırlar; kaynak başına bir kota değildir. `None` bütün uygun akışı kullanır.
4. **Kaynak hazırlık kontrolünü** çalıştırın. Bu kontrol standart kütüphane ile yapılır; veri/model indirmez. Mevcut manifestte NLI-TR hariç **16 kaynak** seçilidir ve uzak okuma/adaptör yolları bağlıdır. Kontrol adaptör/uzak giriş sözleşmesini denetler; gerçek bağlantı ve kayıt hataları çalışma sırasında raporlanır. Bütün kayıtlar aynı tür altın etiket sayılmaz: doğrudan ilişkiler, kısmi hedefler, düşük ağırlıklı kanıt-saklama alıştırmaları ve sıfır ağırlıklı hukuk kanıt havuzu ayrı tutulur.
5. Bağımlılık hücresi `requirements-rag.txt` kullanır. Uyumlu CUDA PyTorch korunur. Aygıt kontrolü ve ardından eğitim hücresi çalıştırılır. Veri ve modeller ancak ilgili çalışma adımında uzak kaynaktan alınır.
6. Ayrım **%90 eğitim / %5 validation / %5 test** şeklindedir. Aynı iddia, çeviri ve ilişkili kaynak grubu birlikte kalır. Tam girdinin kesin %5 oranına sığmadığı durumda grupları bölmeyen en büyük uygulanabilir 20'nin katı kohort seçilir. Dışarı ayrılan gruplar ve fazla resmî test bileşenleri sayılarıyla raporlanır. Resmî heldout kayıtları eğitimde kullanılmaz; seçilmiş test-only kaynaklar yalnız testte kalabilir.
7. Validation en iyi epoch'u seçer; kaydedilen model ayrılmış %5 test üzerinde değerlendirilir. Sonuç yeni MLP ağırlığı ve validation/test metriklerini, grup/kaynak sayılarını ve provenance bilgisini içeren sayısal rapordur. Tam üretim eğitimi sonucu olmadan doğruluk kazanımı iddia edilmez.

Terminalden ağsız kaynak kontrolü:

```bash
python rag_runtime.py --action check
python rag_runtime.py --action check --first-n 1000
```

RAG eğitimi:

```bash
python rag_runtime.py --action train --halludet-checkpoint bertug1911/HalluDET --output ../halludet_v4_runs/rag/evidence_mlp.pt
```

Sınırlı bir deneme için komuta `--first-n 1000` eklenir. Varsayılan sınırsızdır. Gerçek küçük kaynak okuma/dönüşüm kontrolleri yapıldı; tam korpusla üretim MLP eğitimi henüz tamamlanmış değildir. Ağ, uzak dosya ve geçersiz satır hataları açıkça raporlanır.

İkili desteklenmeme etiketleri `allowed_labels=["contradiction", "unknown"]` kısmi hedefi taşır; eğitim izin verilen toplam olasılıktan marginal NLL kullanır. FCTR/FACTurk/X-Fact kanıt-saklama örnekleri `constructed_abstention` ve 0,2 ağırlıkla işaretlenir. Regulation Retrieval `evidence_pool`, ağırlık 0 rolünde tutulur ve MLP loss/başarım metriklerine girmez. Bu roller insan NLI gold ile karıştırılmaz.

RAG eğitiminde hazır kanıt snapshot'ları kullanılır. Web arama bağlantısı ayrı bir bileşendir; MLP arama sorgusu üretmeyi öğrenmez. Notebook'ta `RAG_WEB_SEARCH='duckduckgo'` anahtarsız canlı arama seçeneğidir; `RAG_RUN_WEB_EXAMPLE=False` varsayılanı canlı örneği kullanıcı başlatana kadar kapalı tutar. Brave veya SearXNG de seçilebilir. V2 özellik sözleşmesi, aynı HalluDET/NLI/retriever ağırlıklarıyla snapshot'tan canlı sağlayıcıya geçişe izin verir ve `distribution_shift=true` bildirir. Farklı ağırlık/özellik sözleşmeleri reddedilir; canlı dağılımda doğruluk ayrıca ölçülmelidir.

## Önceki V4 eğitim akışları

Notebook'ta `TRAINING_WORKFLOW='encoder'` ortak encoder ve beş başlığın önceki eğitimini; `TRAINING_WORKFLOW='legacy_calibrator'` ise önceki token/cevap ikili calibrator eğitimini seçer. Bu akışlar eski PsiloQA / TokenHD / RAGTruth-TR veri protokolünü ve checkpoint devam ayarlarını kullanır. Aşağıdaki eski eğitim komutları bu seçeneklere aittir; RAG kaynak manifestosu ve %5 ayrımı bu eski checkpoint'lerin veri protokolünü değiştirmez.

## V3'teki Python.h / Triton hatasına uygulanan düzeltme

Paylaşılan traceback'te hata ModernBERT'in RoPE matris çarpımından `torch._native` içindeki Triton `bmm_outer_product` işlemine gidiyordu. `reference_compile=False` ve SDPA seçmek tek başına bu yeni PyTorch eager override yolunu kapatmıyordu. Aynı sorun PyTorch'un [hata kaydında](https://github.com/pytorch/pytorch/issues/196977) açıklanıyor.

V4, Torch importundan önce `TORCH_DISABLE_NATIVE_JIT=1` ve `TORCH_COMPILE_DISABLE=1` ayarlar. Önceden import edilmiş Torch için belgelenmiş `torch.backends.python_native.disable_dispatch_keys('CUDA')` kontrolünü de uygular; desteklenen eski sürümlerde eşdeğer registry kontrolü kullanılır. Bu, CUDA'yı kapatmaz: işlemler normal ATen/CUDA çekirdeklerine döner. [PyTorch backend kontrolü](https://docs.pytorch.org/docs/2.15/backends.html#torch-backends-python-native)

ModernBERT ayrıca SDPA ve otomatik reference compile kapalı şekilde yüklenir. AMP, BF16/FP16, encoder eğitimi ve yerel fused AdamW korunur. Runtime politikası aynı kernel'daki diğer Python-native CUDA override'larını da etkiler. Kernel tercihi değiştiği için hız ve kayan nokta sonuçları farklı olabilir; mimari, eğitim hedefi veya token bütçesi azaltılmaz.

## Mevcut checkpoint'ten devam

Notebook'ta eski çalışmanın çıktı klasörünü gösterin. Güncel notebook kayıtlı eğitim ayarlarını checkpoint metadata'sından geri getirir:

```python
RESUME = 'auto'
RESUME_OUTPUT_DIR = '/home/jovyan/work/halludet_v4_runs/ilk_deneme'
USE_SAVED_TRAINING_SETTINGS = True
```

Bu alana klasör yazıldığında yeni `model_checkpoints/latest.json` veya eski `checkpoints/latest.json` aranır; ikisi de yoksa hata verilir ve yanlış yol yüzünden yeni eğitim başlamaz. Notebook eski çalışmanın N, epoch, öğrenme hızı ve diğer eğitim ayarlarını geri yükler; aygıt, önbellek ve test ayarları güncel notebook'tan alınır. Gerçek işlenmiş örnek ve adım sayısı eğitimden önce yazdırılır. `notebook_resume_config.json` çıktı klasörüne yazılır. Eski veri protokolü ve kaynak dosyaları korunmuştur. Runtime kernel politikası değiştiğinden farklı backend'ler arasında sayısal olarak birebir sonuç vaat edilmez.

Son paylaşılan kayıtta `adım=15069, işlenmiş=60276` görünüyor. Hata, bir sonraki eğitim grubunu okurken oluştu; bu grup optimizer'a verilmeden önce tamamlanmış checkpoint yazıldı. Kayıtlı ilerleme için `latest.json` ve checkpoint manifestosu esas alınır; hata sonrası `training_report.json` eski kalabilir. Devam sırasında akış baştan okunup kayıtlı konuma ilerleyebilir; önceki 60.276 örnek tekrar eğitilmez.

Terminalden eski çalışmaya devam:

```bash
python train.py --config train.json --max-train-samples 1000 --output-dir /home/jovyan/work/halludet_v3_runs/ilk_deneme --resume auto
```

Önceki çalışmanın N/epoch ayarları farklıysa bunları aynı değerlerle geçirin. Değişen eğitim ayarları strict kontrolle reddedilir.

## Önceki token ve cevap MLP calibrator eğitimi

`Train.ipynb` defterinde `TRAINING_WORKFLOW='legacy_calibrator'` seçin. Önceki **Eğitim ayarları** hücresindeki aşağıdaki değerler bu akışa aittir; yeni RAG MLP'si değildir.

```python
RESUME = 'calibrator'
BASE_MODEL = 'bertug1911/HalluDET'
MAX_TRAIN_SAMPLES = 1000
EPOCHS = 3
CALIBRATOR_LEARNING_RATE = 0.001
CHECKPOINT_EVERY_STEPS = 250
CHECKPOINT_TEST_SAMPLES = 100
```

Calibrator modu Hugging Face checkpoint'ini indirir. `BASE_MODEL` alanı yerel model klasörünün yolunu da kabul eder. Taban checkpoint `encoder/`, `tokenizer/`, `heads.safetensors` ve `manifest.json` içerir. `BASE_REVISION` ile Hugging Face'teki bir commit seçilebilir. Pencere ayarları ve eğitim/test ayrımı taban checkpoint'ten gelir. İlk N eğitim örneği aynı veri kaynaklarından akıtılır.

Encoder ve beş tahmin başlığı dondurulur. Beş başlığın skorları token ve cevap için ayrı ayrı 10.000 parametreli MLP'ye girer. Uzun cevaplarda MLP girdisi, her başlığın pencereler arasındaki en yüksek skorudur. Eğitim sonrası risk skorlarını bu iki MLP üretir. Güven skoru, beş başlığın uyumundan ve entropisinden hesaplanmaya devam eder. Ara kayıtlarda ayrılmış test kümesinden `CHECKPOINT_TEST_SAMPLES` kadar örnekle cevap ve token metrikleri hesaplanır.

Notebook çıktıları `RUN_NAME` değerine `_calibrator` eklenerek ayrı çalışma klasörüne yazılır. `CALIBRATOR_RESUME='auto'` ve aynı eğitim ayarlarıyla bu çalışmaya devam edebilirsiniz. Yeni deneme için `RUN_NAME` değiştirin. Checkpoint içindeki `calibrators.safetensors`, iki MLP'nin ağırlıklarını taşır. Güncel `testv1.ipynb` defterine bu checkpoint klasörünü vererek eğitim sonrası değerlendirmeyi çalıştırabilirsiniz.

```bash
python train.py --mode C --base-model bertug1911/HalluDET --max-train-samples 1000 --checkpoint-test-samples 100 --output-dir ../halludet_v4_runs/ilk_deneme_calibrator
```

## TokenHD bağlantı kesintisi

Uzun TokenHD JSONL akışında eski okuyucu üç yeniden bağlanma hakkını bütün dosya boyunca sayıyordu. V4 okuyucusu her başarılı satırdan sonra ardışık hata sayacını sıfırlar ve aynı konumda en çok sekiz kez yeniden dener. Yalnız tamamen okunmuş satırların byte konumunu ilerletir; yarım satırı atıp HTTP Range ile son tamamlanmış satırdan tekrar başlar. Sunucu Range isteğini karşılamazsa sessizce kayıt atlamaz veya çoğaltmaz, açık hata verir. Yeniden bağlanma ve bekleme süresi konsolda görünür.

Eğitim hatası nedeniyle alınan checkpoint'in 100 örneklik testi `skipped` / `training_error` olarak işaretlenir; bu, model kaydının başarısız olduğu anlamına gelmez. `data.py` ve `adapters.py` değişmediği için eski checkpoint veri parmak izi geçerli kalır. HTTP aktarım sürümü eğitim raporunda ayrı gösterilir.

## Yeni çalışma / test / kullanım

```bash
python verify_files.py
python train.py --config train.json --max-train-samples 1000 --output-dir ../halludet_v4_runs/ilk_deneme --resume auto
python train.py --config train.json --mode E --max-test-samples 100 --output-dir ../halludet_v4_runs/ilk_deneme
python train.py --config train.json --mode U --output-dir ../halludet_v4_runs/ilk_deneme --question "Türkiye'nin başkenti neresidir?" --answer "İstanbul."
```

## Yerel checkpoint ile 21.000 örneklik ayrıntılı değerlendirme

`evaluate_checkpoint.py` modeli yerel çalışma klasöründen, `model_checkpoints/` klasöründen, `latest.json` dosyasından veya tek checkpoint klasöründen yükler. Varsayılan **21.000 örnek ayrılmış test kümesindendir**; modelin eğitiminde kullanılan ilk N örnek değildir. PsiloQA, TokenHD ve RAGTruth-TR verileri eğitimdeki gibi internetten akıtılır, önceden topluca indirilmez.

JupyterLab/Colab için ayrı **`testv1.ipynb`** defterini açın. Yol olarak yalnız `MODEL_DIR` alanını doldurun. Örneğin `model/` içinde doğrudan `encoder/`, `tokenizer/`, `heads.safetensors` ve `manifest.json` bulunur; optimizer dosyası test için gerekmez. `MAX_SAMPLES=21000`, `SPLIT="test"` varsayılandır. Hücreleri sırayla çalıştırın. Defter V4 kodunu otomatik bulur, dosyaları kontrol eder, eksik bağımlılıkları kurar, komutu aynı kernel'ın Python ortamında çalıştırır ve JSON raporundaki cevap/token ile veri seti metriklerini tablo olarak gösterir. Rapor yolu otomatik seçilir. Defterin ayarları ve çıktıları kaydedilebilir; doğrulama bu defteri yapı düzeyinde denetler.

```bash
python evaluate_checkpoint.py "/home/jovyan/work/halludet_v4_runs/ilk_deneme" --max-samples 21000
```

Sonuçta cevap ve token düzeyinde Accuracy, Precision, Recall, Specificity, F1, confusion matrix, Macro-F1, balanced accuracy, AUC, Brier, log-loss ve güven ortalaması; ayrıca veri seti bazında aynı metrikler yazılır. JSON raporu varsayılan olarak checkpoint klasörünün yanına `evaluation_test_21000.json` adıyla kaydedilir. `--output-json` başka bir yol seçer. Gerçekte daha az bağımsız kayıt bulunursa kullanılan sayı ve eksik miktar raporlanır. GPU yoksa `--device cpu` seçilebilir. Modelin kaydedilmiş optimizer durumu değerlendirmede belleğe alınmaz.

Yalnız değerlendirme için kopyalanmış bir checkpoint'te `training_state.pt` bulunmayabilir. Kod, encoder/tokenizer/başlık dosyalarını manifest boyutu ve SHA256 ile doğrulayarak bu kopyadan **değerlendirme** yapabilir; eksik optimizer/RNG durumu ile eğitimden devam edilemez. Windows PowerShell'de çalışma klasörü `C:\WINDOWS\system32` ise `./.venv` gibi göreli yollar bu klasöre bakar; proje klasörüne `Set-Location` ile geçin veya Python/kod dosyalarının tam yollarını kullanın.

Eğitimde görülen örnekleri özellikle ölçmek için `--split train` eklenebilir. Bu sonuç eğitim kümesi başarımıdır; gerçek genelleme ölçüsü olarak kullanılmamalıdır.

Varsayılan yerel çıktılar kardeş `halludet_v4_runs`, önbellekler kardeş `halludet_v4_cache` klasörüne yazılır. Colab'da Drive kaydı açıksa çıktılar `/content/drive/MyDrive/halludet_v4_runs` altında kalır; geçici önbellek VM'nin `/content/.cache/halludet-v4` yolundadır. Kaynak klasörüne bytecode yazılması kapalıdır.

Her 250 optimizer adımında, epoch sonunda ve normal kesmede güvenli sınırda checkpoint alınır. Bir adım varsayılan dört örnektir. Kesme sonrası kayıt tamamlandı mesajını bekleyin. Ani VM kapanması veya kernel'ın zorla silinmesinde son tamamlanmış kalıcı checkpoint kullanılabilir. [Colab VM/Drive açıklaması](https://research.google.com/colaboratory/faq.html)

## Her adımda loss ve checkpoint testi

Her optimizer adımında `loss`, `token_loss` ve `cevap_loss` yazılır. Token/cevap bileşenleri o adımda gerçekten kullanılan belge sayısıyla ortalanır; toplam loss, ayarlardaki token/cevap ağırlıkları uygulanmış gerçek eğitim hedefidir. Son küçük grupta da doğru payda kullanılır. FP16 optimizer güncellemesi atlanırsa durum ve ayrı deneme sayısı gösterilir. Adım değerleri `loss_history.jsonl` dosyasına da eklenir.

Her normal checkpoint kaydedildikten sonra eğitim/test kaynak ayrımındaki **100 test örneği** değerlendirilir. Konsolda tek genel yüzde yerine **Accuracy, Precision, Recall, Specificity ve F1 Score** ayrı ayrı 0–1 aralığında yazılır. Beş değer hem cevap hem token düzeyinde hesaplanır; veri seti bazında ayrıntılar da JSON raporuna eklenir. Eğitim sırasında kullanılan modele doğrudan test yapılır; ikinci bir encoder veya optimizer kopyası yüklenmez ve eğitim durumu/RNG korunur.

Pozitif sınıf halüsinasyon/risk=1, negatif sınıf risk=0'dır. Formüller: Accuracy=(TP+TN)/N; Precision=TP/(TP+FP); Recall=TP/(TP+FN); Specificity=TN/(TN+FP); F1=2TP/(2TP+FP+FN). Paydası sıfır olan metrik konsolda **N/A** görünür ve JSON'daki `undefined_metrics` listesinde belirtilir. Eski Precision/Recall/F1 sayısal alanlarının sıfır-payda=0 davranışı geriye uyumluluk için korunur; yeni Specificity değeri bu durumda null'dır. TokenHD yumuşak hedefleri sınıflandırma metrikleri için 0.5 ile ikili etikete çevrilir. Metrikler gerçek değerlendirilen örnek/token sayısına göre hesaplanır.

İlk testte yalnız küçük bir test grubu akıştan hazırlanıp `checkpoint_test_examples.json` önbelleğine yazılır. Sonraki checkpointler aynı örneklerle karşılaştırılır. Eğitimde daha sonra görülen soru hash'leriyle çakışan örnekler elenir, gerekirse grup tamamlanır. Aynı model adımı değişmeden tekrar kaydedilirse aynı test sonucu yeniden kullanılabilir. Veri akışı hata verirse veya 100 bağımsız örnek bulunamazsa gerçek sayı/hata raporlanır; tamamlanmış checkpoint korunur. Kullanıcı eğitimi keserken test iptal edilebilir.

Notebook ayarları:

```python
CHECKPOINT_EVERY_STEPS = 250
CHECKPOINT_TEST_SAMPLES = 100
KEEP_CHECKPOINTS = 2  # 0: tüm modeller; pozitif sayı: son kaç checkpoint tutulacak
```

Varsayılan son iki model kaydı korunur. `KEEP_CHECKPOINTS=0` tüm model kayıtlarını tutar ve daha fazla disk kullanır. Tüm değerlendirme geçmişi ayrıca `checkpoint_history.jsonl` içinde kalır. Her checkpoint kendi klasöründedir:

```text
halludet_v4_runs/ilk_deneme/
  loss_history.jsonl
  checkpoint_history.jsonl
  checkpoint_test_examples.json
  model_checkpoints/
    checkpoint-000000000250-.../
      encoder/
      tokenizer/
      heads.safetensors
      training_state.pt
      manifest.json
      training_metrics.json
      evaluation.json
    checkpoint-000000000500-.../
      ...
```

`evaluation.json` ve `training_metrics.json`, model kaydı tamamlandıktan sonra atomik yazılan yan raporlardır; modelin tamamlanmış checkpoint manifestosu sonradan değiştirilmez. Böylece değerlendirme hatası sağlam model kaydını bozmaz.

## Jupyter'da checkpoint klasörünü açma

`checkpoints` adlı klasör, bazı Jupyter sürümlerinin kendi Contents API yoluyla çakışır; dosya tarayıcısında bu klasör açılmayabilir. Bu bir [Jupyter kayıtlı sorunudur](https://github.com/jupyter-server/jupyter_server/issues/950). Yeni model kayıtları bu nedenle **model_checkpoints/** içine yazılır. Eski `checkpoints/` kayıtları devam, test ve kullanımda otomatik bulunur.

Eğitimi durdurup güncel dosyaları yükledikten sonra kernel'ı yeniden başlatın. Aynı çalışma klasörü ve eğitim ayarlarıyla `RESUME='auto'` kullanın. Eski `checkpoints/` varsa ve `model_checkpoints/` yoksa notebook/eğitici önce son tamamlanmış kayıt pointer'ını kontrol eder, sonra klasörü aynı dizinde `model_checkpoints/` adına geçirir. Bu bir klasör adı değişikliğidir; model ağırlıkları kopyalanmaz veya değiştirilmez. İki klasör de varsa birleştirme, silme veya üzerine yazma yapılmaz. Notebook bulduğu devam kaydını ve yeni kayıtların yazılacağı yolu gösterir.

Eski kodla eğitim halen sürüyorsa asıl klasörü yeniden adlandırmayın. Terminalde çalışma klasörüne gidip `ls -lah checkpoints` ile içeriği görebilirsiniz. Dosya sisteminiz sembolik bağlantıyı destekliyorsa `ln -s checkpoints model_kayitlari` ile ayrıca tarayıcıdan açılabilecek bir ad oluşturabilirsiniz. Bu işlem çalışan eğitimin yazdığı yolu değiştirmez.

Checkpoint; encoder, başlıklar, tokenizer, optimizer, scaler, RNG ve akış konumunu içerir. Resume sırasında deterministik veri akışı işlenen konuma kadar tekrar okunabilir; bu örnekler tekrar eğitilmez. GPU/gerçek model kontrolü başarısız olursa mevcut checkpoint pointer'ı değiştirilmez.

## Mimari ve veri

Çok dilli `jhu-clsp/mmBERT-small` encoder ve beş başlık; her token için risk ve kalibre edilmemiş güven, tüm cevap için risk ve kalibre edilmemiş güven üretir. Toplam soru + kaynak + cevap penceresi 1024 token, varsayılan eğitim üç epoch'tur. Encoder da eğitilir; CUDA'da BF16/FP16, CPU'da FP32 seçilir.

- **PsiloQA:** sabit sürümlü uzak Parquet akışı; `[HAL]...[/HAL]` aralıkları offset mapping ile tokenlara taşınır.
- **TokenHD:** matematik/kod JSONL HTTP akışı; hazır yumuşak token hedefleri korunur. Qwen3-8B'nin yalnız tokenizer'ı indirilir, öğretmen model çalıştırılmaz.
- **RAGTruth-TR:** Türkçe prompt/cevap/anotasyon akışı, özgün kaynak kimlikleriyle eşlenir.

Tüm corpus'u önceden indiren veya birleştiren bir hazırlık adımı yoktur. Kaynak grubu hash'iyle yaklaşık %90 eğitim / %10 test ayrımı korunur. İlk N, kaynakların deterministik karışımındaki ilk N geçerli eğitim örneğidir; aynı kohort her epoch kullanılır, sınırlı shuffle sıralamayı değiştirir. Bu yöntem tüm corpus üzerinden küresel rastgele örnekleme değildir.

Sınıf ağırlıkları ilk en fazla 256 eğitim örneğinden tahmin edilip sabitlenir; bu örnekler de eğitilir. Değerlendirme eğitimde görülen soru hash'leriyle eşleşen test kayıtlarını eler ve sayısını raporlar. Önceki v1 kesin satır sayıları bu akış için varsayılmamalıdır.

## Salt okunur sistemde PyArrow

`/opt/jupyterlab/.../site-packages` salt okunursa, sistemde kurulu bir paketi kaldırmaya çalışan pip komutu `Read-only file system` hatası verir. Eski `<25` sınırı Arrow 25.0.1'i düşürmeye çalışıyordu; güncel gereksinim bu sürümü kabul eder. Mevcut sürüm uygunsa `--upgrade` veya `--force-reinstall` kullanmadan pip onu korur. [pip davranışı](https://pip.pypa.io/en/stable/cli/pip_install/)

```python
%pip install "pyarrow>=15,<26"
```

PyArrow 25.0.1 + datasets 4.8.4 ile yerel Parquet akışı/filtreleme ve gerçek PsiloQA/RAGTruth-TR akışları ayrıca kontrol edildi. Bu kontrol Windows/Python 3.11 ortamında yapıldı; servisinizin Python 3.14 ortamında aynı kodlar eğitim sırasında çalışır.

Sabit kaynakları el ile değiştirmek yerine bu gereksinimi içeren güncel dosyaları birlikte yükleyin; aksi halde notebook'un manifest kontrolü değişikliği bildirir. Başka bir sistem paketi de uyumsuz ve salt okunursa, sistemden kaldırmak yerine hizmetin yazılabilir sanal ortam/kernel desteğini kullanın.

## Dosya doğrulama

Manifest dosya sayısını ve adlarını gerçek klasörden üretir. Notebook yüklenen doğrulama kodunu çalıştırmadan önce sabit kaynak/ayar/rehber/test dosyalarının SHA256 değerlerini kontrol eder. `Train.ipynb` JSON/Python hücre yapısıyla doğrulanır; böylece kaydedilen notebook parametreleri ve çıktıları kullanılabilir. `package_manifest.json` notebook'a gömülü beklenen manifestoyla birebir eşleşmelidir.

Eksik, değiştirilmiş, bozuk, boş veya beklenmeyen dosyalar adlarıyla bildirilir. Dosyalar doğrudan tek v4 klasöründe bulunmalıdır. Jupyter'ın otomatik gizli editör dosyaları dağıtıma dahil değildir. Notebook parametrelerini veya CLI seçeneklerini kullanın; sabit kaynakları değiştirmeniz SHA256 kontrolünü bozar.

## Doğrulanan kapsam

127 CPU testi eğitim/kesme/devam, eski/yeni checkpoint dizinlerinin uyumu, kayıpsız klasör adı geçişi, dosya doğrulama, runtime native override kontrolü, erken model kontrolü, adım loss hesabı ve checkpoint değerlendirmesini kapsar. Gerçek küçük ModernBERT ile preflight RNG/gradient/mod/buffer durumunu korur; hata halinde veri ve checkpoint'e dokunmadığı test edilir. Test değerlendirmesinde 100 örneklik doğruluk hesabı, beş metrik için bilinen confusion matrix, sınıf bulunmayan/boş/küçük kümeler, eğitim sorularının elenmesi ve değerlendirme sonrası eğitim durumunun korunması test edilir. Ağ kesintisinin kısmi gruptan sonra kayıpsız devamı, kayıtlı notebook ayarlarının geri yüklenmesi, yalnız model ağırlıklarını yükleme, eksik eğitim durumu dosyasından değerlendirme, model klasörünün yükleme doğrulaması ve açık eğitim/test bölümünün ayrılması da test edildi. Calibrator testi iki MLP'nin ayrı ayrı güncellenmesini, ara test örnek sayısını, checkpoint'ten devam etmeyi, donmuş ağırlıkların eşitliğini ve yüklenen MLP skorlarını kontrol eder.

Gerçek sabit sürümlü TokenHD matematik HTTP akışında bağlantı iki satırdan sonra yapay olarak kesildi; byte 23730 konumundan Range/206 ile devam edildi. İlk sekiz kayıt, yerel referansın ilk sekiz kaydıyla aynı sırada ve eksiksiz eşleşti.

Yerel RTX 4050 üzerinde **PyTorch 2.15.0+cu132, BF16 ve gerçek mmBERT-small** ile bmm/SDPA runtime kontrolü, model preflight'i, 1024 token ileri/geri geçiş ve fused AdamW optimizer adımı başarılı oldu. Küçük bir yerel encoder ile CUDA/BF16 eğitimini dört örnekte kesip checkpoint'ten sekiz örneğe/iki optimizer adımına tamamlama akışı da geçti. Bu Windows/CUDA denemeleri, paylaşılan Linux/Python 3.14 servis ortamının birebir denemesi değildir. Notebook bu ortamda gerçek kontrolleri eğitimden önce tekrar yapar. Bu kontroller modelin halüsinasyon tespit başarımını ölçmez.

Testler:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q
```

PowerShell:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
python -m pytest -q
```
