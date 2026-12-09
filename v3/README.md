# v3 — Tek klasörden eğitim

Bu dağıtım **26 dosyadan oluşan tek bir `v3` klasörüdür**. Bütün dosyalar aynı seviyededir. Klasörün tamamını JupyterLab'a veya Drive'a yükleyip `Train.ipynb` dosyasını açın. Veri setlerini, model ağırlıklarını veya eski proje klasörünü önceden taşımanız gerekmez.

## JupyterLab / Google Colab

1. GPU çalışma zamanı ve bu ortama ait Python kernel'ını seçin.
2. Notebook hücrelerini sırayla çalıştırın. Gerekirse `PROJECT_DIR` alanına yüklediğiniz `v3` klasörünün tam yolunu yazın.
3. Notebook bütün dosyaları doğrular. Colab'da dosyalar eksikse normal çoklu dosya seçimi açılır: bilgisayarınızdaki `v3` klasörünün **içindeki 26 dosyanın tamamını**, `Train.ipynb` dahil, birlikte seçin. JupyterLab'da dosyaları arayüzden aynı klasöre yükleyip doğrulama hücresini tekrar çalıştırın.
4. Başarı çıktısı şöyledir:

   ```text
   26/26 dosya yüklendi/tanındı.
   [DOĞRULAMA] 26/26 dosya doğrulandı.
   ```

5. Bağımlılık hücresi `%pip install -r requirements.txt` çalıştırır. Mevcut uyumlu CUDA PyTorch kurulumu korunur. Kernel yeniden başlatılırsa önceki hücreleri tekrar çalıştırın.
6. Eğitim hücresinde `MAX_TRAIN_SAMPLES = 1000` ile başlayın; istediğiniz N değerini yazın veya tüm eğitim akışı için `None` seçin. Varsayılan üç epoch'tur.
7. Yeni denemede `RUN_NAME` değerini değiştirin. Aynı eğitimden devam ederken örnek sınırı, epoch, model ve veri ayarlarını koruyup `RESUME = 'auto'` kullanın.

## Dosyalar nasıl doğrulanır?

Beklenen 26 dosyanın adları ve doğrulama bilgileri hem `package_manifest.json` hem notebook içinde bulunur. Notebook, yüklenen `verify_files.py` kodunu çalıştırmadan önce bu dosyanın da SHA256 değerini kontrol eder.

24 sabit kaynak/ayar/rehber/test dosyası SHA256 ile doğrulanır. Düzenlenebilir `Train.ipynb`, JSON ve Python hücre yapısıyla kontrol edilir; böylece örnek sayısı gibi notebook parametrelerini kaydetmek ve hücre çıktıları oluşturmak doğrulamayı bozmaz. `package_manifest.json`, notebook'a gömülü beklenen manifestoyla birebir karşılaştırılır. Her dosya bu yöntemlerden biriyle doğrulanır; yalnız dosya sayısına bakılmaz.

Eksik, boş, bozuk, değiştirilmiş veya beklenmeyen dosyalar adlarıyla bildirilir. Eski kaynak alt klasörleri bulunursa doğrulama durur. Jupyter'ın otomatik oluşturabildiği gizli editör dosyaları dağıtıma dahil değildir. Eğitim parametrelerini notebook'ta veya CLI seçenekleriyle değiştirin; sabit dosyaları değiştirmek SHA256 kontrolünü başarısız kılar.

Terminalden aynı kontrol:

```bash
python verify_files.py
```

## Terminalden eğitim, test ve kullanım

`v3` klasöründe ve bağımlılıkların kurulu olduğu Python ortamında:

```bash
python verify_files.py
python train.py --config train.json --max-train-samples 1000 --output-dir ../halludet_v3_runs/ilk_deneme --resume auto
python train.py --config train.json --mode E --max-test-samples 100 --output-dir ../halludet_v3_runs/ilk_deneme
python train.py --config train.json --mode U --output-dir ../halludet_v3_runs/ilk_deneme --question "Türkiye'nin başkenti neresidir?" --answer "İstanbul."
```

## Çıktılar ve kalıcı kayıt

Kod klasörü düz kalabilsin diye varsayılan eğitim çıktıları kardeş `halludet_v3_runs`, önbellekler kardeş `halludet_v3_cache` klasörüne yazılır. Kaynak importları için `__pycache__` yazılması kapalıdır. Python test önbelleği de kaynak klasörünün dışındadır.

Colab'da Drive kaydı açıksa önceki eğitimleri bulabilmek için mevcut `/content/drive/MyDrive/halludet_v2_runs` yolu korunur. Geçici HF/token önbelleği VM'nin `/content/.cache/halludet-v2` yolundadır. Drive kapalıysa VM silindiğinde yerel kayıtlar kaybolabilir. [Colab VM/Drive açıklaması](https://research.google.com/colaboratory/faq.html)

Ara kayıt varsayılan her 250 optimizer adımında, epoch sonunda ve normal kesmede güvenli adım sınırında alınır. Bir adım varsayılan dört örneği kapsar. Notebook kesmesi/Ctrl+C sonrasında kayıt tamamlandı mesajını bekleyin; kernel'ı hemen zorla kapatmayın. Ani VM kapanmasında yalnız son tamamlanmış kalıcı checkpoint korunur.

Checkpoint; encoder, beş başlık, tokenizer, optimizer, AMP scaler, RNG ve akış konumunu içerir. `--resume auto` aynı çıktı klasöründe son tamamlanmış kaydı bulur. İnternet akışı işlenen konuma kadar tekrar okunabilir; bu sırada önceki örnekler tekrar eğitilmez. Önceki v2/v3 checkpoint'leri aynı veri protokolü ve eğitim ayarlarıyla kullanılabilir; yerel eski çıktı klasörünü `--output-dir` ile açıkça seçin. Kaydedilmemiş v1 RAM durumu kurtarılamaz.

## Mimari ve çevrimiçi veri

Model, çok dilli `jhu-clsp/mmBERT-small` encoder'ı ve beş başlık kullanır. Her token için risk ve kalibre edilmemiş güven; genel cevap için risk ve kalibre edilmemiş güven üretir. Toplam soru + kaynak + cevap penceresi 1024 tokendır. Encoder da eğitilir; CUDA'da BF16/FP16, CPU'da FP32 kullanılır.

`Python.h` hatasını tetikleyebilen otomatik Triton derlemesi için `reference_compile=False`, dikkat işlemleri için PyTorch `sdpa` seçilir. Bu politika yeni eğitim ve checkpoint yüklemelerinde uygulanır; CUDA ve yerel fused AdamW kullanılabilir. [ModernBERT ayarları](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/modernbert)

- **PsiloQA:** sabit sürümlü uzak Parquet akışı; `[HAL]...[/HAL]` aralıkları offset mapping ile tokenlara taşınır.
- **TokenHD:** matematik/kod JSONL kayıtları HTTP üzerinden okunur. Qwen3-8B'nin yalnız tokenizer dosyaları indirilir; öğretmen model çalıştırılmaz. Hazır yumuşak token hedefleri korunur.
- **RAGTruth-TR:** Türkçe prompt/cevap ve anotasyon akışı, özgün kaynak kimlikleriyle eşlenir. Geçersiz anotasyonlar raporlanır.

Tüm veriyi önceden indiren/birleştiren hazırlık adımı yoktur. Encoder ağırlıkları ve tokenizer'lar ilk kullanımda indirilir. Parquet row group'ları, HTTP ve sınırlı shuffle tamponu nedeniyle ilk örnekten önce bir miktar ağ okuması olur.

Kaynak grupları sabit hash ile yaklaşık %90 eğitim / %10 test ayrılır. Düz klasöre geçiş bu veri protokolünü değiştirmez. İlk N, kaynakların deterministik karışımındaki ilk N geçerli eğitim örneğidir ve epoch'lar arasında aynı kalır; sınırlı shuffle yalnız sırayı değiştirir. Bu, tüm corpus üzerinden küresel rastgele örnekleme değildir.

Sınıf ağırlıkları ilk en fazla 256 eğitim örneğinden tahmin edilip sabitlenir; bu örnekler de eğitilir. Değerlendirmede eğitimde görülmüş soru hash'leriyle eşleşen kayıtlar elenir ve sayısı raporlanır. Eski kesin satır sayılı v1 bölümlemesinin büyüklükleri burada varsayılmamalıdır.

## Yerel Python ortamı ve kontroller

Python 3.11 veya üzeri kullanın. Yerel sanal ortamı `v3` klasörünün dışında oluşturup aynı kernel'ı JupyterLab'da seçin. GPU için platformunuza uygun CUDA PyTorch kurulumunu kullanın. [Resmî PyTorch seçicisi](https://pytorch.org/get-started/locally/)

54 CPU testi; eğitim/kesme/devam, gerçek küçük ModernBERT yükleme ve dosya doğrulama hatalarını kapsar. Ayrıca canlı veri akışıyla küçük CPU eğitim/devam/test/kullanım akışı daha önce doğrulandı. Bunlar gerçek bir Colab GPU oturumu veya model başarım değerlendirmesi değildir. Testleri kaynak klasörüne bytecode yazmadan çalıştırın:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q
```

PowerShell:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
python -m pytest -q
```
