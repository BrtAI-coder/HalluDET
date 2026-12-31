# v2: JupyterLab / Google Colab için akışlı eğitim

Bu klasör tek başına taşınabilir. `v2/` klasörünü veya onu içeren ZIP arşivini yükleyip **[Train.ipynb](Train.ipynb)** dosyasını açın. Önceden birleştirilmiş veri, `.venv`, model ağırlıkları veya ana proje klasörü yüklemek gerekmez. İnternet erişimi gerekir.

Model, çok dilli `mmBERT-small` encoder'ı ve beş başlıkla token/cevap riskini ve kalibre edilmemiş güven ölçülerini üretir. Toplam soru + kaynak + cevap penceresi 1024 tokendır. Encoder da eğitilir; varsayılan üç epoch korunur. CUDA varsa BF16 veya FP16, aksi halde CPU/FP32 kullanılabilir.

ModernBERT yüklenirken `reference_compile=False` ve `attn_implementation="sdpa"` seçilir. Bu politika yeni eğitim, checkpoint'ten devam ve değerlendirmede uygulanır. CUDA ve yerel fused AdamW korunur; bazı Transformers sürümlerinin otomatik Triton derlemesi kullanılmaz. Model ağırlıkları, başlıklar ve eğitim hedefi aynıdır; derleme kullanan bir ortama göre hız ve kayan nokta sonuçlarında küçük farklar olabilir. [ModernBERT ayarları](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/modernbert)

## Colab'da çalıştırma

1. Colab'da GPU çalışma zamanı seçin: **Runtime → Change runtime type → GPU**. GPU tipi ve kesintisiz çalışma süresi hizmet tarafından garanti edilmez. [Colab açıklaması](https://research.google.com/colaboratory/faq.html)
2. `Train.ipynb` dosyasını açın. Klasör VM'de yoksa notebook, `v2.zip` yükleme seçeneği sunar; yalnız notebook dosyasını yüklemek Python kaynaklarını taşımaz. Alternatif olarak `v2` klasörünü Drive'a koyup notebook'taki `PROJECT_DIR` alanına konumunu yazın.
3. Notebook hücrelerini sırayla çalıştırın. `%pip` bağımlılıkları açık kernel'a kurar; ayrıca sanal ortam etkinleştirmek gerekmez. Uyumlu mevcut CUDA PyTorch paketi korunur. Windows'a özel CUDA wheel'i Colab'a kurulmaz. [IPython `%pip`](https://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-pip)
4. `MAX_TRAIN_SAMPLES = 1000` ile başlayın. Örneğin 100.000 için `100000`, bütün eğitim akışı için `None` seçin. `EPOCHS` varsayılan 3'tür. Yeni bir deneme için `RUN_NAME` değerini değiştirin.
5. Notebook'ta Drive kaydı açık tutulursa model/optimizer ara kayıtları Drive'da kalır. Kod klasörü Drive'da olsa bile token ve Hugging Face önbellekleri `--cache-dir` / `--hf-cache-dir` ile açıkça VM'nin `/content/.cache/halludet-v2/` klasörüne yönlendirilir. Böylece geçici önbellek için çok sayıda Drive işlemi yapılmaz. Drive bağlamak kendi hesabınızda izin vermenizi gerektirir.

Notebook eğitimi ayrı bir shell süreci yerine aynı Python işlemi içinde başlatır. Durdurma düğmesi / **Interrupt kernel** sonrasında ara kayıt tamamlandı mesajını bekleyin; hemen kernel'ı yeniden başlatmayın. VM'nin zorla silinmesi, elektrik kesilmesi veya ikinci kez zorla durdurma yeni kayıt yazılmasını engelleyebilir. Böyle durumda yalnız son tamamlanmış kalıcı kayıttan devam edilir. Colab VM dosyaları oturumla kaybolabilir; yalnız `/content/...` altındaki bir checkpoint kalıcı yedek değildir. [Colab VM ve Drive davranışı](https://research.google.com/colaboratory/faq.html)

## JupyterLab / yerel sanal ortam

Hazır bir JupyterLab hizmetinde klasörü yükleyip `Train.ipynb` hücrelerini çalıştırın. Python 3.11 veya üzeri kullanın. Yerel Windows kurulumunda, **v2 klasöründe**:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt jupyterlab ipykernel
.\.venv\Scripts\python.exe -m ipykernel install --user --name halludet-v2 --display-name "Hallucination Detector v2"
.\.venv\Scripts\python.exe -m jupyterlab
```

Linux/macOS'ta aynı kurulum:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt jupyterlab ipykernel
.venv/bin/python -m ipykernel install --user --name halludet-v2 --display-name "Hallucination Detector v2"
.venv/bin/python -m jupyterlab
```

Notebook'ta **Hallucination Detector v2** kernel'ını seçin. GPU kullanacaksanız platformunuza/driver'ınıza uygun PyTorch CUDA kurulumunu [resmî seçiciden](https://pytorch.org/get-started/locally/) yapın; yalnız GPU donanımı bulunması CPU sürümü Torch'u hızlandırmaz. Notebook GPU kontrolünü gösterir; CPU denemesi için `REQUIRE_GPU = False` seçilebilir.

## Terminalden kullanım

`v2` klasöründe, notebook ile aynı kernel/sanal ortamın Python'unu kullanın:

```bash
python train.py --config configs/train.json --max-train-samples 1000 --output-dir runs/ilk_deneme --resume auto
```

`--resume auto`, çıktı klasöründe tamamlanmış bir kayıt varsa devam eder; yoksa yeni eğitim başlatır. Devam ederken örnek sınırı, veri sürümleri, bölümleme, karıştırma ve model ayarları aynı kalmalıdır. İlk N örnek kohortu epoch'lar arasında korunur; epoch içindeki sınırlı karıştırma sırası değişebilir. Farklı ayarlarla deneme için yeni bir çıktı klasörü kullanın.

```bash
# Ayrılmış test akışından ilk 100 geçerli örnek
python train.py --config configs/train.json --mode E --max-test-samples 100 --output-dir runs/ilk_deneme --resume auto

# Eğitilmiş modelle dört skoru üret
python train.py --config configs/train.json --mode U --output-dir runs/ilk_deneme --resume auto --question "Türkiye'nin başkenti neresidir?" --answer "İstanbul."
```

## Veri nasıl gelir?

- **PsiloQA:** sabit sürümlü uzak Parquet kaynakları akış halinde okunur; `[HAL]...[/HAL]` aralıkları doğrulanır.
- **TokenHD:** matematik/kod JSONL dosyaları HTTP üzerinden ilerledikçe okunur. Yalnız Qwen3-8B **tokenizer** dosyaları indirilir; Qwen model ağırlığı indirilmez. Hazır yumuşak token hedefleri karakter aralıklarına taşınır.
- **RAGTruth-TR:** Türkçe veri akışına, özgün İngilizce cevap akışından kaynak kimlikleri eşlenir. Kaynak bağlamı ve cevap korunur; geçersiz/çeviride uyuşmayan anotasyonlar raporlanır.

Eğitim başlamadan bütün veri setini indiren/birleştiren bir hazırlama komutu yoktur. Encoder ağırlıkları ve tokenizer'lar ilk kullanımda bir kez indirilir; bunlar veri seti değildir. Parquet metadata/row group'ları, HTTP tamponları ve sınırlı karıştırma tamponu nedeniyle ilk örnekten önce bir miktar okuma olabilir. Bütün corpus RAM'e veya önceden hazırlanmış birleşik dosyaya yüklenmez. Ağ hatası veri kaydı gibi sessizce atlanmaz.

Tam veri ön taraması yapmamak için sınıf ağırlıkları ilk **en fazla 256 geçerli eğitim örneğinden** tahmin edilip sabitlenir (`weight_warmup_samples`). Bu örnekler atılmaz; normal eğitimde de kullanılır. Örnek sınırı 256'dan küçükse mevcut örnekler kullanılır. Bu politika, tüm seçilmiş veriden ağırlık hesaplayan v1 ile sayısal olarak aynı değildir; küçük başlangıç örneklemi sınıf dağılımını kusursuz temsil etmeyebilir.

İlk N, kaynakların deterministik karışımından gelen ilk N geçerli eğitim örneğidir. Sınırlı shuffle tamponu bunların sırasını değiştirir; bütün corpus üzerinde küresel rastgele örnekleme veya tam karıştırma yapmaz. Bu kohort epoch'lar arasında aynı kalır.

V2, kaynak gruplarının sabit hash'iyle yaklaşık **%90 eğitim / %10 test** ayırır. Aynı kaynağın cevapları bölümler arasında dağılmaz. Bu, ana projenin önceden hesaplanmış kesin satır sayılı bölümüyle aynı değildir; 190.523/21.169 sayıları v2 için varsayılmamalıdır. Farklı veri setlerinde yinelenen soruların tümünü küresel olarak ayıklayan bir ön tarama yapılmaz. Değerlendirme sırasında, checkpoint'e kadar eğitimde gerçekten görülmüş soruların normalize hash'leriyle eşleşen test kayıtları ayrıca filtrelenir; elenen sayı rapora yazılır. Test sonuçları bu protokolle raporlanmalıdır.

## Ara kayıt ve devam

Ara kayıtlar varsayılan olarak her 250 optimizer adımında ve epoch sonunda alınır. Bir optimizer adımı varsayılan dört belgeyi kapsar; son küçük grupta doğru ölçek korunur. Ctrl+C / notebook kesmesi mümkün olduğunda güvenli optimizer sınırında kaydedilir. Checkpoint; encoder, başlıklar, tokenizer, optimizer, AMP scaler, RNG durumları ve akışın işlenen konumunu içerir. Son tamamlanmış kayıt `checkpoints/latest.json` ile seçilir; yarım kalan kayıt son sağlam kaydın üzerine geçirilmez.

Devam için aynı `RUN_NAME` / `--output-dir` ve `--resume auto` kullanın. Deterministik akış, kaydedilmiş konuma gelene kadar internetten yeniden okunabilir; önceki belgeler bu sırada yeniden eğitilmez. Yeni bir VM'de bu okuma ve modelin yüklenmesi zaman alabilir. Drive üzerinde büyük checkpoint yazmak eğitimi yavaşlatabilir; kayıt sıklığı hız ile kaybedilebilecek ilerleme arasında bir tercihtir.

V2 kendi kaydettiği checkpoint'lerden devam eder. Ana projede hâlen RAM'de duran, diske kaydedilmemiş v1 eğitimi bu klasöre yükleyerek kurtarılamaz; v2 mevcut çalışan süreci değiştirmez. `runs/` ve önbellekler yükleme paketine dahil edilmemelidir.

## Doğrulama

45 CPU testi geçti. Kesme/devam senaryolarında aynı ayarlarla kesintisiz eğitime karşı tüm model ağırlıkları birebir karşılaştırıldı. Küçük bir gerçek ModernBERT ile derleme çağrılarını engelleyerek forward/backward ve checkpoint'ten yeniden yükleme de test edildi. Otomatik derleme içeren Transformers 4.57.1 sürümünde ayrıca model ve eğitim/devam testleri çalıştırıldı (7 test geçti). Ayrıca üç kaynağın dört canlı akışından (PsiloQA, TokenHD matematik/kod, RAGTruth-TR) internet üzerinden örnekler okundu; küçük bir CPU encoder ile çevrimiçi eğitim, kesme, checkpoint'ten devam, test ve dört çıktılı kullanım birlikte çalıştırıldı. Notebook şeması ve kod hücreleri doğrulandı. Bu kontroller modelin tespit başarımı ölçümü veya gerçek bir Colab GPU oturumu denemesi değildir.

## `Python.h` / Triton derleme hatası

`triton/backends/nvidia/driver.c: fatal error: Python.h: No such file or directory` hatası, çalışma zamanının Triton'ın C yardımcı modülünü derleyemediğini gösterir. Bu mesaj tek başına GPU'nun kullanılamadığını veya Python 3.14'ün desteklenmediğini göstermez. Güncel v2 yukarıdaki SDPA politikasını kullanarak ModernBERT'in bu derleme yolunu devre dışı bırakır; `pip install triton` eksik Python geliştirme başlıklarını kurmaz.

Eski bir v2 yüklemesini güncellerken `halludet/` kodunu değiştirin ve notebook kernel'ını yeniden başlatın; `runs/` ve `cache/` klasörlerini koruyun. Aynı ayarlar ve çıktı klasörüyle `--resume auto` kullanın. Sadece tamamlanmış checkpoint'ler kurtarılabilir. Sistemin kendi Python geliştirme başlıklarını değiştirmek veya CPU'ya geçmek bu düzeltme için gerekmez.
