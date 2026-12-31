# PsiloQA: tam veriyle cevap skoru eğitimi ve test

Kaynak: [s-nlp/PsiloQA](https://huggingface.co/datasets/s-nlp/PsiloQA), sürüm `375c3321b8331a689d664f77eb2753c6cdb17159`, CC BY 4.0. Çalışma: [Rykov ve arkadaşları, When Models Lie, We Learn](https://arxiv.org/abs/2510.04849).

## Veri ve ayrım

Özgün 63.792 train, 3.355 validation ve 2.897 test kaydının tamamı korunur: toplam **70.044**. Kullanıcının istediği yeni %90/%10 protokolüyle **63.040 eğitim**, **7.004 test** örneği oluşturuldu. Bu, makaledeki resmî benchmark ayrımı değildir. Özgün bölüm bilgisi her kaydın `source_split` alanında ve asıl parquet dosyalarında korunur.

Dosyalar:

- `data/raw/psiloqa/original/`: indirilen üç özgün parquet dosyası.
- `data/raw/psiloqa/train.csv`: deterministik olarak karıştırılmış eğitim bölümü.
- `data/raw/psiloqa/test.csv`: ayrılmış test bölümü.
- `data/raw/psiloqa/split_report.json`: dil/sınıf sayıları, veri sürümü ve kaynak dosya SHA-256 değerleri.

Sabit tohum 2026'dır. Aynı Wikipedia kaynağı veya normalize edilmiş aynı soruya bağlı kayıtlar tek grupta kalır. Dil başına test kotası yaklaşık %10'dur; toplam test sayısı tam 7.004'tür. Aynı kotayı sağlayan grup seçimleri arasında sınıf oranına yakın olan seçilir. Veri çoğaltılmaz, sınıflar yeniden dengelenmez. Eğitimde 7.023 doğru ve 56.017 halüsinasyonlu; testte 780 doğru ve 6.224 halüsinasyonlu cevap vardır.

14 dilin tamamı iki bölümde de bulunur. Türkçe yoktur. Veri Wikipedia tabanlı QA ile sınırlıdır; anotasyonlar GPT-4o ile oluşturulmuştur.

`question` özgün soru, `answer` özgün `llm_answer` alanıdır. Geçerli anotasyon listesi boşsa genel `label=0`, bir veya daha çok hata aralığı varsa `label=1` olur. `char_spans` gelecekteki token/span kullanımları için korunur; hazır konfigürasyon yalnız genel cevap modelini eğitir.

Model girdisi yalnız sorudur. PsiloQA cevapları kaynak bağlamı verilmeden üretildiği için `wiki_passage` ve `golden_answer` sinyal çıkarma prompt'una eklenmez. Bu referanslar asıl parquet dosyalarında kalır. Etiketler, hata aralıkları ve referans cevaplar sayısal model özelliği yapılmaz.

## Kurulum ve yeniden hazırlama

```powershell
python -m pip install -r requirements-data.txt
python prepare_psiloqa.py
```

Veri bu çalışma alanına zaten indirilmiştir. Yeniden hazırlama komutu mevcut özgün dosyaları kullanır, aynı sürüm/tohumla aynı ayrımı oluşturur ve CSV'leri yeniden yazar. İlk çalıştırmada indirir; eğitim sırasında dış etiketleme API'si gerekmez.

## Eğitim

```powershell
# Tam eğitim bölümü
python llm_hall_v1.py --config configs/psiloqa.json

# Yalnız ilk 1000 geçerli etiketli eğitim örneği
python llm_hall_v1.py --config configs/psiloqa.json --max-train-samples 1000
```

`--max-train-samples N` sıfırdan büyük olmalıdır. Sınır verilmezse 63.040 kaydın tamamı kullanılır. Seçim veri dosyasındaki sıraya göredir; dosya tüm diller/modeller karıştırılarak hazırlanmıştır, ancak küçük N değerleri her dilin veya iki sınıfın varlığını garanti etmez. İki sınıf yoksa eğitim açıklayıcı hatayla durur. Sınır, özellik keşfinden, standardizasyondan, iç doğrulamadan ve LLM forward'ından önce uygulanır; test verisine uygulanmaz. Token eğitiminde kullanılırsa ilk N token-etiketli cevap dizisi seçilir.

`--epochs` ile sınıflandırıcı epoch sayısı değiştirilebilir. Örneğin hızlı akış denemesi için `--max-train-samples 100 --epochs 10` kullanın. Aynı calibrator yoluyla çalıştırmak önceki modeli günceller; ayrı bir deney için `--calibrator` ve `--output-dir` verin.

Hazır ayarda `extract_signals=true` vardır. İlk geçişte sabit cevap üzerinde forward ile 20 skaler model sinyali, üç metin ölçümü ve iki tekrar ölçümü çıkarılır; bunlardan grup skorları hesaplanır. LLM ağırlıkları sabittir; yeni cevap üretilmez. Hidden-state başlangıçta kapalıdır. Uzun cevaplarda KV cache ile parçalı forward uygulanarak tüm cevap ve önceki bağlam korunur; büyük vocab logit tensörlerinin aynı anda bellekte tutulması önlenir.

Sinyaller `artifacts/psiloqa/signals/answer_signals.sqlite3` dosyasında saklanır. Model/checkpoint, prompt, cevap ve özellik üretim ayarları önbellek anahtarına dahildir. Aynı örnekleri yeniden işlerken hesaplama tekrarlanmaz. İlerleme 25 kayıtta bir kaydedilir; kesilen çalıştırmada en son kaydedilmemiş küçük bölüm yeniden hesaplanır. Daha büyük N ile tekrar çalıştırmak mevcut sinyalleri kullanıp yalnız yeni kayıtları hesaplar.

Çıktılar `artifacts/psiloqa/calibrator.json`, `signal_report.csv` ve `train_features.csv` olur. İç doğrulama yalnız seçilmiş eğitim bölümünden ayrılır; son cevap modeli seçilmiş eğitim kayıtlarının tamamıyla yeniden öğrenilir. Ayrılmış test kümesi bu işlemlere girmez. Tam eğitim başlangıçta yapılmış sayılmaz; komut çalıştırıldığında sinyal çıkarma ve eğitim başlar. CPU ile tam veri işlemek uzun sürebilir.

## Test modu

```powershell
# İki yöntemi aynı 7.004 test cevabında değerlendir
python llm_hall_v1.py --config configs/psiloqa.json --mode E

# Yalnız eğitilmiş sınıflandırıcı
python llm_hall_v1.py --config configs/psiloqa.json --mode E --eval-scoring C

# Model eğitmeden yalnız formülü değerlendir
python llm_hall_v1.py --config configs/psiloqa.json --mode E --eval-scoring F

# Yalnız ilk 100 test kaydında hızlı kontrol
python llm_hall_v1.py --config configs/psiloqa.json --mode E --max-test-samples 100
```

E modu hazır cevaplardan sinyal çıkarır; cevap üretmez, ağırlıkları veya standardizasyonu güncellemez. Test sinyalleri eğitim sinyalleriyle aynı önbelleğe ayrı anahtarlarla yazılır. Yeni calibrator'larda kayıtlı soru/kaynak kimlikleriyle örtüşme denetlenir; eğitimle örtüşen test kayıtları varsa değerlendirme reddedilir. T moduna birleşik CSV verilirse yalnız `split=train`, E moduna verilirse yalnız `split=test` kayıtları seçilir.

Varsayılan karar eşiği 0.5'tir; `--threshold` ile değiştirilebilir. Eşik test sonuçlarına bakılarak optimize edilmemelidir. Genel başarı skoru **100 × Macro-F1** olarak açıkça adlandırılır; ortalama halüsinasyon riskiyle karıştırılmaz. Pozitif sınıf halüsinasyondur. Rapor ayrıca accuracy, balanced accuracy, pozitif sınıf precision/recall/F1, ROC-AUC, Brier skoru, log loss, confusion matrix, çoğunluk sınıfı accuracy tabanı ve dil başına sonuçları içerir. Tek sınıflı bir alt grupta AUC hesaplanamaz ve `null` olur.

Rapor `artifacts/psiloqa/evaluation.json` dosyasına yazılır. `--evaluation-report` ile ayrı rapor yolu seçilebilir. C/both için önce calibrator eğitilmiş olmalıdır; yoksa açık hata verilir. Deneme veya sınırlı test sonuçları tam veri başarısı sayılmaz.

Formül karşılaştırması mevcut sabit-cevap forward sinyallerini kullanır. Alternatif cevap tutarlılığı, MC dropout ve öz değerlendirme bu veri akışında hesaplanmaz; bunların eklendiği canlı kullanımın tamamının test edildiği iddia edilmez. Eğitilmiş sınıflandırıcı canlı kullanımda da eğitimde öğrendiği sinyal alt kümesinden skorlanır; ek canlı sinyaller türetilmiş grup tanımlarını değiştirmez.

## Etkileşimli kullanım

```powershell
python llm_hall_v1.py --config configs/psiloqa.json --mode U --no-token-log
```

Bu mod soruya yeni cevap üretir ve genel skoru verir. Kullanımda hedef model/checkpoint eğitimdekiyle eşleşmelidir. Hazır model ayarı `LiquidAI/LFM2.5-230M` ve sabit commit'idir; başka hedef model seçerseniz sinyalleri o modelle yeniden çıkarın ve yeniden eğitin. PsiloQA farklı modellerin hazır cevaplarını içerdiğinden, kendi hedef modelinizin gerçek cevaplarındaki başarı ayrıca ölçülmelidir.
