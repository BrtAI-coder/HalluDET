# HalluDET-RAG kaynakları ve çalışma anında eğitim

NLI-TR, MultiNLI-TR ve SNLI-TR hariç seçilen **16 kaynağın tamamı için uzak okuma ve dönüştürme adaptörleri bağlıdır**. `configs/rag_sources.json` aktif manifesttir. `--check-config` adaptör/uzak giriş uyumunu ağ isteği yapmadan denetler; gerçek bağlantı ve satır doğrulaması çalışma sırasında yapılır.

```json
{
  "first_n": null,
  "streaming": true,
  "persist_dataset": false,
  "test_fraction": 0.05,
  "validation_fraction": 0.05
}
```

Sabit toplam sayı veya kaynak kotası yoktur. Kaynaklar yalnız komut çalışınca uzaktan okunur; kaynak metinleri, tekilleştirme ve özellikler RAM'de tutulur. Varsayılan olarak korpus/özellik dosyası yazılmaz. Model ağırlıkları, model önbelleği ve sayısal raporlar ayrı çıktılardır. Sınırsız çalışmada RAM kullanımı veriyle büyür.

## Kaynakların eğitimdeki rolleri

Bütün kaynakları okumak, bütün kayıtları insan etiketli üç sınıflı altın veri saymak anlamına gelmez. Adaptörler özgün etiketi ve kaynak kökenini korur; eğitim sinyalinin türü ayrıca raporlanır.

| Kaynak | Uygulanan rol |
|---|---|
| [Atıf](https://huggingface.co/datasets/furkanbekmezci/atif-turkish-attribution-data) | Türkçe iddia–kanıt ve açık atom etiketleri; sentetik/silver köken korunur. |
| [RAGTruth-TR](https://huggingface.co/datasets/newmindai/RAGTruth-TR) | Türkçe RAG kaynakları ve spanlar; desteklenmeyen iddialarda kısmi sınıf hedefi kullanılır. |
| [FCTR](https://github.com/firatcekinel/FCTR) | Özgün dünya-doğruluğu hükmü metadata'da kalır; kanıtın bilerek saklandığı işaretli `unknown` alıştırmaları, ağırlık 0,2. |
| [FACTurk](https://huggingface.co/datasets/ealtuncu/FACTurk) | Rapor/iddia grupları korunur; özgün hükümden çelişki etiketi uydurulmaz, işaretli kanıtsız belirsizlik alıştırmaları kullanılır. |
| [TR-FactBench](https://github.com/EngindalgaMaku/tr-factbench) | Türkçe finans/hukuk/tıp bağlamları; açık ilişkiler ve kısmi hedefler, özgün silver/audit bilgisiyle korunur. |
| [X-Fact](https://huggingface.co/datasets/utahnlp/x-fact) | Türkçe dahil çok dilli iddialar; özgün hüküm saklanır, düşük ağırlıklı kanıt-saklama/belirsizlik görevi olarak kullanılır. |
| [FEVER](https://fever.ai/dataset/fever.html) | İddia ve ilgili kaynak kanıtlarıyla üç sınıflı doğrulama; kaynak sürümü ve soy bilgisi korunur. |
| [VitaminC](https://huggingface.co/datasets/tals/vitaminc) | Üç sınıflı karşılaştırmalı kanıt çiftleri; aynı vaka/revizyon ailesi birlikte tutulur. |
| [FEVEROUS](https://fever.ai/dataset/feverous.html) | Metin/tablo kanıtları; hücre, başlık ve birlikte gerekli kanıt bağlamı korunur. |
| [RAGBench](https://huggingface.co/datasets/galileo-ai/ragbench) | Destekli cümleler açık hedef; yalnız desteklenmeme anotasyonu bulunanlar `{contradiction, unknown}` kısmi hedefi taşır. |
| [HealthVer](https://github.com/sarrouti/HealthVer) | İnsan etiketli destek/çürütme/nötr sağlık kanıt çiftleri. |
| [SciFact](https://github.com/allenai/scifact) | Bilimsel iddialar, abstract ve kanıt cümleleri. |
| [AVeriTeC](https://fever.ai/dataset/averitec.html) | Kaynak URL'li web kanıtları; özgün çatışma/yetersizlik alt türleri korunur. |
| [Climate-FEVER](https://github.com/tdiggelm/climate-fever-dataset) | İklim kanıt ilişkileri; resmî test kökeni korunur, eğitimde kullanılmaz. |
| [HalluVerse-M3](https://huggingface.co/datasets/sabdalja/HalluVerse-M3) | Türkçe/İngilizce/Arapça/Hintçe referans ve kontrollü hata örnekleri; özgün hata türleri kaybolmaz. |
| [Regulation Retrieval](https://huggingface.co/datasets/newmindai/regulation-retrieval) | Türkçe hukuk/vergi belge havuzu: `task_role=evidence_pool`, `training_weight=0`. Belge ilişkisi doğruluk etiketi sayılmaz. |

Doğrudan tek sınıflı örneklerde `allowed_labels` yalnız o sınıfı içerir. İkili “desteklenmiyor” anotasyonu çelişki ile yetersiz bilgiyi ayırmıyorsa `allowed_labels=["contradiction", "unknown"]` korunur. Eğitim bu kümenin toplam olasılığının negatif logunu kullanır; eksik alt türü tahmin edip altın etiketmiş gibi yazmaz. FCTR/FACTurk/X-Fact kaynaklı kanıt-saklama örnekleri `constructed_abstention` olarak işaretlenir ve 0,2 ağırlık taşır. Mevzuat havuzunun sıfır ağırlıklı kayıtları MLP loss veya doğruluk metriğine girmez.

## Çalıştırma

```powershell
python -m rag.prepare --config configs/rag_sources.json --check-config
python -m rag.prepare --config configs/rag_sources.json
python -m rag.prepare --config configs/rag_sources.json --first-n 1000
python -m rag.train_remote --config configs/rag_sources.json --halludet-checkpoint bertug1911/HalluDET --output artifacts/rag/evidence_mlp.pt
```

`--first-n` verilmezse adet sınırı yoktur. Verildiğinde dönüşüm/tekilleştirmeden geçen birleştirilmiş akıştaki ilk N kaydı sınırlar; kaynak başına kota veya bütün korpusun rastgele örneklemi değildir. Eğitim komutuna da aynı seçenek eklenebilir. Gerçek ağ kesintileri, bozuk kayıtlar veya doğrulanamayan kanıtlar raporlanır; kaynaklar sessizce başka veriyle değiştirilmez.

Yalnız özellikle korpus dışa aktarımı istendiğinde `--export-dataset --output-dir artifacts/rag/export` kullanılır. Bu seçenek olmadan ham veri, kanıt metinleri, adaylar ve özellik JSONL'leri diske yazılmaz. Model sağlayıcılarının ağırlık/metadata önbellekleri korpus kopyası değildir.

## Kesin %5 test ve değerlendirme

Hedef ayrım **%90 eğitim / %5 validation / tam %5 test**tir. Aynı iddia, çeviri, cevap varyantı ve ilişkili belge aileleri bağlı gruplar halinde tutulur. Bütün girdiler bu oranla sığıyorsa tamamı kullanılır. Sığmıyorsa sistem, grupları bölmeden kesin %5 testi sağlayan **en büyük uygulanabilir, 20'nin katı kohortu** seçer. Bu bir sabit örnek kotası değildir. Kohort dışında tutulan gruplar, fazla resmî test grupları ve eğitimle ilişkili heldout'lar dış değerlendirme olarak sayılır; `dataset_cohort_normalization` ve kaynak/bölüm raporunda giriş, tutulan ve dışarı ayrılan sayılar gösterilir. Hiç geçerli ayrım yoksa açık hata verilir.

Validation en iyi epoch'u seçer. Eğitim tamamlandığında `train_remote` kaydedilen modeli yeniden yükleyip ayrılmış %5 testi değerlendirir ve aynı `.report.json` dosyasına sonucu ekler. Test örnekleri optimizer'a veya epoch seçimine girmez. Üç sınıflı accuracy/Macro-F1/confusion matrix yalnız tek sınıflı, pozitif ağırlıklı hedeflerde hesaplanır; kısmi hedefler için izin verilen küme doğruluğu ve marginal loss ayrıca raporlanır. Sıfır ağırlıklı hukuk havuzu değerlendirme başarımını şişirmez.

## Canlı web kullanımı

```powershell
python -m rag verify --search duckduckgo --question "Sorunuz" --answer "Denetlenecek mevcut cevap." --halludet-checkpoint bertug1911/HalluDET --calibrator artifacts/rag/evidence_mlp.pt --output artifacts/rag/web.json
```

DuckDuckGo anahtar gerektirmez; sağlayıcının hız sınırı veya bot kontrolü çalışma sırasında hata olarak bildirilebilir. Brave için `BRAVE_SEARCH_API_KEY`, SearXNG için `--searxng-url` kullanılır. Varsayılan `snapshot` yalnız verilen kanıtları işler. V2 özellik sözleşmesinde aynı HalluDET/NLI/retriever ağırlıklarıyla snapshot'tan canlı sağlayıcıya geçiş yazılım açısından uyumludur; sonuçta `calibrator_compatibility.distribution_shift=true` ve ampirik doğrulama gereksinimi görünür. Farklı model/özellik sözleşmesi sessizce kabul edilmez.

MLP son karar birleştirmeyi öğrenir; sorgu üretimi, arama ve sayfa okuma ayrı bileşenlerdir. Gerçek küçük kaynak okuma/dönüşüm, web arama/okuma ve hazır NLI kontrolleri çalıştırılmıştır. Bunlar tam korpus üzerinde üretim MLP eğitimi veya genel doğruluk garantisi değildir. Kural tabanlı iddia çıkarımı, zaman, sayı/birim, kaynak güveni ve çok parçalı kanıt başarımı ayrı ölçülmelidir. Kaynak lisansları, sentetiklik ve özgün anotasyon türü korunur; özellikle CC BY-NC ve yayıncı bağlamı koşulları kaybolmaz.
