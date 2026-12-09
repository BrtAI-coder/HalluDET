# Token düzeyinde halüsinasyon skoru

Ana cevaptaki her üretilen içerik tokenı artık `token_scores` içinde ayrı bir `hallucination_score` alır. Aralık **0.0–1.0**: 1.0 en yüksek halüsinasyon şüphesidir. Bir skorun 1.0 olması olgusal olarak %100 yanlışlığın kanıtı değildir. Etiketli veriyle eğitilip bağımsız veride kalibre edilmiş skorlar olasılık **tahmini** olarak yorumlanabilir.

Örnek çıktı (temsili sayılar):

```json
{
  "token_scores": [
    {"index": 0, "token_id": 123, "token": "▁An", "text": " An", "hallucination_score": 0.12, "method": "token_linear_probe", "score_kind": "heldout_calibrated_estimate", "feature_group_coverage": 1.0},
    {"index": 1, "token_id": 456, "token": "kara", "text": "kara", "hallucination_score": 0.84, "method": "token_linear_probe", "score_kind": "heldout_calibrated_estimate", "feature_group_coverage": 1.0}
  ]
}
```

Cevabın genel skoru korunur; token skorlarının ortalaması/maksimumu genel cevap olasılığı yerine kullanılmaz. Prompt ve EOS/PAD bitiş tokenları içerik skorlarına dahil değildir. Token bir sözcüğün parçası olabilir. Özellikle Unicode byte tokenlarında tek tokenın `text` alanı eksik karakter gösterebilir; etiketleme için `index` ve `token_id` esastır. Metni tekrar tokenize ederek indeksleri değiştirmeyin.

## Kullanım

Mevcut U modu artık token skorlarını da verir:

```powershell
python llm_hall_v1.py --mode U --scoring F --model LiquidAI/LFM2.5-230M
```

Token modeli olmadan `uncalibrated_suspicion` türünde heuristik skor hesaplanır. Bu değer token olasılığı, normalize entropy ve margin sinyallerinin belirsizlik dönüşümlerinin ortalamasıdır; etiketli veriden öğrenilmiş değildir.

Eğitimden sonra:

```powershell
python llm_hall_v1.py --mode U --scoring C --model LiquidAI/LFM2.5-230M --calibrator artifacts/calibrator.json --token-calibrator artifacts/token_calibrator.json
```

`--scoring F` ile de eğitilmiş token modeli kullanılabilir; cevap ve token yöntemleri bağımsızdır. `--token-calibrator` açık verilirse eksik/bozuk dosyada hata oluşur. Açık yol verilmezse çalışma klasöründeki `token_calibrator.json` varsa yüklenir; yoksa heuristik kullanılır.

Çıktı türleri:

| `score_kind` | Anlamı |
|---|---|
| `uncalibrated_suspicion` | Öğrenilmemiş belirsizlik heuristiği |
| `uncalibrated_learned_estimate` | Etiketlerden öğrenilmiş probe; ayrı kalibrasyon yapılmadı |
| `heldout_calibrated_estimate` | Ayrı soru gruplarında Platt kalibrasyonu uygulandı; kaliteyi `validation` metrikleriyle değerlendirin |

Bu uygulama skorları cevap üretildikten sonraki mevcut değerlendirme forward'ında hesaplar. Canlı token stream arayüzü eklenmemiştir. Hidden vektörü tokenın kendi konumundan alınır; sonraki tokenı tahmin eden logit ise bir önceki konumdan alınır. Bu iki indeks bilinçli olarak farklıdır.

## Veri toplama ve etiketleme

U modu, `token_signals_v1.jsonl` dosyasına her cevap için tek JSON satırı ekler. Kayıt; model/revision, çözülmüş hidden katman indeksi, her tokenın ham özellikleri, varsa hidden vektörü ve skorlarını içerir. `--output-dir artifacts` kayıt klasörünü seçer. `--no-token-log` bu dosyaya yazmayı kapatır. Hidden vektörleri büyük olabilir; `--no-hidden-states` ile yalnız skaler sinyaller toplanabilir.

Kayıtlar başlangıçta **etiketsizdir**. Eğitim için dosyanın bir kopyasında iki yöntemden birini kullanın:

1. Her token kaydındaki `label` alanını `0` (doğru/desteklenmiş), `1` (halüsinasyon) veya `null` (bilinmiyor/etiketlenmedi) yapın.
2. `entity_spans` alanına token aralıkları ekleyin. Örneğin `{"start": 3, "end": 6, "label": 1}` token 3, 4 ve 5'i kapsar; `end` dahil değildir.

Aralıklar çakışamaz; token ve span etiketleri çelişemez. `null` ve `-100` loss dışında kalır. Span dışındaki tokenlar varsayılan olarak negatif kabul edilmez. Yalnız tüm cevabın eksiksiz etiketlendiğini biliyorsanız `annotations_complete: true` ile kalan tokenların 0 sayılmasını seçin. Eski cevap düzeyi `label` sütunu hiçbir zaman bütün tokenlara kopyalanmaz.

JSONL örneği tek satıra yazılmalıdır; okunabilir gösterimi:

```json
{
  "question": "Örnek soru",
  "answer": "Örnek cevap",
  "model": "model-kimliği",
  "model_revision": "checkpoint-commit",
  "token_hidden_layer": 12,
  "annotations_complete": false,
  "token_records": [
    {"index": 0, "token_id": 123, "token": "Örnek", "text": "Örnek", "features": {"nll": 0.4, "entropy_normalized": 0.2, "selected_probability": 0.67, "margin": 0.5}, "hidden_state": null, "label": null}
  ],
  "entity_spans": [{"start": 0, "end": 1, "label": 0}]
}
```

Tek sınıflı bu örnek tek başına eğitim için yeterli değildir. JSONL yanında `token_records` ve `entity_spans` sütunları JSON içeren CSV de desteklenir. Tokenlar sıralı ve kesintisiz indekslenmelidir. Sadece genel cevap etiketi olan eski CSV token probe eğitmek için yeterli değildir.

## Eğitim

Token modeli:

```powershell
python llm_hall_v1.py --mode T --train-target token --train-csv token_labels.jsonl --token-calibrator artifacts/token_calibrator.json --token-epochs 250
```

Cevap ve token modellerini birlikte, kendi etiketli verileriyle eğitmek için:

```powershell
python llm_hall_v1.py --mode T --train-target both --train-csv answer_labels.csv --token-train-data token_labels.jsonl --calibrator artifacts/calibrator.json --token-calibrator artifacts/token_calibrator.json --output-dir artifacts
```

Varsayılan `--train-target both` iki modeli eğitir; `--train-target answer` eski cevap-only davranışını korur. `--epochs` cevap modelini, `--token-epochs` token modelini kontrol eder.

- `--token-feature-mode hybrid`: token skaler sinyalleri + mevcut ham token hidden-state vektörleri.
- `--token-feature-mode hidden`: yalnız hidden vektöründen doğrusal probe.
- `--token-feature-mode signals`: yalnız skaler token sinyalleri.
- `--token-loss bce`: token BCE + L2.
- `--token-loss bce_span`: token BCE + kademeli span-max BCE + L2; span yoksa BCE.
- `--token-span-weight 0.8`: son epoch'taki span loss ağırlığı; 0–1 aralığında.
- `--token-entity-weight 10`: span içindeki tokenların token-BCE ağırlığı.
- Veri toplamada `--token-hidden-layer 12`: `outputs.hidden_states[12]`. `0` embedding çıktısı, `-1` son katman. Logda çözülmüş, negatif olmayan indeks saklanır. Eğitilmiş model kullanılırken model dosyasındaki katman seçilir.

Tokenların farklı modellerden alınmış ham hidden vektörleri karıştırılmaz. Boyut, model, bilinen revision ve katman eşleşmelidir. `unknown` revision kabul edilir ama checkpoint özdeşliği doğrulanamaz. Hybrid model eksik hidden bloğunu maske ile işleyebilir; hidden-only modelde gerekli hidden verisi yoksa sahte skor üretmek yerine hata verilir.

## Eğitim mekaniği ve kaynak projeden alınan katkı

[Obeso ve arkadaşlarının çalışmasındaki](https://arxiv.org/html/2509.03531v2) doğrusal hidden-state probe ve token BCE ile span-max loss'u harmanlama yaklaşımı bağımsız olarak uygulandı. Span-max bileşeni pozitif aralığın en az bir tokenında yüksek skor arar; negatif aralıkta en yüksek skoru düşürür. Span ağırlığı eğitim boyunca sıfırdan seçilen son değere yükselir. Böylece uzun etiketli ifadelerde hata taşıyan tokena odaklanma hedeflenir. Kaynak çalışmanın LoRA ve KL/LM düzenlileştirmesi eklenmedi: burada temel LLM dondurulmuş durumda ve yalnız probe eğitiliyor. Bu, makalenin sonuçlarının yeniden üretildiği anlamına gelmez.

Bizim uyarlamamızda iki loss bileşeni ayrı ayrı normalize edilir; etiketsiz arka plan loss'a katılmaz. Hidden vektörü rastgele projeksiyonla daraltılmadan kullanılır. Skaler sinyallerle birleşim, availability maskeleri, L2 ve ayrı Platt kalibrasyonu bu projenin uyarlamalarıdır.

Tokenlar aynı sorunun diğer tokenlarından ayrılıp farklı veri bölmelerine dağıtılmaz. Varsayılan olarak soru grupları yaklaşık %15 doğrulamaya, kalan grupların yaklaşık %15'i olasılık kalibrasyonuna ayrılır; küçük/gruplu veride gerçek oran değişebilir. İki sınıflı ayrım mümkün değilse ilgili aşama atlanır ve model metadata'sında görünür. Standardizasyon ve probe yalnız eğitim bölümünden öğrenilir. Platt kalibrasyonu sadece kendi bölümünü kullanır. Son doğrulama bölümü iki aşamada da eğitime girmez. Kalibrasyondan sonra tüm veriyle tekrar eğitim yapılmaz.

Token loss mini-batch'leri cevapları bölmeden oluşturulur. Özellik eksiltme sırasında tüm hidden koordinatları tek blok olarak maskelenir. Token ve span AUC, Brier skoru, log loss, precision/recall/F1, confusion matrix ve kalibrasyon öncesi/sonrası metrikler kaydedilir. Anotasyonlar tokenlara span etiketi taşıdığından bu skorlar etiketleme politikasını öğrenir; bağımsız olgusal doğrulama yerine geçmez.

## Yazılım doğrulaması

```powershell
python -m pytest -q
```

Projede hazır sentetik veya gerçek eğitim veri seti bulunmaz. Yazılım testleri ihtiyaç duydukları sentetik kayıtları geçici klasörlerde oluşturur. Bunlar gerçek tespit başarısının ölçümü değildir. Gerçek başarı artışı ölçmek için aynı hedef modelden toplanmış, güvenilir token/span etiketleri ve bağımsız test verisi gerekir.

Testler token/hidden indeks hizalaması, loss gradyanları, etiket maskeleri, soru grubu ayrımı, kayıt/yükleme, üç özellik modu, model/revision/layer uyumu ve gerçek küçük Transformers modeliyle probe kullanımını kapsar. CUDA, büyük model bellek kullanımı ve gerçek LiquidAI modelinin tespit başarısı ölçülmedi. JSONL ve özellik matrisleri eğitimde belleğe alınır; büyük veri kümelerinde RAM kapasitesine dikkat edilmelidir.

## Dinamik sinyaller ve hidden-state birlikte kullanımı

Token calibrator artık sekiz yerleşik sinyalle sınırlı değildir. `token_records[i].features` içindeki sonlu sayısal sinyaller yalnız eğitim bölmesinden otomatik keşfedilir; her token farklı sayıda sinyal taşıyabilir. Eksik/`null` değerler availability maskesiyle ayrılır. `hybrid` modunda bu dinamik sinyaller tokenın kendi hidden-state vektörüyle aynı modelde kullanılır. `--train-target token` veya `both` ile token/span etiketli eğitim verisi sağlanmalıdır; yalnız cevap calibrator'ını eğitmek bunun yerine geçmez.

U modu mevcut sayısal cevap sinyallerini her tokena `context:` önekiyle ekler (örneğin `context:NLL_avg`, `context:self_similarity`). Tokenın kendi `nll` değeri ile tüm cevabın `context:NLL_avg` değeri ayrı özelliklerdir. Liste biçimli metadata sinyal sayılmaz. Bu bağlam sinyalleri tamamlanan cevaptan hesaplandığından bu akış canlı streaming iddiası taşımaz.

Harici veride ortak cevap sinyalleri `context_features` nesnesiyle, tokena özgü sinyaller her tokenın `features` nesnesiyle verilebilir. Python kullanımında `answer_with_signals(..., token_feature_provider=callback)` ile ek sinyal üreticisi bağlanabilir. Callback `(prompt, answer, token_records, signals)` alır ve token sayısıyla hizalı özellik sözlükleri listesi döndürür. Mevcut sinyaller farklı değerlerle ezilemez. Etiket/tahmin/kimlik alanları özellik olarak reddedilir; bilinmeyen bir sayısal alanın dolaylı etiket sızıntısı içerip içermediğini veri hazırlarken ayrıca denetlemek gerekir.

Öğrenilmiş özellik isimleri model dosyasında sabitlenir. Kullanımda bunların farklı alt kümeleri eksik olabilir; tamamen yeni bir sinyalin katsayısını öğrenmek için yeniden eğitim gerekir. Harici özel sinyaller kullanımda aynı tanım ve ölçekte sağlanmalıdır; kod bunları kendiliğinden üretemez. Eski token model dosyaları yüklenebilir; yeni özelliklerden yararlanmak için güncel loglarla yeniden eğitim yapılmalıdır.

Yeterli veri tek başına yüksek doğruluğu garanti etmez. Etiketlerin doğruluğu, hedef model/alanla uyum, sınıf dengesi ve özelliklerin ayırt ediciliği önemlidir. Gerçek başarının ve olasılık kalitesinin doğrulanması bağımsız token/span etiketli test verisi gerektirir; sentetik yazılım testleri gerçek tespit başarısının ölçümü değildir.


Birlikte eğitim için hazır ayarlar ve veri seti rehberi [DATASETS.md](DATASETS.md) dosyasındadır. Çıktıda `answer_hallucination_score` genel cevap skorudur; `token_scores` bunun yanında bağımsız olarak korunur.
