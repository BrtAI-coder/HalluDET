# HalluDET-RAG için veri seti

Eski `question, answer, label` kaydı yeni sistemin tamamını eğitmek için yeterli değildir. Yeni biriminiz **cevap → iddia → tarihli kanıt → üç sınıflı karar** olmalı. Cevabın hangi bölümünün denetlendiği ve kararın hangi belgeye dayandığı kaybolmamalıdır. Mevcut encoder veri setini silmeyin; yeni kanıt denetimi görevini ayrı sürümlü bir kayıt sözleşmesiyle ekleyin. Güncel seçimde kaynaklar çalışma anında akıtılır; bu kayıtların yerel JSONL olarak yazılması varsayılan değildir.

Bu rehber uygulanan kayıt ve eğitim sözleşmesidir; kaynak adaptörlerinin çalışması veya örnek çeşitleri tek başına ölçülmüş performans kazancı anlamına gelmez. Seçilen 16 kaynağın okuma/dönüşüm yolları bağlıdır; kaynakların eğitim rolleri aynı değildir. `data/rag/examples.jsonl` içindeki sekiz Türkçe kayıt, dokuz iddia ve tüm `.example` adresleri **sentetik biçim örnekleridir**. Gerçek kanıt değildir ve model başarımı ölçmek veya üretim modeli eğitmek için kullanılmamalıdır.

## Etiket anlamı

Soru içermeyen iddia–kanıt kaynaklarında `question=""` geçerlidir. Bu kayıtlarda soru-cevap gerektiren eski HalluDET başlıkları çağrılmaz; beş skor sıfırla doldurulur ve `halludet_present=0` maskesi eklenir. Sıfırlar destek etiketi veya gerçek model tahmini değildir. NLI/kanıt özellikleri kullanılmaya devam eder; gerçek soru bulunan örneklerde eski beş skor ve `halludet_present=1` korunur. Eksik soru yerine sentetik bir soru eklenmez.

| Etiket | Verilen kanıtlara göre anlamı | Yapılmaması gereken dönüşüm |
|---|---|---|
| `support` | İddianın tamamını destekleyen yeterli kanıt var. | Yalnız aynı kelimelerin geçmesini destek saymayın. |
| `contradiction` | İddia ile açıkça çelişen yeterli kanıt var. | İlgisiz kaynak veya arama sonucunun yokluğunu çelişki saymayın. |
| `unknown` | Kanıt yetersiz, ilgisiz, eksik, tarihi belirsiz veya çözülemeyen biçimde çatışıyor. | `unknown` değerini eski ikili hedefte otomatik `1` ya da `0` yapmayın. |

Bu etiketler dünya hakkındaki mutlak doğruluğu değil, **saklanan kanıt havuzunun iddiayı nasıl değerlendirmeye izin verdiğini** anlatır. Gerçekte doğru bir iddia kanıtsızsa `unknown` olabilir. Bir yanlış iddiayı destekleyen güvenilmez belgeyi modelin bulması, iddiayı güvenilir biçimde doğruladığı anlamına gelmez. Anotatörler kaynak kimliği, güvenilirliği, zaman kapsamı ve bağımsızlığını ayrıca değerlendirmeli. Kaynak hatası ile iddia hatasının karışmasını engellemek için `metadata` içinde bu kararın gerekçesini saklayın.

## Tam etiket, kısmi hedef ve kanıt havuzu

Açık tek sınıflı ilişkiler `allowed_labels=[label]` ile kullanılır. Kaynak yalnız “desteklenmiyor” diyorsa çelişki ile yetersiz bilgiyi ayırt etmez: `allowed_labels=["contradiction", "unknown"]` korunur. Bu kayıtlarda şemadaki `label` izin verilen kümedeki temsili değerdir; tek bir altın karar gibi değerlendirilmez. MLP, izin verilen sınıfların toplam olasılığının negatif logunu, yani marginal NLL'yi öğrenir. Tek sınıflı durumda aynı hedef standart cross-entropy'ye indirgenir.

FCTR, FACTurk ve X-Fact özgün hükümleri dünya-doğruluğu etiketleridir. Adaptör bunları kanıta bağlı çelişki altın etiketi yapmaz. Özgün hüküm metadata'da kalır; kanıtın bilerek saklandığı alıştırma `label_quality=constructed_abstention`, `evidence_withheld=true`, `unknown` ve 0,2 eğitim ağırlığı taşır. Bu düşük ağırlıklı görev, bilgi yokken belirsiz kalmayı öğretir; editoryal hükmün sızmasını önler. İnsan etiketli NLI gold olarak raporlanmaz.

Regulation Retrieval belgeleri `task_role=evidence_pool`, `training_weight=0` ile korunur. Relevance=1 bir doğruluk hükmü değildir; bu kayıtlar MLP loss ve accuracy/F1 metriklerine girmez. Hazırlama raporu `supervision_counts`, `task_roles`, `partial_label_records` ve kaynak/bölüm sayılarını ayrı gösterir. Sentetik, çeviri, insan anotasyonu ve sonradan kurulan görevler metadata'da ayırt edilir.

## Kayıt biçimi ve isteğe bağlı JSONL dışa aktarımı

Çalışma anındaki kayıtlar aşağıdaki alanları taşır. Yalnız açık dışa aktarım istendiğinde UTF-8 JSONL kullanılır: her fiziksel satır tek bir JSON nesnesidir; iç metin satır sonları JSON içinde `\n` olarak saklanır. Aşağıdaki görünüm okunabilirlik için çok satırlıdır:

```json
{
  "schema_version": "halludet-rag-1",
  "id": "synthetic-tr-01",
  "group_id": "synthetic-topic-01",
  "split": "train",
  "language": "tr",
  "question": "Koru gözlemevi nerede?",
  "answer": "Koru gözlemevi Mavi Tepededir.",
  "claims": [
    {
      "id": "c1",
      "text": "Koru gözlemevi Mavi Tepededir.",
      "start": 0,
      "end": 30,
      "label": "support",
      "evidence_ids": ["e1"]
    }
  ],
  "evidence": [
    {
      "id": "e1",
      "url": "https://arsiv.example/belge-1",
      "title": "Sentetik belge 1",
      "text": "Koru gözlemevi Mavi Tepede kurulmuştur.",
      "published_at": "2026-11-01",
      "retrieved_at": "2026-12-06T19:00:00Z",
      "source_id": "synthetic-document-1"
    }
  ],
  "annotation_scope": "claims_only",
  "metadata": {"synthetic": true}
}
```

`start` dahil, `end` hariçtir. Bunlar değiştirilmemiş `answer` içindeki Python Unicode karakter konumlarıdır; byte veya tokenizer token indeksi değildir. Bu prototipte `claim.text == answer[start:end]` zorunludur. Bir cümleyi yeniden yazarak atomik iddia çıkarmak gerekirse, ileride `normalized_text` ile bir veya birden fazla kaynak aralığı ayrı alanlarda saklanmalıdır; yeniden yazılmış metne özgün karakter aralığı takmayın. Anotasyon işaretlerini cevaba eklemeyin.

| Alan | Gereklilik |
|---|---|
| `schema_version`, `id`, `group_id`, `split`, `language` | Sürüm ve kimlik; split yalnız `train`, `validation`, `calibration`, `test`. |
| `question`, `answer` | Özgün soru ve değiştirilmemiş cevap; soru boş olabilir. |
| `claims[]` | En az bir iddia; benzersiz id, tam metin aralığı, etiket ve `evidence_ids`; kısmi hedef varsa `allowed_labels`. |
| `evidence[]` | Kaydedilmiş kanıt parçaları; kanıtsız örnekte boş liste. |
| Her kanıt | `id`, `url`, `title`, `text`, `source_id`, `published_at`, `retrieved_at`. |
| `published_at` | ISO tarih/zaman; bilinmiyorsa `null`. Tahmin ederek doldurmayın. |
| `retrieved_at` | Saat dilimi içeren ISO zaman; örneğin `2026-12-06T19:00:00Z`. |
| `metadata` | Provenance, lisans, anotasyon kökeni, `task_role`, `training_weight`, yöntem ve araştırma izleri. |

`support` ve `contradiction` iddialarında en az bir geçerli kanıt bağlantısı zorunludur. `unknown` için kanıt listesi boş olabilir. `evidence_ids` insan anotasyonudur; arama/sıralama modeline altın kanıt konumunu söyleyen bir girdi olarak kullanılmamalıdır. Sistem önce tüm aday havuzundan kanıt seçmeli; sonuç sonra bu alanla değerlendirilmelidir. Aynı şekilde `label`, düzeltme metni ve anotatör gerekçesi modele girdi verilmemelidir.

Birlikte gerekli kanıtları `gold_evidence_sets: [["e8", "e9"]]` olarak iddiada saklayabilirsiniz. Dış liste alternatif yeterli kümeleri, iç liste birlikte gereken parçaları belirtir. İki ayrı sayfadan sayı toplayan örneğin tek bir parçası yeterli değildir. Bu şema kümeyi saklar; NLI modelinin çok parçalı çıkarımı otomatik çözdüğünü garanti etmez.

## Token ve eksik anotasyon

İddianın tamamına verilen `contradiction` etiketi bütün kelimeler yanlış demek değildir. Örneğin `Duru projesi 2024’te başladı ve 12 köprü tamamladı.` cevabında yalnız `12` yanlış olabilir. İnce token eğitimi için ayrıca şu alanları kullanın:

```json
{
  "annotation_scope": "partial_spans",
  "token_annotations": [{"start": 32, "end": 34, "label": "contradiction"}]
}
```

Bu aralık yukarıdaki Duru cevabındaki `12` bölümünü kapsar; gerçek kayıttaki konumlar her zaman metinden hesaplanmalıdır. JSONL örnek dosyası hesaplanmış konumları içerir.

`claims_only`: iddia etiketleri var, ince token anotasyonu yok. `partial_spans`: yalnız listelenmiş aralıklar denetlenmiş; kalan tokenlar loss hesabında maskelenmeli. `full_spans`: boşluk dışındaki tüm cevap karakterleri açıkça etiketlenmiş; doğrulayıcı kapsamı denetler. `unknown` açıkça atanmış üçüncü sınıftır; hiç anotasyon yapılmamış tokenla aynı değildir. Eksik token hedefleri eğitimde `-100`/loss maskesi ile dışarıda tutulmalı; varsayılan `support` yapılmamalı. Eski TokenHD yumuşak hedeflerini sert üç sınıfa çevirerek bilgi kaybetmeyin; eski görev ve loss ile koruyun.

İddia skorunu kapsadığı tüm tokenlara yansıtmak arayüzde yaklaşık konum gösterebilir. Bu, gerçek kanıt koşullu token etiketleriyle eğitilmiş bir başlığın yerini tutmaz; token F1 kazanımı olarak raporlanamaz.

## Mevcut veri ne olacak?

| Mevcut / ek veri | Yeni sistemde kullanımı | Gerekli ek iş |
|---|---|---|
| PsiloQA | Mevcut cevap/token dedektörünü koruma | İddia aralıkları, kanıt parçası ve üç sınıflı insan değerlendirmesi eklenmeden NLI verisi sayılmaz. |
| TokenHD | Mevcut yumuşak token risk hedefi | Kaynaklı doğrulama etiketleri otomatik türetilemez. Ayrı loss ve görev olarak kalır. |
| RAGTruth / RAGTruth-TR | Kaynağa bağlılık ve hata spanları | Kaynakları ayrı kanıt nesnelerine çıkarın; kaynakta desteklenmeme açık çelişkiyle aynı değildir. Çeviri sonrası ofsetleri tekrar doğrulayın. |
| FEVER | İddia + kanıt ve üç sınıflı başlangıç havuzu | Altın kanıtları saklayın; ayrıca gerçek retrieval çıktıları ve zor negatifler toplayın. |
| FEVEROUS | Tablo ve birlikte gereken çok parçalı kanıt | Hücre başlığı, satır/sütun bağlamı ve kanıt kümelerini kaybetmeyin. |
| Kendi Türkçe web denetim kayıtlarınız | Üretimdeki dil, konu, tarih ve arama hatalarını temsil etme | İnsan etiketi, kaynak snapshot'ı, bağımsızlık ve zaman kapsamı gerekir. |

FEVER, destek/çürütme/yetersiz bilgi sınıfları ve destek/çürütme için kanıt anotasyonları sağlar. [Resmî FEVER açıklaması](https://fever.ai/dataset/fever.html). FEVEROUS, kanıt kümeleri ile tablo hücresi bağlamını içerir. [Resmî FEVEROUS açıklaması](https://fever.ai/dataset/feverous.html). Bu kaynakların uzak okuma ve dönüşüm yolları uygulandı; metin/tablo kanıtlarının özgün kimlik ve bağlamı korunur. Aktif 16 kaynağın tam görev eşlemesi [RAG_SOURCE_PLAN.md](RAG_SOURCE_PLAN.md) içindedir.

## Ek olarak hangi örnekler gerekir?

1. Aynı soruya doğru ve küçük bir sayı/tarih/varlık değişikliğiyle yanlış cevap çiftleri; aynı `group_id` içinde tutun.
2. Doğru ama kanıtsız iddialar ve yanlış ama kanıtsız iddialar; her ikisi de eldeki kanıta göre `unknown` olabilir.
3. İddiaya çok benzeyen fakat başka varlık, yıl, ülke, birim veya kapsam anlatan zor negatif belgeler. Benzerliği doğruluk hedefi yapmayın.
4. İddiayı açıkça çürüten metinler; özellikle olumsuzluk, nicelik, birim ve zaman farkları.
5. Eski bilgi/yeni bilgi çiftleri; `as_of` ve kanıtın geçerlilik tarihlerini metadata'da saklayın.
6. Aynı asıl haberi kopyalayan sayfalar ve gerçekten bağımsız kaynaklar. On kopyayı on bağımsız destek saymayın.
7. Bir kısmı doğru, tek bir sayı veya isim kısmı yanlış cevaplar; insan tarafından işaretlenmiş ince spanlar.
8. Kanıt çatışması, ilgisiz sonuç, okuyucu hatası, boş sayfa ve arama limiti aşımı; araştırma hatasını otomatik çelişki etiketlemeyin.
9. Birlikte gerekli iki veya daha çok kanıt; tablo başlıkları, bilimsel bağlam ve uzun cevaplar.
10. Türkçe/İngilizce karışık soru-kanıt, çeviri eşleri ve yeni kaynak/konu alanları; çeviri eşleri aynı split'te kalmalı.

Hazır altın kanıtlı örnekler tek başına yeterli değildir. Üretimde seçilen kanıtlar daha kirli olacaktır. Aynı arama, chunking, embedding, reranker ve NLI sürümleriyle retrieval çalıştırıp gerçek seçilen parçaları da etiketleyin. Provenance metadata'sı: orijinal veri seti/id/lisans, üretici model ve revision, anotatör/yöntem, sorgular, tur ve sıra, aday/seçilen parça kimlikleri, HTTP hata durumu, sayfa metni hash'i, yayın/erişim zamanı, chunk aralıkları, arama sağlayıcısı ve model revision'ları. Güncel varsayılan kaynak metinlerini çalışma belleğinde işler; yerel snapshot/veri seti yazımı yalnız açık `--export-dataset` seçeneğiyle yapılır.

## Bölme ve eğitim sırası

Mevcut eğitim yolu HalluDET ve harici NLI modellerini dondurur; yeni özelliklerden üç sınıflı MLP eğitir. Bunun için her etiketli iddia başına **gerçek çalıştırmadan** HalluDET başlık skorları, NLI skorları ve retrieval/kaynak özellikleri çıkarılır. Rastgele doldurulmuş özelliklerle veya etiketlerden türetilmiş skorlarla eğitim yapılmaz. Eksik özellikler ve maskeleri korunur. Özellik sırası, extraction ayarları ve tüm model revision'ları eğitim çıktısıyla birlikte sürümlenmelidir.

`train` MLP/başlık öğrenimi, `validation` model/arama eşiği seçimi, `calibration` son olasılık veya karar eşiği kalibrasyonu, `test` tek seferlik bağımsız ölçüm içindir. Kullanıcının güncel seçimi **%5 test**tir. Aktif `configs/rag_sources.json` manifestosu **%90 train / %5 validation / %5 test** hedefler; ayrı sonradan kalibrasyon uygulanmadığı için calibration payı sıfırdır. Sabit toplam kayıt kotası veya kaynak başına örnek sınırı yoktur: `first_n=null`, `streaming=true`, `persist_dataset=false`. Veriler komut çalıştırıldığında uzak kaynaklardan okunur; isteğe bağlı `--first-n N` ilk N sınırını uygular. Ham/birleştirilmiş veri setinin yerel diske yazılması yalnız açık `--export-dataset` isteğiyle açılır. Kaynak seçimi ve hazırlık durumu: [RAG_SOURCE_PLAN.md](RAG_SOURCE_PLAN.md). Resmî heldout kayıtları eğitime alınmaz. Kesin %5 testi sağlayan en büyük uygulanabilir, 20'nin katı bağlı-grup kohortu seçilir; dışarı ayrılan gruplar ve fazla resmî test bileşenleri `dataset_cohort_normalization` ile sayılır. Bu sabit örnek kotası değildir. Bu özel ayrım özgün benchmark sonucu diye adlandırılmaz.

Aynı soru, cevap varyantı, çeviri, asıl kaynak belge, kopya belge ve türetilmiş iddiaları bir bağlantılı grupta tutun. Aynı web alan adındaki farklı konuların tamamını tek gruba almak gerekli değildir. Doğrulayıcı; `group_id`, normalize edilmiş soru, `source_id`, URL ve normalize kanıt metni eşleşmesinin farklı split'lere taşmasını reddeder. Yakın kopyaları, aynı makalenin başka URL'lerini ve çeviri ilişkilerini otomatik bulmaz: `group_id` hazırlarken bunları ayrıca birleştirin. Bir soru çok sayıda kaynakla bağlantı kuruyorsa grupları bölüp sızıntıyı gizlemeyin. Resmî kaynak split'iyle bu daha sıkı kaynak ayrımı çakışıyorsa protokolü açıkça seçin ve yeni protokolü özgün benchmark sonucu diye adlandırmayın.

Validation en iyi epoch'u seçtikten sonra kaydedilen MLP ayrılmış %5 testte değerlendirilir; sonuç aynı `.report.json` dosyasına eklenir. Test optimizer'a veya epoch seçimine girmez. Tam etiketli pozitif ağırlıklı kayıtlarda üç sınıflı metrikler; kısmi hedeflerde marginal loss ve izin verilen küme doğruluğu ayrı raporlanır. %5 oranı hazırlanan kohort kayıtları üzerindendir; sıfır ağırlıklı kanıt havuzu çıkarılınca metrikteki örnek sayısı bölümdeki toplam kayıttan küçük olabilir.

İkinci aşamada iddia+kanıt koşullu encoder/NLI ince ayarı; üçüncü aşamada insan denetimli spanlarla kanıt koşullu token başlığı düşünülebilir. Yeni görev için ayrı veri parmak izi ve checkpoint kullanın. Önceki iki sınıflı HalluDET ağırlıkları otomatik üç sınıflı verifier ağırlıklarına dönüşmez.

## Çalıştırma ve ölçüm

Proje kökünden:

```powershell
python -m rag.prepare --config configs/rag_sources.json
python -m rag.prepare --config configs/rag_sources.json --first-n 1000
python -m rag.train_remote --config configs/rag_sources.json --halludet-checkpoint MODEL_DIR --output artifacts/rag/evidence_mlp.pt
python -m rag.dataset validate data/rag/examples.jsonl --report artifacts/rag/dataset_report.json
python -m pytest tests/test_rag_dataset.py -q
```

İlk iki komut kaynakları yalnız çalışma anında okuyan hazırlık yoludur; ikincisi isteğe bağlı ilk N sınırını gösterir. `train_remote`, uzak kaynakların görev/etiket türünü koruyarak HalluDET/NLI özelliklerini RAM'de üretip küçük MLP'yi eğitir ve kaydedilen modeli %5 testte değerlendirir; corpus veya özellik JSONL'si yazmadan model ağırlıkları ve metrik/provenance raporunu kaydeder. Örnek sınırı yoksa RAM kullanımı korpusla büyüyebilir. Sonraki şema kontrolü repodaki küçük sentetik örnek dosyasını okur; bu örnekler gerçek eğitim/değerlendirme verisi değildir. Önceki `rag features --input ... --output ...` ve `rag.train_calibrator` komutları dışa aktarılmış yerel özellik JSONL dosyası kullanmayı seçenler için ayrı arayüz olarak korunur. Doğrulama etiketi özellik üretiminde model girdisi olmamalıdır.

Üç sınıflı Macro-F1, her sınıf precision/recall/F1, confusion matrix, belirsiz kalma oranı ve karar verilen örneklerde doğruluk raporlayın. Retrieval için altın kanıt kümelerine göre Recall@k ve yeterli küme kapsaması; ince token anotasyonu varsa yalnız denetlenmiş konumlardaki token/span metrikleri gerekir. Olasılık kalibrasyonu için Brier/ECE ve güven aralıklarını bağımsız veriyle ölçün. Sonuçları dil, alan, zaman duyarlılığı, kanıt yokluğu ve çatışma türüne göre ayırın. Arama turu, maliyet ve gecikmeyi de ölçün; token hedefleri veya %90+ F1 hedefleri gerçek deney sonucu olmadan kazanım sayılmaz.
