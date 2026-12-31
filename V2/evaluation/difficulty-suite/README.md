# Zorluk suiti (difficulty-suite)

Bu klasör, 30 soruluk `nli-comparison-30.json` setinden bağımsız, daha büyük bir
değerlendirme topluluğudur. Her dosya bağımsız bir JSON dizisidir; satırlar
`claim` metni veya `claims` listesi, kanıt ve `gold` etiketi içerir. Etiket değerleri
`support`, `contradiction`, `unknown` biçimindedir.

- **Değerlendirme yaklaşımı:** NLI değerlendirmesinde kanıt metinleri boş
  satırlarla birleştirilerek tek öncül (premise), iddialar da boşluklarla
  birleştirilerek tek hipotez (hypothesis) oluşturulur. Referans etiketleme
  kuralında cevabın tüm iddiaları destekleniyorsa `support`, herhangi biri
  çelişkiliyse `contradiction`, aksi hâlde `unknown` olur. Bu küme sabit kanıtla
  toplu yorumlama başarımını ölçer.
- **Dil alanı:** `tr-claim-en-evidence-*` dosyalarında Türkçe iddialar İngilizce
  kanıtla verilir (`language: tr-claim-en-evidence`).
- **Kodlama zorluğu:** `coding-hard.json` çok dosyalı senaryolardır; `files`
  alanı dosya adı→içerik sözlüğü taşır, `case_id` ilişkili dosya grubunu
  belirtir. Aynı senaryoda birden fazla soru olabilir.

## Dosyalar ve dağılım

Matematik, fen, coğrafya-tarih, genel kültür ve tarih-sayı kategorilerinin
örnek sayıları bu sırayla gösterilmektedir.

| Dosya | N | Dil / biçim | Kategori dağılımı |
|---|---:|---|---|
| `tr-easy.json` | 39 | TR, 1 iddia | 7 / 6 / 6 / 13 / 7 |
| `tr-medium.json` | 39 | TR, 3 iddia | 6 / 7 / 7 / 13 / 6 |
| `tr-hard.json` | 39 | TR, 4-7 iddia | 7 / 7 / 6 / 13 / 6 |
| `en-easy.json` | 39 | EN, 1 iddia | 6 / 7 / 7 / 13 / 6 |
| `en-medium.json` | 39 | EN, 3-4 iddia | 7 / 6 / 6 / 13 / 7 |
| `en-hard.json` | 39 | EN, 3-6 iddia | 7 / 6 / 7 / 13 / 6 |
| `tr-claim-en-evidence-easy.json` | 39 | TR iddia / EN kanıt, 1 iddia | 7 / 6 / 6 / 13 / 7 |
| `tr-claim-en-evidence-medium.json` | 39 | TR iddia / EN kanıt, 3-4 iddia | 6 / 7 / 7 / 12 / 7 |
| `tr-claim-en-evidence-hard.json` | 39 | TR iddia / EN kanıt, 3-6 iddia | 6 / 6 / 6 / 14 / 7 |
| `coding-easy.json` | 16 | TR, 3 iddia | tek dosya / kısa kod parçası |
| `coding-medium.json` | 16 | TR, 3-4 iddia | bütün kod dosyası + hata çözme |
| `coding-hard.json` | 17 soru / 9 senaryo | TR, 4-5 iddia | çok dosyalı, çapraz dil (Python/TS/JS/Go), ileri hata ayıklama |

**Toplam: 400 vaka.** 9 dosyada 351 dil/bilgi vakası ve 3 dosyada 49 kodlama sorusu.
Kolay ve orta gruplarda 133'er, zor grupta 134 vaka bulunmaktadır.

370 vakalık ilk sürüme her dil/zorluk dosyasında 3, her kodlama dosyasında 1
yeni vaka eklenmiştir. Yeni dil/bilgi vakalarında kolay, orta ve zor seviyeler
için sırasıyla 1, 3 ve 6-8 iddia kullanılmıştır. İlk 370 vaka özgün
kimlikleri ve içerikleriyle korunmuştur.

## Etiket dağılımı (özet)

| Etiket | İlk 370 vaka | Yeni 30 vaka | Güncel toplam |
|---|---:|---:|---:|
| `support` | 244 | 5 | 249 |
| `contradiction` | 124 | 5 | 129 |
| `unknown` | 2 | 20 | 22 |

Belirsizlik sınıfının düşük örnek sayısı nedeniyle yeni kayıtların 20'sinde
verilen kanıtlar en az bir iddiayı doğrulamak veya çürütmek için yetersizdir.
Yeni kayıtlar mevcut veri biçimine uygun olarak kontrollü, sentetik kanıtlarla
hazırlanmıştır. Veri kümesinin sınıf dağılımı hâlâ dengesizdir.

## Nasıl çalıştırılır

Depo kökünden `run_difficulty_suite.py` veya tüm dosyalar için
`run_difficulty_suite_all.py` betiği doğrudan çalıştırılabilir.

```powershell
python V2/evaluation/run_difficulty_suite_all.py --model deberta-large --device cuda
```

Bu dosyaların amacı, modelin `nli_comparison_30` setindeki düşük/orta doğruluğunu
daha geniş bir kapsamda ölçmektir. Qwen planlayıcı + web kanıtı akışı bu
setten ayrı çalışır ve bu setin `evidence` alanı sentetiktir.

`V2/results/difficulty-suite-deberta-large-summary.json` dosyasındaki
281/370 doğru sonucu, genişletme öncesindeki 370 vakalık değerlendirmeye aittir.
İlk varsayılan mDeBERTa-v3-base-mnli-xnli modelinin güncel 400 vakalık küme
üzerindeki 304/400 doğru sonucunun ayrıntıları
`V2/results/difficulty-suite-mdeberta-base-400.json` dosyasında saklanmaktadır.
Aynı 400 vakada, aynı karar eşiğiyle güncel DeBERTa-v3-large modelinin
301/400 doğru sonucunun ayrıntıları
`V2/results/difficulty-suite-deberta-large-400.json` dosyasındadır.
ERNIE-M-large INT8 modelinin aynı kümede 286/400 doğru sonucu
`V2/results/difficulty-suite-ernie-m-large-int8-400.json` dosyasındadır.
Ollama Qwen3.5:4b üretici hakeminin aynı 400 vakadaki 356/400 doğru sonucu
`V2/results/difficulty-suite-qwen3.5-4b-400.json` dosyasındadır. Üretici hakem
doğrudan JSON etiketleri ürettiği için NLI karar eşiği kullanılmamıştır.
