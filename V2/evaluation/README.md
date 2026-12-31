# Deneylerin yeniden üretimi

TÜBİTAK 2204-A proje raporunda kullanılan model değerlendirmelerinin kaynakları ve sayısal kayıtları.

- Kontrollü 30 vaka `nli-comparison-30.json`, 400 vaka `difficulty-suite/` dizinindedir. İki veri kümesi yapay zekâ yardımıyla oluşturulmuş ve kontrol edilmiştir.
- [FCTR](https://github.com/firatcekinel/FCTR/blob/e9a02240d2ece121f9fafede7968c4f219504aca/data/fctr/fctr1000_test.csv) test dosyasından 100 Türkçe örnek seçilmiştir.
- [RAGTruth](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe) verisinden 100 İngilizce soru-cevap örneği ve sabit kaynaklı iş akışı için 20 örnek kullanılmıştır.
- Ölçütler, saklanan vaka sonuçları üzerinden `analyze_report.py` ile tekrar hesaplanabilir. Kaynak veri kümelerinin özgün dosyalarını yazar depolarından edinin.

## Arşivlenmiş sonuçların analizi

Depo kökünde Python 3.11 ortamıyla aşağıdaki komutları çalıştırın. Bu analiz model ağırlıkları gerektirmez.

```powershell
python -m pip install scipy
python V2/evaluation/analyze_report.py --output V2/results/recomputed-analysis.json
```

Arşivlenmiş 30 ve 400 vakalık çıktı dosyaları `V2/results/`, ek deneylerin kayıtları ve hesaplanmış özet `V2/results/report-2027/` altındadır.

## Model deneyleri

`V2/requirements.txt` bağımlılıklarını ve ERNIE için `onnxruntime` paketini yükleyin. Qwen 4B değerlendirmesi yerel Ollama sunucusunda `qwen3.5:4b` modelini gerektirir. Donanım ve ağırlıklar çalıştırma süresini etkiler.

```powershell
python V2/evaluation/evaluate_report.py --fctr fctr1000_test.csv --models mdeberta-base ernie deberta-large 2mil7 qwen4b
python V2/evaluation/evaluate_report.py --ragtruth RAGTruth --models mdeberta-base ernie deberta-large 2mil7 qwen4b
python V2/evaluation/evaluate_report.py --synthetic --models 2mil7
python V2/evaluation/evaluate_report_pipeline.py --ragtruth RAGTruth --output V2/results/report-2027/ragtruth-pipeline.json
```

`RAGTruth` yolunda `response.jsonl` ve `source_info.jsonl` bulunmalıdır. Betikler veri dosyalarının kimliklerini ve gerektiğinde sağlama değerlerini kontrol eder. Çıktı klasörü seçeneklerini kullanarak yeniden çalıştırılan deneyleri ayrı bir konumda saklayabilirsiniz.
