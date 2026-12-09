"""Reproducible source layouts; no network requests or corpus downloads."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag.source_catalog import SOURCE_OVERRIDES


def main():
    path = ROOT / "configs/rag_sources.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    fctr = "e9a02240d2ece121f9fafede7968c4f219504aca"
    factbench = "8217c6de98f1d7040d1143eadd25ba4eb88c8584"
    xfact = "c58b1ea78753977528485469428ff356a4b837e4"
    overrides = dict(SOURCE_OVERRIDES)
    overrides.update({
        "ragtruth_tr": {"readiness": "direct", "remote": {"format": "parquet", "repo": "newmindai/RAGTruth-TR",
            "path": "data/train-00000-of-00001.parquet", "revision": "930930e51bfb83abaee2a7bbc930ee9ee553c68a", "split": "train"},
            "alignment": {"format": "jsonl", "url": "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/response.jsonl", "split": "train"},
            "conversion_notice": "Sentence spans retain support/conflict gold; other unsupported labels retain the allowed contradiction/unknown set."},
        "fctr": {"readiness": "direct", "remote": {"format": "csv", "delimiter": "\t", "revision": fctr,
            "url": f"https://raw.githubusercontent.com/firatcekinel/FCTR/{fctr}/data/fctr.csv", "split": "train"},
            "conversion_notice": "Original world-veracity labels are preserved; evidence-withheld abstention examples are explicitly constructed, not human NLI gold."},
        "facturk": {"readiness": "direct", "remote": {"format": "csv", "repo": "ealtuncu/FACTurk", "path": "FACTurk.csv",
            "revision": "93f4accdb16833afac84e0ce63d122866ffcf902", "split": "train"},
            "conversion_notice": "Keep original report/claim clusters. World verdicts produce marked evidence-withheld abstention, never automatic contradiction gold."},
        "tr_factbench": {"readiness": "direct", "remote": {"format": "jsonl", "revision": factbench,
            "urls": [f"https://raw.githubusercontent.com/EngindalgaMaku/tr-factbench/{factbench}/data/derived/train_domain/train_1600_{domain}.jsonl"
                     for domain in ("finance", "legal", "medical")], "split": "train"},
            "conversion_notice": "Four-label source semantics retained: partially_supported -> allowed contradiction/unknown; unverifiable -> unknown."},
        "x_fact": {"readiness": "direct", "remote": {"format": "csv", "delimiter": "\t", "quoting": "none", "quotechar": None, "revision": xfact,
            "url": f"https://raw.githubusercontent.com/utahnlp/x-fact/{xfact}/data/x-fact/train.all.tsv", "split": "train"},
            "conversion_notice": "All original training languages retained. World-veracity judgments remain metadata; explicit evidence-withheld abstention task."},
        "halluverse_m3": {"readiness": "direct", "remote": {"format": "xlsx", "repo": "sabdalja/HalluVerse-M3",
            "revision": "be9fe0cf5d49b0692c4783a0acbd66ae2a2af992", "split": "train",
            "path": [f"FINAL_DATASET/{task}/{prefix}_{language}.xlsx" for task, prefix in (("QA", "QA"), ("summarization", "summ"))
                     for language in ("tr", "en", "ar", "hi")]},
            "conversion_notice": "RAM-only spreadsheet parsing; original references + edited claims use explicit partial labels. Aligned languages stay grouped; invalid label0 rows excluded."},
    })
    for source in config["sources"]:
        if source["id"] in overrides:
            source.update(overrides[source["id"]])
    config.update(annotation_policy="evidence_relative_partial_labels_v1", persist_dataset=False,
                  first_n=None, streaming=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sources": len(config["sources"]), "limited": False, "corpus_written": False}))


if __name__ == "__main__":
    main()
