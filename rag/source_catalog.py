"""Verified remote layouts for international source adapters.

Repacked releases retain their provider and revision in provenance. They are
not silently presented as newly human-annotated data. No import-time I/O.
"""

RAGBENCH_CONFIGS = ["covidqa", "cuad", "delucionqa", "emanual", "expertqa", "finqa",
                    "hagrid", "hotpotqa", "msmarco", "pubmedqa", "tatqa", "techqa"]

SOURCE_OVERRIDES = {
    "fever": {
        "readiness": "direct", "adapter": "global", "source_splits": ["train"],
        "remote": {"format": "jsonl", "repo": "copenlu/fever_gold_evidence", "path": "train.jsonl",
                   "revision": "a6b8d891d393e97a4efac791afffb2d7de5e57c6", "split": "train"},
        "processing_provider": "copenlu/fever_gold_evidence",
        "conversion_notice": "Published FEVER gold evidence text; NEI uses the release's retrieved candidates. Preserve original_id and 2017 snapshot lineage.",
    },
    "feverous": {
        "readiness": "direct", "adapter": "global", "source_splits": ["train"],
        "remote": {"format": "parquet", "repo": "KingTechnician/feverous-label-evidence",
                   "path": "data/train-00000-of-00001.parquet",
                   "revision": "304d4edba5f42a819918880ec8fc3ed2c0e01fae", "split": "train"},
        "processing_provider": "KingTechnician/feverous-label-evidence",
        "lineage": {"format": "parquet", "repo": "fever/feverous",
                    "path": "default/train/0000.parquet",
                    "revision": "b1c48a2c08499e923ad63d2e4e02f26b9a4ce0f8", "split": "train"},
        "conversion_notice": "Published resolved FEVEROUS text/table representation. Retain [ROW]/[SEP] context, original claim id and explicit numeric-label mapping; provider is a third-party repackaging.",
    },
    "scifact": {
        "readiness": "direct", "adapter": "global", "source_splits": ["train"],
        "remote": {"format": "scifact_archive", "url": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz", "split": "train"},
        "processing_provider": "allenai/scifact original release",
        "conversion_notice": "Stream original small tarball to RAM, resolve official abstracts without filesystem extraction, retain archive SHA256.",
    },
    "ragbench": {
        "readiness": "direct", "adapter": "global", "source_splits": ["train"],
        "remote": {"format": "hf", "repo": "galileo-ai/ragbench", "configs": RAGBENCH_CONFIGS,
                   "revision": "97808f3e5fd16ede40bbff6c2949af8139b2eb7b", "split": "train"},
        "conversion_notice": "Sentence support maps to support; unsupported sentences carry allowed_labels=[contradiction,unknown], not a fabricated contradiction target. Judge explanations are excluded from evidence.",
    },
    "averitec": {
        "readiness": "direct", "adapter": "global", "source_splits": ["train"],
        "remote": {"format": "parquet", "repo": "pminervini/averitec", "path": "data/train-00000-of-00001.parquet",
                   "revision": "9cb0950aa1efe1d7dcba909e0e1d075b0c42f392", "split": "train"},
        "processing_provider": "pminervini/averitec original-format mirror",
        "conversion_notice": "Original QA evidence and source URLs; omit fact-checking article/justification. Conflict/cherry-picking is preserved as unknown subtype.",
    },
    "climate_fever": {
        "readiness": "direct", "adapter": "global", "source_splits": ["test"],
        "remote": {"format": "parquet", "repo": "tdiggelm/climate_fever", "path": "data/test-00000-of-00001.parquet",
                   "revision": "ae61ccb9320a78109a246414139ff3a2bd677b8b", "split": "test"},
        "conversion_notice": "Each evidence sentence carries its own original three-way relation. Do not substitute the whole-claim DISPUTED label. Official test rows remain test-only.",
    },
    "regulation_retrieval": {
        "readiness": "direct", "adapter": "global", "source_splits": ["train"], "role": "evidence_pool",
        "remote": {"format": "regulation_join", "repo": "newmindai/regulation-retrieval",
                   "revision": "67c36ccd736d6a9dba46f75b9d2fcbb15bd7b9fa", "split": "train"},
        "conversion_notice": "Join relevance IDs to actual query/document text in RAM. Retain legal documents as evidence pool; withheld-evidence unknown records have training_weight=0. Relevance is never a truth label.",
    },
}
