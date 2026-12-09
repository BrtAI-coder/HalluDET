import os
import re
import csv
import json
import math
import random
import datetime
import argparse
import warnings
import sys
from functools import lru_cache
from pathlib import Path

from detector_support import (GENERATION_FIELDS, atomic_write_json, read_training_csv, split_validation,
                              probability_metrics, validate_calibrator_numbers, training_partition, source_group_key, pooled_hidden_space)
from dataset_features import text_signals, token_text_signals
from answer_dataset import PROFILE as ANSWER_SIGNAL_PROFILE, extract_rows, overlap_keys, positive_limit, select_training_rows
from training_configuration import load_run_config, load_model_bundle, write_model_bundle

import torch
import torch.nn.functional as F

from token_calibrator import (TokenTrainingConfig, load_token_calibrator, score_tokens,
                              train_token_file, log_token_result, enrich_token_records, finite_number,
                              read_token_data, train_token_calibrator)

# transformers ve sentence_transformers importları, sadece gerçekten
# gerektiği yerde (model yükleme fonksiyonlarında) yapılır. Böylece
# "T" modunda (CSV'den eğitim) bu kütüphaneler gerekmedikçe yüklenmez.

# ============================================================
#   v4 DOSYA ŞEMASI / UYGULAMA REVİZYONU 5 (ayrıntılar: AUDIT.md)
# ============================================================
#
#  1) CSV sinyalleri sabit 38 sütunla sınırlı değildir: label/prompt/answer ve
#     metadata dışındaki sayısal sütunlar otomatik keşfedilir.
#  2) Her örneğin kendi feature maskesi vardır. Eksik değer, standartlaştırılmış
#     0 değerinden ayrı bir availability (mevcut/yok) bitiyle temsil edilir.
#  3) Eğitimde her örnek için her epoch rastgele sinyal alt kümeleri seçilir.
#     Hidden-state projeksiyon boyutları tek bir blok olarak maskelenir.
#  4) Doğrulama doğal veri eksikliğiyle ve 8/12/17/24/32/33 sinyallik alt
#     kümelerle ayrı ayrı ölçülür (mevcut özellik sayısına göre).
#  5) Hidden state artık zorunlu değildir. Veri setinde varsa kullanılır;
#     bazı örneklerde yoksa maske üzerinden yönetilir.
#  6) v3 calibrator dosyaları v4 ile uyumlu değildir; yeniden eğitilmelidir.


# ============================================================
#                      TÜM AYARLAR
# ============================================================

# -------------------- ÇALIŞMA MODU --------------------

# "U" = Use   : Girilen model + soru ile risk skoru ver.
# "T" = Train : CSV'den calibrator eğit ve .json olarak kaydet.
# "E" = Evaluate: Ayrılmış test kümesinde cevap modeli/formül başarısını ölç.
MODE = "T"

# U modunda skorlama yöntemi:
# "C" = Calibrator : Eğitilmiş calibrator .json dosyasını kullan.
# "F" = Formül     : Grup ağırlıklı formül + sigmoid kullan (dosya gerekmez).
USE_SCORING = "C"

# U modunda kullanılacak model. Boş bırakılırsa çalışırken sorulur.
USE_MODEL_NAME = "LiquidAI/LFM2.5-230M"
USE_MODEL_REVISION = None
USE_CHAT_TEMPLATE = True

# -------------------- ÜRETİM AYARLARI (U modu) --------------------

NUM_SAMPLES = 3
MAX_NEW_TOKENS = 256

TEMPERATURE = 0.8
TOP_P = 0.95

DO_SAMPLE = True

# -------------------- SİNYAL AYARLARI --------------------

SEMANTIC_CLUSTER_THRESHOLD = 0.85

LOW_CONF_PROB = 0.2

USE_SELF_EVALUATION = True

USE_MC_DROPOUT = True
MC_DROPOUT_PASSES = 8

# -------------------- HIDDEN STATE --------------------

# Son transformer katmanından, cevaptaki her token için bir model_dim vektörü.
USE_HIDDEN_STATES = True
HIDDEN_STATE_POOLING = "mean"       # Cevap tokenları boyunca ortalama havuzlama
HIDDEN_STATE_PROJECTION_DIM = 64     # Calibrator'a giden sabit boyut
HIDDEN_STATE_PROJECTION_SEED = 20261102
HIDDEN_STATE_COLUMN = "hidden_state"  # CSV'de ham pooled vektörün JSON sütunu
MODEL_COLUMN = "model"                 # Hidden-state'i üreten model kimliği
MODEL_REVISION_COLUMN = "model_revision"  # HF commit hash / yerel model revizyonu

# -------------------- EK MODELLER --------------------

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

EMBEDDING_DEVICE = "cpu"

# -------------------- CALIBRATOR --------------------

# Özellik seti CSV'den dinamik olarak keşfedilir; "all" seçeneği korunmuştur.
# Hidden state, CSV'de varsa modele eklenir; zorunlu değildir.
CALIBRATOR_FEATURE_SET = "all"

# Logistic Regression parametreleri.
CALIBRATOR_EPOCHS = 1250
CALIBRATOR_LR = 0.03
CALIBRATOR_L2 = 0.01

# Standardize edilmiş özellikler [-FEATURE_CLIP, +FEATURE_CLIP] aralığına kırpılır
# (NLL_max, perplexity gibi uç değerli sinyallerin eğitimi bozmasını engeller).
FEATURE_CLIP = 5.0

# -------------------- RASTGELE SİNYAL MASKELEME (T modu) --------------------

# Her epoch'ta her örnek için ayrı bir özellik alt kümesi seçilir.
# Böylece calibrator yalnızca tam sinyal setini değil, eksik setleri de öğrenir.
RANDOM_SIGNAL_MASKING = True
MASKING_MIN_KEEP_GROUPS = 1
MASKING_MAX_KEEP_GROUPS = None  # None = o örnekte bulunan tüm gruplara kadar
MASKING_SEED = 20261103

# Validation sırasında doğal eksiklik dışında bu alt kümeler de denenir.
MASKING_EVAL_KEEP_COUNTS = (8, 12, 17, 24, 32, 33)
MASKING_EVAL_REPEATS = 3

# CSV'de özellik olarak kabul edilmeyecek metadata sütunları.
# Bunlar prompt/answer/label, model bilgisi veya tahmin çıktısıdır; hedef sızıntısını önler.
CSV_NON_FEATURE_COLUMNS = {
    *GENERATION_FIELDS,
    "label", "question", "prompt", "answer", "sample_answers", "metadata",
    "vocab_size", "timestamp", "model", "model_revision",
    "hidden_state", "hidden_state_dim", "semantic_cluster_sizes",
    "hallucination_percent", "probability", "risk_level",
    "scoring_mode", "prediction", "predicted_label", "ground_truth",
    "correct", "is_correct", "is_hallucination", "hallucinated",
    "target", "target_label", "id", "index", "row_id", "sample_id",
    "signal_pipeline", "__feature_space", "feature_coverage", "available_features",
    "token_records", "token_scores", "token_score_summary", "entity_spans",
    "token_hidden_layer", "annotations_complete", "schema_version",
    "tokenizer_id", "tokenizer_revision", "model_id", "context", "char_spans", "source_split", "__dataset_format", "target_kind",
    "answer_hallucination_score", "hallucination_probability", "signals", "context_features", "dataset", "split", "source_id", "source_ds", "group_id", "language", "task_type",
    "total_calibrator_features", "missing_feature_count", "trained_feature_count",
}

# -------------------- DOSYALAR --------------------

CALIBRATOR_SAVE_PATH = "calibrator.json"

# Token probe, cevap düzeyindeki calibrator'dan ayrı eğitilir.
TOKEN_CALIBRATOR_PATH = "token_calibrator.json"
TOKEN_LOG_PATH = "token_signals_v1.jsonl"
TOKEN_HIDDEN_LAYER = -1  # HF hidden_states indeksi; -1 = son katman.
TOKEN_TRAINING_EPOCHS = 250

# None yazılan dosya üretilmez.
TRAIN_FEATURES_EXPORT_PATH = "train_features.csv"
SIGNAL_REPORT_PATH = "signal_report.csv"
USE_LOG_PATH = "signals_log_v5.csv"

# -------------------- CSV İLE EĞİTİM AYARLARI (T modu) --------------------
#
# CSV SÜTUNLARI
#
#   Zorunlu:
#     label          : 1 = halüsinasyon / yanlış, 0 = doğru
#                      (true/false, yes/no, y/n, evet/hayır de kabul edilir)
#
#   İsteğe bağlı metin sütunları:
#     question       : Soru (sadece bilgi amaçlı, eğitimde kullanılmaz)
#     answer         : Ana (greedy) cevap
#     sample_answers : Alternatif cevaplar. JSON listesi: ["a","b","c"]
#                      veya SAMPLE_SEPARATOR ile ayrılmış metin: a|||b|||c
#                      Bu sütun doluysa semantic_* ve lexical_* sinyalleri
#                      metinlerden bu kodla hesaplanır (CSV'deki sayısal
#                      semantic/lexical sütunları yok sayılır).
#     vocab_size     : Cevabı üreten modelin vocab boyutu (yoksa
#                      CSV_DEFAULT_VOCAB_SIZE kullanılır).
#
#   İsteğe bağlı sayısal sinyal sütunları (SIGNAL_NAMES listesine bak, 38 adet).
#   Boş veya eksik olan sinyaller atlanır (eğitim ortalamasıyla doldurulur).
#
#   İPUCU: U modunun yazdığı signals_log.csv bu formatla birebir uyumludur.
#   Sadece "label" sütununu 0/1 doldurup TRAIN_CSV_PATH olarak verebilirsin.
#
#   Ayraç (, ; veya sekme) otomatik algılanır.

TRAIN_CSV_PATH = "train_data.csv"

CSV_DELIMITER = None  # None = otomatik algıla

CSV_QUESTION_COLUMN = "question"
CSV_ANSWER_COLUMN = "answer"
CSV_SAMPLES_COLUMN = "sample_answers"
CSV_LABEL_COLUMN = "label"
CSV_VOCAB_COLUMN = "vocab_size"

SAMPLE_SEPARATOR = "|||"

# vocab_size sütunu yoksa kullanılır. CSV'deki sinyalleri üreten modelin
# vocab boyutunu yaz (ör. LFM2.5 için 65536, SmolLM2 için 49152).
CSV_DEFAULT_VOCAB_SIZE = 65536

# Eğitim verisinin bu kadarı doğrulama için ayrılır (0 = kapalı).
# Önce ayrılan kısımla doğrulama yapılır, sonra tüm veriyle son eğitim yapılır.
VALIDATION_FRACTION = 0.15

# -------------------- DİĞER --------------------

SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Her sinyal grubunun varsayılan ağırlığı (formül modu "F" ve grup skorları için).
GROUP_WEIGHTS = {
    "semantic_consistency": 0.30,
    "lexical_consistency": 0.10,
    "token_uncertainty": 0.20,
    "likelihood_surprise": 0.12,
    "epistemic_uncertainty": 0.08,
    "answer_quality": 0.10,
    "input_ood": 0.10,
}

# "F" modunda kullanılacak sigmoid parametreleri.
CAL_SLOPE = 6.0
CAL_MIDPOINT = 0.40


# ============================================================
#                   SİNYAL KAYDI (38 SKALER SİNYAL)
# ============================================================

# Calibrator'a, CSV'ye ve log dosyalarına giren TÜM skaler sinyaller.
SIGNAL_NAMES = [

    # Anlamsal tutarlılık (örnek cevaplar arası, embedding tabanlı)
    "semantic_entropy_normalized",
    "semantic_entropy",
    "dominant_cluster_ratio",
    "semantic_cluster_count",
    "answer_disagreement",
    "self_similarity",
    "greedy_sample_similarity",
    "greedy_sample_distance",

    # Sözcüksel tutarlılık
    "lexical_jaccard",
    "lexical_sequence_ratio",
    "exact_match_ratio",
    "distinct_answer_ratio",

    # Token belirsizliği
    "avg_ent",
    "max_ent",
    "avg_top1_prob",
    "avg_margin",
    "avg_gini",
    "low_conf_token_ratio",
    "first_token_entropy",
    "first_token_nll",

    # Olasılık / şaşkınlık
    "NLL_avg",
    "NLL_max",
    "NLL_min",
    "NLL_std",
    "perplexity",
    "geo_mean_prob",
    "min_token_prob",
    "surprise_excess",
    "critical_token_nll_avg",
    "critical_token_ratio",
    "sample_mean_NLL_avg",

    # Epistemik belirsizlik (MC dropout)
    "mutual_info_avg",
    "mc_prob_std_avg",

    # Cevap kalitesi
    "self_eval_p_true",
    "repetition_rate_bigram",
    "repetition_rate_trigram",

    # Girdi OOD
    "prompt_nll_avg",

    # Uzunluk
    "token_count",
]

# Türetilmemiş (modelin logit/olasılık çıktısından veya embedding modelinden
# doğrudan gelen) sinyaller. Sadece raporlarda "*" işareti için kullanılır.
RAW_SIGNALS = {
    "NLL_avg", "NLL_max", "NLL_min", "NLL_std",
    "avg_ent", "max_ent", "min_token_prob",
    "avg_top1_prob", "avg_margin", "avg_gini",
    "first_token_entropy", "first_token_nll",
    "prompt_nll_avg", "token_count",
    "mutual_info_avg", "mc_prob_std_avg",
    "self_eval_p_true",
    "self_similarity", "greedy_sample_similarity",
}

# CSV'den okunan sayısal sinyal sütunları = tüm sinyaller.
CSV_SIGNAL_COLUMNS = list(SIGNAL_NAMES)
# None = otomatik keşif; üretimde hedef sızıntısına karşı açık özellik listesi seçilebilir.
CSV_FEATURE_COLUMNS = None
CSV_EXCLUDED_FEATURE_COLUMNS = set()

# Grup skorlarının calibrator'daki özellik adı öneki.
GROUP_PREFIX = "group:"

# Eski sabit feature listesi yardımcı/karşılaştırma amaçlıdır.
# v4 eğitiminde gerçek feature listesi CSV başlıklarından dinamik keşfedilir.
FEATURE_NAMES = SIGNAL_NAMES + [GROUP_PREFIX + g for g in GROUP_WEIGHTS]

# Regresyondan önce uygulanan dönüşümler (ağır kuyruklu sinyaller için).
SIGNAL_TRANSFORMS = {
    "perplexity": lambda v: math.log(max(v, 1.0)),
    "token_count": lambda v: math.log1p(max(v, 0.0)),
}


# ============================================================
#                   GLOBAL DEĞİŞKENLER
# ============================================================

model = None
tokenizer = None
embedding_model = None

max_positions = None
model_hidden_size = None
model_revision = None
loaded_model_name = None


# ============================================================
#                    RASTGELELİK
# ============================================================

def seed_everything(seed=SEED):
    """Import sırasında çağıranın RNG durumunu değiştirme."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
#                    MODEL YÜKLEME
# ============================================================

def load_test_model(model_name: str):
    global model, tokenizer, max_positions, model_hidden_size, model_revision, loaded_model_name

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n[MODEL] Yükleniyor: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=USE_MODEL_REVISION)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=USE_MODEL_REVISION,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    model.eval()
    model_revision = (
        getattr(model.config, "_commit_hash", None)
        or getattr(model, "_commit_hash", None)
        or "unknown"
    )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer PAD/EOS tokenına sahip değil.")
        tokenizer.pad_token = tokenizer.eos_token

    max_positions = getattr(model.config, "max_position_embeddings", None)
    if max_positions is None:
        max_positions = getattr(model.config, "max_seq_len", None)

    # Mimariye göre hidden boyutunun config alanı değişebilir.
    model_hidden_size = None
    for attr in ("hidden_size", "d_model", "n_embd", "word_embed_proj_dim"):
        value = getattr(model.config, attr, None)
        if isinstance(value, int) and value > 0:
            model_hidden_size = value
            break

    loaded_model_name = model_name
    limits = [value for value in (max_positions, getattr(tokenizer, "model_max_length", None))
              if isinstance(value, int) and 1 < value < 10**9]
    max_positions = min(limits) if limits else None

    print(f"[MODEL] Hazır: {model_name}")
    print(f"[MODEL] Config hidden size: {model_hidden_size or 'forward sırasında belirlenecek'}")
    print(f"[MODEL] Revision: {model_revision}")
    return model




def load_embedding_model():

    global embedding_model

    if embedding_model is None:

        from sentence_transformers import SentenceTransformer

        print("[EMBEDDING] Model yükleniyor...")

        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=EMBEDDING_DEVICE,
        )

    return embedding_model


# ============================================================
#                    YARDIMCI FONKSİYONLAR
# ============================================================

def mean(values):

    return sum(values) / len(values) if values else 0.0


def clamp(value, low=0.0, high=1.0):

    return max(low, min(high, float(value)))


def sigmoid(logit):

    return 1.0 / (1.0 + math.exp(-max(-30, min(30, logit))))


def words(text):

    return re.findall(r"\w+", text.lower())


def scale(value, low, high):

    if value is None:
        return None

    value = float(value)

    if not math.isfinite(value) or high <= low:
        return None

    return clamp((value - low) / (high - low))


def trim_generated_ids(ids):
    stop_ids = set()
    generation_config = getattr(model, "generation_config", None)
    for value in (tokenizer.eos_token_id, tokenizer.pad_token_id,
                  getattr(generation_config, "eos_token_id", None)):
        if isinstance(value, (list, tuple)):
            stop_ids.update(value)
        elif value is not None:
            stop_ids.add(value)
    result = []
    for token_id in ids:
        if token_id in stop_ids:
            break
        result.append(int(token_id))
    return result


def tokenize_prompt(prompt):
    if MAX_NEW_TOKENS < 1 or (max_positions is not None and MAX_NEW_TOKENS >= max_positions):
        raise ValueError("MAX_NEW_TOKENS pozitif ve model bağlam sınırından küçük olmalı.")
    templated = USE_CHAT_TEMPLATE and bool(getattr(tokenizer, "chat_template", None))
    if templated:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        )
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False,
                        add_special_tokens=not templated)
    if not encoded["input_ids"].shape[1]:
        raise ValueError("Tokenizer boş prompt üretti.")
    if max_positions is not None:
        allowed = max_positions - MAX_NEW_TOKENS
        if encoded["input_ids"].shape[1] > allowed:
            warnings.warn(f"Prompt soldan kırpıldı: {encoded['input_ids'].shape[1]} -> {allowed} token.")
            encoded = {key: value[:, -allowed:] for key, value in encoded.items()}
    return {key: value.to(DEVICE) for key, value in encoded.items()}


@torch.inference_mode()
def score_answer(prompt_ids, answer_ids, include_hidden_state=False,
                 include_token_details=False, token_hidden_layer=None):
    """Cevabın skaler sinyallerini ve istenirse pooled hidden state'ini çıkarır.

    Hidden state için her cevap tokenının kendi input konumundaki son katman
    temsili alınır. Bu vektör hem tokenın kendisini hem önceki bağlamı içerir.
    """
    if not prompt_ids or not answer_ids:
        raise ValueError("Prompt ve cevap boş olamaz.")

    if max_positions is not None and len(prompt_ids) + len(answer_ids) > max_positions:
        raise ValueError("Prompt ve cevap model bağlam sınırını aşıyor.")
    full_ids = prompt_ids + answer_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=DEVICE)

    outputs = model(
        input_ids=input_ids,
        output_hidden_states=include_hidden_state or (include_token_details and USE_HIDDEN_STATES),
        return_dict=True,
        use_cache=False,
    )

    start = len(prompt_ids) - 1
    end = start + len(answer_ids)
    logits = outputs.logits[0, start:end, :].float()
    if not torch.isfinite(logits).all():
        raise ValueError("Model sonlu olmayan cevap logitleri üretti.")

    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    targets = torch.tensor(answer_ids, dtype=torch.long, device=DEVICE)
    selected = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    top2 = probs.topk(2, dim=-1).values

    token_nll = (-selected).cpu().tolist()
    token_entropy = entropy.cpu().tolist()
    token_probs = selected.exp().cpu().tolist()
    top1_probs = top2[:, 0].cpu().tolist()
    margins = (top2[:, 0] - top2[:, 1]).cpu().tolist()
    gini = (1.0 - (probs ** 2).sum(dim=-1)).cpu().tolist()

    nll_avg = mean(token_nll)
    entropy_avg = mean(token_entropy)
    prompt_nll = None

    if len(prompt_ids) > 1:
        prompt_logits = outputs.logits[0, :len(prompt_ids) - 1, :].float()
        prompt_targets = input_ids[0, 1:len(prompt_ids)]
        prompt_nll = F.cross_entropy(prompt_logits, prompt_targets).item()
        if not math.isfinite(prompt_nll):
            raise ValueError("Model sonlu olmayan prompt NLL üretti.")

    answer_tokens = tokenizer.convert_ids_to_tokens(answer_ids)
    critical_nlls = [
        token_nll[i]
        for i, token in enumerate(answer_tokens)
        if token and (any(c.isdigit() for c in token) or token[0].isupper())
    ]
    critical_count = len(critical_nlls)

    signals = {
        "NLL_avg": nll_avg,
        "NLL_max": max(token_nll),
        "NLL_min": min(token_nll),
        "avg_ent": entropy_avg,
        "max_ent": max(token_entropy),
        "NLL_std": torch.tensor(token_nll).std(unbiased=False).item(),
        "perplexity": math.exp(min(nll_avg, 50)),
        "geo_mean_prob": math.exp(-nll_avg),
        "min_token_prob": min(token_probs),
        "low_conf_token_ratio": mean([float(p < LOW_CONF_PROB) for p in token_probs]),
        "avg_top1_prob": mean(top1_probs),
        "avg_margin": mean(margins),
        "avg_gini": mean(gini),
        "first_token_entropy": token_entropy[0],
        "first_token_nll": token_nll[0],
        "surprise_excess": nll_avg - entropy_avg,
        "critical_token_nll_avg": mean(critical_nlls) if critical_count else None,
        "critical_token_ratio": critical_count / len(answer_ids),
        "prompt_nll_avg": prompt_nll,
        "token_count": len(answer_ids),
    }

    hidden_state_vector = None
    hidden_state_token_count = 0

    if include_hidden_state:
        if not USE_HIDDEN_STATES:
            raise RuntimeError("Hidden-state çıkarımı kapalı.")
        hidden_states = getattr(outputs, "hidden_states", None)
        if not hidden_states:
            raise RuntimeError(
                "Model output_hidden_states=True isteğine rağmen hidden_states döndürmedi. "
                "Bu mimari AutoModelForCausalLM üzerinden desteklenmiyor olabilir."
            )

        # Son katman: [batch, prompt+answer, model_dim].
        # Logit konumu bir önceki token olduğu için start=P-1 idi;
        # hidden state ise cevabın kendi token konumlarından P:P+L alınır.
        last_layer = hidden_states[-1]
        hidden_start = len(prompt_ids)
        hidden_end = hidden_start + len(answer_ids)
        token_states = last_layer[0, hidden_start:hidden_end, :].float()

        if token_states.shape[0] != len(answer_ids):
            raise RuntimeError(
                "Hidden-state/token hizalaması başarısız: "
                f"{token_states.shape[0]} vektör, {len(answer_ids)} cevap tokenı."
            )

        if HIDDEN_STATE_POOLING != "mean":
            raise ValueError("Bu sürümde HIDDEN_STATE_POOLING yalnızca 'mean' olabilir.")

        # [answer_tokens, model_dim] -> [model_dim]
        pooled = token_states.mean(dim=0)
        if not torch.isfinite(pooled).all():
            raise ValueError("Model sonlu olmayan hidden state üretti.")
        hidden_state_vector = pooled.detach().cpu().tolist()
        hidden_state_token_count = int(token_states.shape[0])

        if model_hidden_size is not None and len(hidden_state_vector) != model_hidden_size:
            raise RuntimeError(
                "Config hidden size ile gerçek hidden-state boyutu uyuşmuyor: "
                f"config={model_hidden_size}, actual={len(hidden_state_vector)}"
            )

    token_records = []
    resolved_token_layer = None
    token_hidden_vectors = None
    if include_token_details:
        if USE_HIDDEN_STATES:
            all_states = getattr(outputs, "hidden_states", None)
            layer = TOKEN_HIDDEN_LAYER if token_hidden_layer is None else token_hidden_layer
            if not all_states or type(layer) is not int or not -len(all_states) <= layer < len(all_states):
                raise ValueError("Token probe hidden katmanı model çıktısında bulunamadı.")
            resolved_token_layer = layer % len(all_states)
            token_hidden = all_states[layer][0, len(prompt_ids):len(full_ids), :].float()
            if token_hidden.shape[0] != len(answer_ids) or not torch.isfinite(token_hidden).all():
                raise ValueError("Token hidden-state hizalaması veya sayısal değerleri geçersiz.")
            token_hidden_vectors = token_hidden.cpu().tolist()
        log_vocab = math.log(logits.shape[-1])
        for index, token_id in enumerate(answer_ids):
            token_records.append({
                "index": index, "token_id": token_id, "token": answer_tokens[index],
                # Tek bir tokenın decode'u Unicode byte parçası içerebilir; token_id esastır.
                "text": tokenizer.decode([token_id], skip_special_tokens=False),
                "features": {
                    "nll": token_nll[index], "entropy": token_entropy[index],
                    "entropy_normalized": token_entropy[index] / log_vocab,
                    "selected_probability": token_probs[index], "top1_probability": top1_probs[index],
                    "margin": margins[index], "gini": gini[index],
                    "surprise_excess": token_nll[index] - token_entropy[index],
                },
                "hidden_state": token_hidden_vectors[index] if token_hidden_vectors is not None else None,
                "label": None,
            })

    return {
        "signals": signals,
        "token_records": token_records,
        "token_hidden_layer": resolved_token_layer,
        "hidden_state_vector": hidden_state_vector,
        "hidden_state_token_count": hidden_state_token_count,
        "hidden_state_dim": (
            len(hidden_state_vector) if hidden_state_vector is not None else None
        ),
    }




# ============================================================
#                   MC DROPOUT
# ============================================================

@torch.inference_mode()
def mc_dropout_signals(prompt_ids, answer_ids):
    missing = {"mutual_info_avg": None, "mc_prob_std_avg": None}
    if not USE_MC_DROPOUT or MC_DROPOUT_PASSES < 2:
        return missing
    # Sadece açık Dropout modüllerini aç: BatchNorm ve diğer train davranışları değişmesin.
    # Functional attention dropout bu yöntemle etkinleştirilemiyorsa sinyal mevcut sayılmaz.
    dropout_types = (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d,
                     torch.nn.Dropout3d, torch.nn.AlphaDropout, torch.nn.FeatureAlphaDropout)
    modules = list(model.modules())
    dropout = [module for module in modules if isinstance(module, dropout_types) and module.p > 0]
    if not dropout or not prompt_ids or not answer_ids:
        return missing
    states = [(module, module.training) for module in modules]
    input_ids = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=DEVICE)
    target = torch.tensor(answer_ids, dtype=torch.long, device=DEVICE)
    start = len(prompt_ids) - 1
    average = entropy_sum = selected_mean = selected_m2 = None
    try:
        model.eval()
        for module in dropout:
            module.train()
        for count in range(1, MC_DROPOUT_PASSES + 1):
            output = model(input_ids=input_ids, use_cache=False, return_dict=True)
            logits = output.logits[0, start:start + len(answer_ids), :].float()
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
            selected = probs.gather(-1, target[:, None]).squeeze(-1)
            if average is None:
                average, entropy_sum = probs.clone(), entropy.clone()
                selected_mean, selected_m2 = selected.clone(), torch.zeros_like(selected)
            else:
                average.add_((probs - average) / count)
                entropy_sum.add_(entropy)
                delta = selected - selected_mean
                selected_mean.add_(delta / count)
                selected_m2.add_(delta * (selected - selected_mean))
            del output, logits, probs
    finally:
        for module, training in states:
            module.training = training
    predictive_entropy = -(average * average.clamp_min(1e-12).log()).sum(dim=-1)
    mutual_info = (predictive_entropy - entropy_sum / MC_DROPOUT_PASSES).clamp_min(0)
    return {
        "mutual_info_avg": mutual_info.mean().item(),
        "mc_prob_std_avg": (selected_m2.clamp_min(0) / (MC_DROPOUT_PASSES - 1)).sqrt().mean().item(),
    }


@torch.inference_mode()
def self_evaluation(question, answer):
    if not USE_SELF_EVALUATION:
        return None
    text = (f"Question: {question}\nProposed answer: {answer}\n"
            "Is the proposed answer true or false?\nThe proposed answer is:")
    prefix = tokenizer.encode(text, add_special_tokens=False)
    true_sequences = {tuple(tokenizer.encode(word, add_special_tokens=False))
                      for word in (" true", " True", " TRUE")}
    false_sequences = {tuple(tokenizer.encode(word, add_special_tokens=False))
                       for word in (" false", " False", " FALSE")}
    true_sequences.discard(())
    false_sequences.discard(())
    if not prefix or not true_sequences or not false_sequences or true_sequences & false_sequences:
        return None
    # Etiketin ilk tokenı yerine TÜM token dizisinin koşullu log-olasılığı.
    reserve = max(map(len, true_sequences | false_sequences))
    if max_positions is not None:
        if reserve >= max_positions:
            return None
        prefix = prefix[-(max_positions - reserve):]
    def class_log_probability(sequences):
        scores = []
        for sequence in sorted(sequences):
            ids = torch.tensor([prefix + list(sequence)], dtype=torch.long, device=DEVICE)
            output = model(input_ids=ids, use_cache=False, return_dict=True)
            logits = output.logits[0, len(prefix)-1:len(prefix)+len(sequence)-1].float()
            targets = torch.tensor(sequence, dtype=torch.long, device=DEVICE)
            scores.append(logits.log_softmax(-1).gather(-1, targets[:, None]).sum())
        return torch.logsumexp(torch.stack(scores), dim=0)
    scores = torch.stack([class_log_probability(true_sequences), class_log_probability(false_sequences)])
    if not torch.isfinite(scores).all():
        return None
    return scores.softmax(0)[0].item()


def semantic_signals(texts, main_text):

    if not texts:
        raise ValueError("Örnek cevap bulunamadı.")

    # Centroid kümelemesinin girdi permütasyonundan etkilenmesini önle.
    texts = sorted(texts)
    embedder = load_embedding_model()

    embeddings = embedder.encode(
        [main_text] + texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).cpu().float()

    main_emb = embeddings[0]
    sample_emb = embeddings[1:]

    count = len(sample_emb)

    similarities = (sample_emb @ sample_emb.T).clamp(-1, 1)

    if count > 1:

        pair_values = [
            similarities[i, j].item()
            for i in range(count)
            for j in range(i + 1, count)
        ]

        self_similarity = mean(pair_values)

        disagreement = clamp(
            (1.0 - self_similarity) / 2.0
        )

    else:

        self_similarity = None
        disagreement = None

    greedy_similarity = float(
        (sample_emb @ main_emb).clamp(-1, 1).mean().item()
    )

    # Basit anlamsal kümeleme.
    clusters = []

    for i in range(count):

        vector = sample_emb[i]

        best_cluster = None
        best_similarity = -2

        for j, members in enumerate(clusters):

            centroid = F.normalize(
                sample_emb[members].mean(dim=0),
                dim=0,
            )

            similarity = torch.dot(
                vector,
                centroid,
            ).item()

            if similarity > best_similarity:

                best_similarity = similarity
                best_cluster = j

        if (
            best_cluster is not None
            and best_similarity >= SEMANTIC_CLUSTER_THRESHOLD
        ):

            clusters[best_cluster].append(i)

        else:

            clusters.append([i])

    sizes = [len(c) for c in clusters]

    probabilities = [s / count for s in sizes]

    entropy = -sum(
        p * math.log(p)
        for p in probabilities
        if p > 0
    )

    normalized_entropy = (
        entropy / math.log(count)
        if count > 1 else None
    )

    return {

        "semantic_entropy": entropy if count > 1 else None,

        "semantic_entropy_normalized": normalized_entropy,

        "dominant_cluster_ratio": max(sizes) / count if count > 1 else None,

        "answer_disagreement": disagreement,

        "self_similarity": self_similarity,

        "greedy_sample_similarity": greedy_similarity,

        "greedy_sample_distance": 1.0 - greedy_similarity,

        "semantic_cluster_count": len(clusters),

        "semantic_cluster_sizes": sizes,
    }


def lexical_signals(texts):

    if len(texts) < 2:

        return {
            "lexical_jaccard": None,
            "lexical_sequence_ratio": None,
            "exact_match_ratio": None,
            "distinct_answer_ratio": None,
        }

    import difflib

    word_lists = [words(t) for t in texts]

    jaccards = []
    ratios = []

    for i in range(len(texts)):

        for j in range(i + 1, len(texts)):

            a = set(word_lists[i])
            b = set(word_lists[j])

            union = a | b

            jaccards.append(
                len(a & b) / len(union) if union else 1.0
            )

            ratios.append(
                difflib.SequenceMatcher(
                    None,
                    " ".join(word_lists[i]),
                    " ".join(word_lists[j]),
                ).ratio()
            )

    counts = {}

    for text in texts:

        key = " ".join(words(text))

        counts[key] = counts.get(key, 0) + 1

    return {

        "lexical_jaccard": mean(jaccards),

        "lexical_sequence_ratio": mean(ratios),

        "exact_match_ratio": max(counts.values()) / len(texts),

        "distinct_answer_ratio": (
            (len(counts) - 1) / (len(texts) - 1)
        ),
    }


def repetition_rate(ids, n=2):

    if len(ids) < n + 1:
        return 0.0

    grams = [
        tuple(ids[i:i+n])
        for i in range(len(ids) - n + 1)
    ]

    return 1.0 - len(set(grams)) / len(grams)


# ============================================================
#                 ANA CEVAP ÜRETİMİ
# ============================================================

@torch.inference_mode()
def answer_with_signals(prompt, token_calibrator=None, token_feature_provider=None):
    if not prompt.strip():
        raise ValueError("Prompt boş olamaz.")

    if type(NUM_SAMPLES) is not int or NUM_SAMPLES < 0:
        raise ValueError("NUM_SAMPLES negatif olmayan tamsayı olmalı.")
    if DO_SAMPLE and (not math.isfinite(TEMPERATURE) or TEMPERATURE <= 0 or not 0 < TOP_P <= 1):
        raise ValueError("Sampling için temperature > 0 ve 0 < top_p <= 1 gerekli.")
    encoded = tokenize_prompt(prompt)
    prompt_ids = encoded["input_ids"][0].cpu().tolist()
    prompt_len = encoded["input_ids"].shape[1]

    greedy = model.generate(
        **encoded,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=(getattr(getattr(model, "generation_config", None), "eos_token_id", None)
                      or tokenizer.eos_token_id),
    )
    main_ids = trim_generated_ids(greedy[0][prompt_len:].cpu().tolist())
    main_text = tokenizer.decode(main_ids, skip_special_tokens=True).strip()

    samples = []
    for _ in range(NUM_SAMPLES):
        generated = model.generate(
            **encoded,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            **({"temperature": TEMPERATURE, "top_p": TOP_P} if DO_SAMPLE else {}),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=(getattr(getattr(model, "generation_config", None), "eos_token_id", None)
                      or tokenizer.eos_token_id),
        )
        ids = trim_generated_ids(generated[0][prompt_len:].cpu().tolist())
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        if ids and text:
            samples.append({"ids": ids, "text": text})

    if not main_text or not main_ids:
        if not samples:
            raise RuntimeError("Model boş cevap üretti.")
        main_ids = samples[0]["ids"]
        main_text = samples[0]["text"]


    main_score = score_answer(
        prompt_ids, main_ids, include_hidden_state=USE_HIDDEN_STATES, include_token_details=True,
        token_hidden_layer=(token_calibrator["hidden_layer"]
                            if token_calibrator and token_calibrator["hidden_dim"] else TOKEN_HIDDEN_LAYER),
    )
    signals = dict(main_score["signals"])
    signals.update(text_signals(prompt, main_text))
    main_score["token_records"] = enrich_token_records(main_score["token_records"],
        extra_features=token_text_signals(prompt, main_score["token_records"]))

    if samples:
        signals.update(semantic_signals([sample["text"] for sample in samples], main_text))
    signals.update(lexical_signals([sample["text"] for sample in samples]))
    signals.update(mc_dropout_signals(prompt_ids, main_ids))
    signals["self_eval_p_true"] = self_evaluation(prompt, main_text)
    signals["repetition_rate_bigram"] = repetition_rate(main_ids, 2)
    signals["repetition_rate_trigram"] = repetition_rate(main_ids, 3)

    # Alternatif cevapların NLL'si hesaplanırken gereksiz hidden-state
    # tensörlerini GPU belleğinde üretmiyoruz.
    sample_nlls = [
        score_answer(prompt_ids, sample["ids"], include_hidden_state=False)["signals"]["NLL_avg"]
        for sample in samples
    ]
    signals["sample_mean_NLL_avg"] = mean(sample_nlls) if sample_nlls else None

    # Token-local signals + all available numeric answer-level context signals.
    # Lists (e.g. semantic_cluster_sizes) are metadata, not scalar features.
    context_signals = {name: value for name, value in signals.items()
                       if value is None or finite_number(value)}
    extra_features = (token_feature_provider(prompt, main_text, main_score["token_records"], dict(signals))
                      if token_feature_provider is not None else None)
    main_score["token_records"] = enrich_token_records(
        main_score["token_records"], context_signals, extra_features,
    )
    token_scores = score_tokens(
        main_score["token_records"], token_calibrator, source_model=loaded_model_name,
        source_revision=model_revision, hidden_layer=main_score["token_hidden_layer"],
    )

    hidden_vector = main_score["hidden_state_vector"]
    hidden_info = {
        "enabled": hidden_vector is not None,
        "layer": "last_transformer_layer" if hidden_vector is not None else None,
        "pooling": HIDDEN_STATE_POOLING,
        "token_count": main_score["hidden_state_token_count"],
        "model_dim": main_score["hidden_state_dim"],
    }

    return {
        "answer": main_text,
        "sample_answers": [sample["text"] for sample in samples],
        "token_records": main_score["token_records"],
        "token_hidden_layer": main_score["token_hidden_layer"],
        "token_scores": token_scores,
        "token_score_summary": {
            "count": len(token_scores),
            "mean": mean([item["hallucination_score"] for item in token_scores]),
            "max": max(item["hallucination_score"] for item in token_scores),
            "score_kind": token_scores[0]["score_kind"],
            "interpretation": "token_suspicion_not_answer_probability",
        },
        "signals": signals,
        "hidden_state_vector": hidden_vector,
        "hidden_state_info": hidden_info,
    }




# ============================================================
#                 ÖZELLİK ÇIKARIMI (TÜM SİNYALLER)
# ============================================================

def transform_signal(name, value):
    # Sinyali regresyon için sayıya çevirir. Geçersiz/eksik -> None.

    if value is None:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(value):
        return None

    transform = SIGNAL_TRANSFORMS.get(name)

    if transform is not None:
        value = transform(value)

    return value


def hidden_projection_feature_names(projection_dim):
    return [f"hidden_state_proj:{i}" for i in range(projection_dim)]


def all_feature_names(projection_dim):
    return list(FEATURE_NAMES) + hidden_projection_feature_names(projection_dim)


def create_hidden_projection(input_dim, output_dim=None):
    """Ham model_dim vektörünü sabit boyuta indiren deterministik matris."""
    if input_dim <= 0:
        raise ValueError("Hidden-state giriş boyutu pozitif olmalı.")

    output_dim = min(
        int(HIDDEN_STATE_PROJECTION_DIM if output_dim is None else output_dim),
        int(input_dim),
    )
    if output_dim <= 0:
        raise ValueError("Hidden-state projeksiyon boyutu pozitif olmalı.")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(HIDDEN_STATE_PROJECTION_SEED)
    projection = torch.randn(
        input_dim,
        output_dim,
        generator=generator,
        dtype=torch.float32,
    ) / math.sqrt(output_dim)
    return projection


def project_hidden_state(hidden_state_vector, projection):
    if hidden_state_vector is None:
        return None

    vector = torch.as_tensor(hidden_state_vector, dtype=torch.float32, device="cpu")
    matrix = (
        projection.detach().cpu().float()
        if torch.is_tensor(projection)
        else torch.tensor(projection, dtype=torch.float32)
    )

    if vector.ndim != 1:
        raise ValueError("Pooled hidden state tek boyutlu bir vektör olmalı.")
    if matrix.ndim != 2 or vector.shape[0] != matrix.shape[0]:
        raise ValueError(
            "Hidden-state/projeksiyon boyutu uyuşmuyor: "
            f"vector={tuple(vector.shape)}, projection={tuple(matrix.shape)}"
        )

    if not torch.isfinite(vector).all() or not torch.isfinite(matrix).all():
        raise ValueError("Hidden-state/projeksiyon NaN veya Inf içeriyor.")
    projected = vector @ matrix
    if not torch.isfinite(projected).all():
        raise ValueError("Hidden-state projeksiyonu sayısal taşmaya yol açtı.")
    return projected.tolist()


def extract_features(
    signals,
    group_scores=None,
    hidden_state_features=None,
    hidden_projection_dim=None,
):
    """Bilinen sinyaller, grup skorları ve projekte hidden-state özellikleri."""
    features = {
        name: transform_signal(name, signals.get(name))
        for name in SIGNAL_NAMES
    }

    group_scores = group_scores or {}
    for group in GROUP_WEIGHTS:
        features[GROUP_PREFIX + group] = group_scores.get(group)

    projection_dim = (
        hidden_projection_dim
        if hidden_projection_dim is not None
        else (len(hidden_state_features) if hidden_state_features is not None
              else HIDDEN_STATE_PROJECTION_DIM)
    )

    for index in range(projection_dim):
        name = f"hidden_state_proj:{index}"
        value = (
            hidden_state_features[index]
            if hidden_state_features is not None and index < len(hidden_state_features)
            else None
        )
        features[name] = transform_signal(name, value)

    return features


def selected_feature_names(hidden_projection_dim=None):
    if CALIBRATOR_FEATURE_SET != "all":
        raise ValueError(
            'Hidden-state v4 sürümünde CALIBRATOR_FEATURE_SET = "all" olmalı. '
            '"groups" seçeneği ham sinyalleri ve hidden-state özelliklerini dışarıda bırakır.'
        )

    projection_dim = HIDDEN_STATE_PROJECTION_DIM if hidden_projection_dim is None else hidden_projection_dim
    return all_feature_names(projection_dim)


# ============================================================
#              DİNAMİK ÖZELLİK KEŞFİ / MASKELEME
# ============================================================

def detect_numeric_feature_columns(columns, rows):
    """Label/prompt/answer/metadata dışındaki sayısal CSV sütunlarını keşfeder."""
    excluded = {str(name).strip().lower() for name in CSV_NON_FEATURE_COLUMNS}
    excluded.update(name.lower() for name in (CSV_LABEL_COLUMN, CSV_QUESTION_COLUMN,
                    CSV_ANSWER_COLUMN, CSV_SAMPLES_COLUMN, CSV_VOCAB_COLUMN,
                    HIDDEN_STATE_COLUMN, MODEL_COLUMN, MODEL_REVISION_COLUMN))
    excluded.update(name.lower() for name in CSV_EXCLUDED_FEATURE_COLUMNS)
    if CSV_FEATURE_COLUMNS is not None:
        missing = set(CSV_FEATURE_COLUMNS) - set(columns)
        forbidden = [name for name in CSV_FEATURE_COLUMNS if name.lower() in excluded]
        if missing or forbidden:
            raise ValueError(f"Özellik listesinde eksik/yasak sütun var: {sorted(missing)}, {forbidden}")
        columns = [name for name in columns if name in CSV_FEATURE_COLUMNS]
    result = []
    for column in columns:
        name = str(column).strip()
        if not name or name.lower() in excluded:
            continue
        # Hidden state JSON vektörü ayrı ve blok halinde işlenir.
        if name == HIDDEN_STATE_COLUMN:
            continue
        # Bir sütun en az bir satırda sayısal değer taşıyorsa özellik sayılır.
        if any(parse_float(row.get(name)) is not None for row in rows):
            result.append(name)
    return result


def feature_group_key(name):
    """Maskelenirken hidden-state projeksiyonunun tek grup kalmasını sağlar."""
    if name.startswith("hidden_state_proj:"):
        return "__hidden_state_block__"
    return name


def feature_group_index(names):
    groups = []
    group_to_index = {}
    result = []
    for name in names:
        key = feature_group_key(name)
        if key not in group_to_index:
            group_to_index[key] = len(groups)
            groups.append(key)
        result.append(group_to_index[key])
    return result, groups


GROUP_DEPENDENCIES = {
    "semantic_consistency": ("semantic_entropy_normalized", "dominant_cluster_ratio", "answer_disagreement", "greedy_sample_distance"),
    "lexical_consistency": ("lexical_jaccard", "lexical_sequence_ratio", "distinct_answer_ratio"),
    "token_uncertainty": ("avg_ent", "max_ent", "avg_top1_prob", "avg_margin", "low_conf_token_ratio"),
    "likelihood_surprise": ("NLL_avg", "NLL_max", "min_token_prob", "NLL_std", "critical_token_nll_avg"),
    "epistemic_uncertainty": ("mutual_info_avg", "mc_prob_std_avg"),
    "answer_quality": ("self_eval_p_true", "repetition_rate_bigram", "repetition_rate_trigram"),
    "input_ood": ("prompt_nll_avg",),
}


@lru_cache(maxsize=32)
def masking_layout(names):
    indices, groups = feature_group_index(names)
    members = tuple(tuple(i for i, group in enumerate(indices) if group == j)
                    for j in range(len(groups)))
    lookup = {name: i for i, name in enumerate(names)}
    dependencies = tuple((lookup[GROUP_PREFIX + group], tuple(lookup[name] for name in sources if name in lookup))
                         for group, sources in GROUP_DEPENDENCIES.items() if GROUP_PREFIX + group in lookup)
    return members, dependencies


def mask_row(base, members, dependencies, rng, keep_count):
    present = [j for j, indices in enumerate(members) if any(base[i] for i in indices)]
    if not present:
        return list(base)
    chosen = rng.sample(present, min(keep_count, len(present)))
    result = [0.0] * len(base)
    for group in chosen:
        for i in members[group]:
            result[i] = base[i]
    for index, sources in dependencies:
        if any(base[source] and not result[source] for source in sources):
            result[index] = 0.0
    if not any(result):
        # Yalnızca türetilmiş bir grup seçildiyse en az bir bağımsız kaynak tut.
        dependent = {index for index, sources in dependencies if any(base[i] for i in sources)}
        independent = [j for j in present if not any(i in dependent for i in members[j])]
        for i in members[rng.choice(independent or present)]:
            result[i] = base[i]
    return result


def random_availability_mask(base_mask, names, rng):
    if not RANDOM_SIGNAL_MASKING:
        return base_mask.clone()
    members, dependencies = masking_layout(tuple(names))
    rows = base_mask.detach().cpu().tolist()
    result = []
    for base in rows:
        count = sum(any(base[i] for i in group) for group in members)
        if not count:
            result.append(base)
            continue
        low = min(MASKING_MIN_KEEP_GROUPS, count)
        high = count if MASKING_MAX_KEEP_GROUPS is None else min(MASKING_MAX_KEEP_GROUPS, count)
        result.append(mask_row(base, members, dependencies, rng, rng.randint(low, max(low, high))))
    return torch.tensor(result, dtype=base_mask.dtype, device=base_mask.device)


def randomly_mask_feature_dict(features, names, keep_groups, rng):
    members, dependencies = masking_layout(tuple(names))
    base = [float(parse_float(features.get(name)) is not None) for name in names]
    selected = mask_row(base, members, dependencies, rng, max(1, int(keep_groups)))
    result = dict(features)
    for name, available in zip(names, selected):
        if not available:
            result[name] = None
    return result


def build_dynamic_feature_dict(signals, group_scores, projected_hidden, feature_names):
    """Eğitim satırını calibrator'ın keşfedilmiş özellik sırasına göre kurar."""
    values = {}
    for name, value in signals.items():
        values[name] = transform_signal(name, value)
    for group, value in (group_scores or {}).items():
        values[GROUP_PREFIX + group] = transform_signal(GROUP_PREFIX + group, value)
    if projected_hidden is not None:
        for index, value in enumerate(projected_hidden):
            values[f"hidden_state_proj:{index}"] = transform_signal(
                f"hidden_state_proj:{index}", value
            )
    return {name: values.get(name) for name in feature_names}




# ============================================================
#                 FORMÜL / GRUP SKORLARI
# ============================================================

def calculate_group_scores(signals, vocab_size):

    signals = {name: parse_float(value) for name, value in signals.items()}
    if not isinstance(vocab_size, (int, float)) or not math.isfinite(vocab_size) or vocab_size < 2:
        raise ValueError("vocab_size en az 2 olan sonlu bir sayı olmalı.")
    log_vocab = math.log(vocab_size)

    def rel(value):

        return None if value is None else value / log_vocab

    def inv(value):

        return None if value is None else 1.0 - value

    specifications = {

        "semantic_consistency": [

            (signals.get("semantic_entropy_normalized"), 0, 1),

            (inv(signals.get("dominant_cluster_ratio")), 0, 0.8),

            (signals.get("answer_disagreement"), 0, 0.4),

            (signals.get("greedy_sample_distance"), 0, 0.7),
        ],

        "lexical_consistency": [

            (inv(signals.get("lexical_jaccard")), 0, 1),

            (inv(signals.get("lexical_sequence_ratio")), 0, 1),

            (signals.get("distinct_answer_ratio"), 0, 1),
        ],

        "token_uncertainty": [

            (rel(signals.get("avg_ent")), 0.05, 0.5),

            (rel(signals.get("max_ent")), 0.15, 0.8),

            (inv(signals.get("avg_top1_prob")), 0.1, 0.8),

            (inv(signals.get("avg_margin")), 0.2, 0.9),

            (signals.get("low_conf_token_ratio"), 0, 0.6),
        ],

        "likelihood_surprise": [

            (rel(signals.get("NLL_avg")), 0.03, 0.4),

            (rel(signals.get("NLL_max")), 0.1, 0.75),

            (inv(signals.get("min_token_prob")), 0.5, 0.99),

            (signals.get("NLL_std"), 0, 2.5),

            (rel(signals.get("critical_token_nll_avg")), 0.05, 0.5),
        ],

        "epistemic_uncertainty": [

            (signals.get("mutual_info_avg"), 0, 0.5),

            (signals.get("mc_prob_std_avg"), 0, 0.25),
        ],

        "answer_quality": [

            (inv(signals.get("self_eval_p_true")), 0, 1),

            (signals.get("repetition_rate_bigram"), 0, 0.5),

            (signals.get("repetition_rate_trigram"), 0, 0.5),
        ],

        "input_ood": [

            (rel(signals.get("prompt_nll_avg")), 0.3, 0.7),
        ],
    }

    group_scores = {}

    for group, values in specifications.items():

        risks = []

        for value, low, high in values:

            risk = scale(value, low, high)

            if risk is not None:
                risks.append(risk)

        if risks:
            group_scores[group] = mean(risks)

    if not group_scores:
        raise ValueError("Kullanılabilir sinyal bulunamadı.")

    return group_scores, composite_from_groups(group_scores)


def composite_from_groups(group_scores):

    if not group_scores:
        return None

    used_weight = sum(
        GROUP_WEIGHTS[g]
        for g in group_scores
    )

    return sum(
        GROUP_WEIGHTS[g] * score
        for g, score in group_scores.items()
    ) / used_weight


# ============================================================
#                   RİSK TAHMİNİ
# ============================================================

def calibrator_terms(features, calibrator):
    """Değer ve availability maskesi katkılarını birlikte hesaplar."""
    validate_calibrator_numbers(calibrator)
    names = calibrator.get("features")
    if not isinstance(names, list):
        raise ValueError("Calibrator özellik listesi bulunamadı.")

    value_weights = calibrator.get("weights", [])
    mask_weights = calibrator.get("mask_weights", [])
    means = calibrator.get("means", [])
    stds = calibrator.get("stds", [])
    if not all(len(items) == len(names) for items in (value_weights, mask_weights, means, stds)):
        raise ValueError("Calibrator ağırlık/ortalama/std boyutları uyuşmuyor.")

    clip = calibrator.get("clip", FEATURE_CLIP)
    logit = float(calibrator["bias"])
    terms = {}
    availability = {}

    for index, name in enumerate(names):
        value = features.get(name)
        is_available = (
            value is not None
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        )
        availability[name] = bool(is_available)

        if is_available:
            z = clamp(
                (float(value) - means[index]) / max(stds[index], 1e-8),
                -clip,
                clip,
            )
        else:
            # Availability biti 0; standardize edilmiş değer de 0 olarak verilir.
            z = 0.0

        value_term = value_weights[index] * z
        mask_term = mask_weights[index] * float(is_available)
        term = value_term + mask_term
        terms[name] = term
        logit += term

    if not math.isfinite(logit):
        raise ValueError("Calibrator logit hesabında sayısal taşma oluştu.")
    return logit, terms, availability


def predict_calibrator(features, calibrator):

    logit, _, _ = calibrator_terms(features, calibrator)

    return sigmoid(logit)


def estimate_hallucination_percent(
    signals,
    vocab_size,
    calibrator=None,
    hidden_state_vector=None,
    source_model=None,
    source_revision=None,
):
    """Eksik scalar/hidden özellikleri availability maskesiyle skorlar."""
    if calibrator is not None and calibrator.get("answer_signal_profile") == ANSWER_SIGNAL_PROFILE:
        # Keep derived group definitions identical to those seen during training,
        # even when live generation provides additional, untrained signals.
        signals = {name: signals.get(name) for name in calibrator["signal_columns"]}
    try:
        group_scores, composite = calculate_group_scores(signals, vocab_size)
    except ValueError:
        if calibrator is None:
            raise
        group_scores, composite = {}, None

    top_contributors = None
    hidden_state_used = False
    available_count = 0
    total_count = 0

    if calibrator is not None:
        feature_names = calibrator["features"]
        hidden_names = [
            name for name in feature_names
            if re.fullmatch(r"hidden_state_proj:\d+", name)
        ]
        projection_dim = int(calibrator.get("hidden_state_projection_dim", 0) or 0)
        projected_hidden = None

        if hidden_names and hidden_state_vector is not None:
            expected_model = calibrator.get("hidden_state_model")
            expected_revision = calibrator.get("hidden_state_model_revision")
            actual_model = source_model or loaded_model_name
            actual_revision = source_revision or model_revision or "unknown"
            if expected_model != "unknown" and actual_model != expected_model:
                raise ValueError(f"Hidden-state model kimliği uyuşmuyor: {actual_model!r} != {expected_model!r}.")
            if expected_revision and expected_revision != "unknown" and actual_revision != expected_revision:
                raise ValueError(
                    "Model revision calibrator ile uyuşmuyor. "
                    f"Calibrator revision: {expected_revision}; kullanım revision: {actual_revision}."
                )
            expected_dim = int(calibrator.get("hidden_state_dim", 0) or 0)
            if len(hidden_state_vector) != expected_dim:
                raise ValueError(
                    f"Hidden-state boyutu uyuşmuyor: model={len(hidden_state_vector)}, "
                    f"calibrator={expected_dim}."
                )
            projection = torch.tensor(
                calibrator["hidden_state_projection"], dtype=torch.float32
            )
            projected_hidden = project_hidden_state(hidden_state_vector, projection)
            hidden_state_used = True

        features = build_dynamic_feature_dict(signals, group_scores, projected_hidden, feature_names)
        logit, terms, availability = calibrator_terms(features, calibrator)
        probability = sigmoid(logit)
        method = "masked_logistic_regression_v4"
        available_count = sum(availability.values())
        total_count = len(availability)
        if available_count == 0:
            raise ValueError(
                "Calibrator'ın beklediği özelliklerden hiçbiri mevcut değil. "
                "Bu model/veri kaynağı için en az bir ortak sinyal sağlanmalı."
            )

        ranked = sorted(terms.items(), key=lambda item: abs(item[1]), reverse=True)
        top_contributors = [
            {"feature": name, "logit_contribution": round(term, 4)}
            for name, term in ranked[:10]
            if abs(term) > 1e-9
        ]
    else:
        if composite is None:
            raise ValueError("Formül skoru için kullanılabilir grup sinyali yok.")
        logit = CAL_SLOPE * (composite - CAL_MIDPOINT)
        probability = sigmoid(logit)
        method = "heuristic_sigmoid_without_hidden_state"

    percent = probability * 100
    if percent < 25:
        level = "düşük"
    elif percent < 50:
        level = "orta"
    elif percent < 75:
        level = "yüksek"
    else:
        level = "çok yüksek"

    report = {
        "hallucination_percent": round(percent, 2),
        "probability": round(probability, 5),
        "risk_level": level,
        "composite_risk": round(composite, 4) if composite is not None else None,
        "group_scores": group_scores,
        "calibration_method": method,
        "hidden_state_used": hidden_state_used,
        "score_interpretation": ("learned_risk_estimate" if calibrator is not None else "uncalibrated_heuristic"),
        "factual_verification_performed": False,
        "available_features": available_count if calibrator is not None else None,
        "total_calibrator_features": total_count if calibrator is not None else None,
        "feature_coverage": (
            round(available_count / total_count, 4) if total_count else None
        ),
        "missing_feature_count": (
            total_count - available_count if calibrator is not None else None
        ),
    }

    if calibrator is not None:
        report["trained_feature_count"] = len(calibrator["features"])
        report["hidden_state_projection_dim"] = calibrator.get("hidden_state_projection_dim", 0)
        report["hidden_state_model_dim"] = calibrator.get("hidden_state_dim")

    if top_contributors is not None:
        report["top_contributors"] = top_contributors

    return report


# ============================================================
#                   CALIBRATOR EĞİTİMİ
# ============================================================

def fit_calibrator(features_list, labels, verbose=True, names=None):
    """Mask-aware logistic regression + per-epoch random feature-subset training."""
    if len(features_list) != len(labels) or not features_list:
        raise ValueError("Veri boyutları hatalı.")
    if set(labels) != {0, 1}:
        raise ValueError("Eğitim etiketleri yalnızca 0 ve 1 olmalı; iki sınıf da gerekli.")
    if (type(CALIBRATOR_EPOCHS) is not int or CALIBRATOR_EPOCHS < 1
            or not math.isfinite(CALIBRATOR_LR) or CALIBRATOR_LR <= 0
            or not math.isfinite(CALIBRATOR_L2) or CALIBRATOR_L2 < 0
            or not math.isfinite(FEATURE_CLIP) or FEATURE_CLIP <= 0):
        raise ValueError("Epoch, öğrenme hızı, L2 veya clip ayarı geçersiz.")
    if (type(MASKING_MIN_KEEP_GROUPS) is not int or MASKING_MIN_KEEP_GROUPS < 1
            or MASKING_MAX_KEEP_GROUPS is not None and
            (type(MASKING_MAX_KEEP_GROUPS) is not int or MASKING_MAX_KEEP_GROUPS < MASKING_MIN_KEEP_GROUPS)):
        raise ValueError("Maskeleme grup sınırları geçersiz.")
    names = list(names) if names is not None else list(dict.fromkeys(
        name for row in features_list for name, value in row.items() if parse_float(value) is not None
    ))
    if len(set(names)) != len(names) or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Özellik isimleri benzersiz ve boş olmayan metinler olmalı.")
    n = len(features_list)
    d = len(names)
    if d == 0:
        raise ValueError("Eğitim için sayısal sinyal/özellik bulunamadı.")

    raw_x = torch.zeros(n, d, dtype=torch.float64)
    base_mask = torch.zeros(n, d, dtype=torch.float64)
    for i, feature_row in enumerate(features_list):
        for j, name in enumerate(names):
            value = feature_row.get(name)
            if value is not None:
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(numeric):
                    raw_x[i, j] = numeric
                    base_mask[i, j] = 1.0

    if not bool(base_mask.any(dim=1).all()):
        raise ValueError("Eğitim satırında hiçbir kullanılabilir özellik yok.")
    counts = base_mask.sum(dim=0)
    never_observed = [names[i] for i in range(d) if counts[i].item() == 0]
    if never_observed:
        raise ValueError(
            "Seçilen özellikler arasında tüm veri setinde boş olanlar var: "
            + ", ".join(never_observed)
        )

    y = torch.tensor(labels, dtype=torch.float64)
    safe_counts = counts.clamp_min(1.0)
    means = (raw_x * base_mask).sum(dim=0) / safe_counts
    variance = (((raw_x - means) ** 2) * base_mask).sum(dim=0) / safe_counts
    stds = variance.sqrt().clamp_min(1e-6)
    if not torch.isfinite(means).all() or not torch.isfinite(stds).all():
        raise ValueError("Eğitim özellikleri standardizasyonda sayısal taşmaya yol açtı.")

    # Gerçek eksiklikte değer sıfıra çekilir; ayrı mask biti bunun eksik olduğunu belirtir.
    normalized = ((raw_x - means) / stds).clamp(-FEATURE_CLIP, FEATURE_CLIP)
    normalized = normalized * base_mask

    value_weights = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    mask_weights = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam(
        [value_weights, mask_weights, bias],
        lr=CALIBRATOR_LR,
    )
    rng = random.Random(MASKING_SEED)

    for epoch in range(CALIBRATOR_EPOCHS):
        optimizer.zero_grad()

        augmented_mask = random_availability_mask(base_mask, names, rng)
        x_values = normalized * augmented_mask
        # availability bits model'e ayrıca verilir.
        x = torch.cat([x_values, augmented_mask], dim=1)
        combined_weights = torch.cat([value_weights, mask_weights])
        logits = x @ combined_weights + bias

        loss = (
            F.binary_cross_entropy_with_logits(logits, y)
            + CALIBRATOR_L2 * (
                value_weights.square().sum() + mask_weights.square().sum()
            )
        )
        if not torch.isfinite(loss):
            raise ValueError("Eğitim kaybı sonlu değil; veri/hiperparametreleri kontrol edin.")
        loss.backward()
        optimizer.step()

        if verbose and (epoch + 1) % 200 == 0:
            print(
                f"[CALIBRATOR] Epoch {epoch + 1} "
                f"Loss: {loss.item():.5f}"
            )

    fitted = {
        "type": "logistic_regression",
        "version": 4,
        "features": names,
        "weights": value_weights.detach().tolist(),
        "mask_weights": mask_weights.detach().tolist(),
        "bias": float(bias.item()),
        "means": means.tolist(),
        "stds": stds.tolist(),
        "clip": FEATURE_CLIP,
        "coverage": (counts / n).tolist(),
        "training_samples": len(labels),
        "label_distribution": {
            "0": labels.count(0),
            "1": labels.count(1),
        },
        "masking": {
            "enabled": bool(RANDOM_SIGNAL_MASKING),
            "min_keep_groups": MASKING_MIN_KEEP_GROUPS,
            "max_keep_groups": MASKING_MAX_KEEP_GROUPS,
            "seed": MASKING_SEED,
            "availability_mask": True,
            "hidden_state_is_one_group": True,
            "derived_group_dependency_masking": True,
        },
    }

    validate_calibrator_numbers(fitted)
    return fitted


def roc_auc(scores, labels):
    # Sıra tabanlı (Mann-Whitney) AUC. None/NaN skorlar atlanır.
    if len(scores) != len(labels) or not set(labels) <= {0, 1}:
        raise ValueError("AUC skor/etiket boyutları veya etiketler geçersiz.")

    pairs = [
        (s, y) for s, y in zip(scores, labels)
        if s is not None and math.isfinite(s)
    ]

    positives = sum(1 for _, y in pairs if y == 1)
    negatives = len(pairs) - positives

    if positives == 0 or negatives == 0:
        return None

    order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])

    ranks = [0.0] * len(pairs)

    i = 0

    while i < len(order):

        j = i

        while (
            j + 1 < len(order)
            and pairs[order[j + 1]][0] == pairs[order[i]][0]
        ):
            j += 1

        average_rank = (i + j) / 2.0 + 1.0

        for k in range(i, j + 1):
            ranks[order[k]] = average_rank

        i = j + 1

    positive_rank_sum = sum(
        ranks[k] for k in range(len(pairs)) if pairs[k][1] == 1
    )

    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def evaluate_calibrator(
    calibrator,
    features_list,
    labels,
    mask_keep_groups=None,
    seed=SEED,
    repeats=1,
):
    """Natural veya sentetik eksik özellik koşulunda doğruluk/AUC ölçer."""
    if not features_list or len(features_list) != len(labels) or not set(labels) <= {0, 1}:
        raise ValueError("Doğrulama veri/etiket boyutları veya etiketler geçersiz.")
    all_probs = []
    all_labels = []
    names = calibrator["features"]

    for repeat in range(max(1, repeats)):
        rng = random.Random(seed + repeat)
        for feature_row in features_list:
            evaluated = feature_row
            if mask_keep_groups is not None:
                evaluated = randomly_mask_feature_dict(
                    feature_row, names, mask_keep_groups, rng
                )
            all_probs.append(predict_calibrator(evaluated, calibrator))
        all_labels.extend(labels)

    accuracy = mean([
        float((probability >= 0.5) == (label == 1))
        for probability, label in zip(all_probs, all_labels)
    ])
    return accuracy, roc_auc(all_probs, all_labels)


def format_metric(value):

    return "n/a" if value is None else f"{value:.4f}"


def signal_statistics(features_list, labels, calibrator):
    """Özellik kapsamı, tekil AUC, değer ağırlığı ve maske ağırlığı."""
    value_weights = dict(zip(calibrator["features"], calibrator["weights"]))
    mask_weights = dict(zip(calibrator["features"], calibrator["mask_weights"]))
    rows = []

    for name in calibrator["features"]:
        values = [feature_row.get(name) for feature_row in features_list]
        present = [value for value in values if value is not None]
        v0 = [value for value, label in zip(values, labels) if value is not None and label == 0]
        v1 = [value for value, label in zip(values, labels) if value is not None and label == 1]
        auc = roc_auc(values, labels)
        rows.append({
            "feature": name,
            "raw": "*" if name in RAW_SIGNALS else "",
            "coverage": round(len(present) / len(values), 4),
            "mean_label0": round(mean(v0), 6) if v0 else None,
            "mean_label1": round(mean(v1), 6) if v1 else None,
            "auc": round(auc, 4) if auc is not None else None,
            "separation": round(max(auc, 1 - auc), 4) if auc is not None else None,
            "weight": round(value_weights.get(name, 0.0), 4),
            "mask_weight": round(mask_weights.get(name, 0.0), 4),
        })
    return rows


def write_signal_report(rows, path):
    fieldnames = [
        "feature", "raw", "coverage", "mean_label0", "mean_label1",
        "auc", "separation", "weight", "mask_weight",
    ]
    ordered = sorted(
        rows,
        key=lambda row: (row["separation"] is None, -(row["separation"] or 0)),
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ordered)
    return ordered


def write_train_features(features_list, labels, feature_names, path):
    """CSV'den otomatik keşfedilen gerçek calibrator girdilerini dışa aktarır."""
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "__feature_space"] + list(feature_names))
        for feature_row, label in zip(features_list, labels):
            writer.writerow([
                label,
                "transformed_v1",
                *[
                    "" if feature_row.get(name) is None else feature_row.get(name)
                    for name in feature_names
                ],
            ])


# ============================================================
#                 CSV OKUMA YARDIMCILARI
# ============================================================

def detect_delimiter(path, use_config=True):

    if use_config and CSV_DELIMITER:
        if CSV_DELIMITER not in (",", ";", "\t"):
            raise ValueError("CSV_DELIMITER virgül, noktalı virgül veya sekme olmalı.")
        return CSV_DELIMITER

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        header = file.readline()

    # Tırnaklı sütun adlarındaki virgül/noktalı virgüller ayraç değildir.
    unquoted = re.sub(r'"(?:[^"]|"")*"', '', header)
    return max([",", ";", "\t"], key=unquoted.count)


def parse_float(raw):

    if raw is None:
        return None

    text = str(raw).strip()

    if not text or text.lower() in ("nan", "none", "null", "na", "n/a"):
        return None

    try:
        value = float(text.replace(",", "."))
    except ValueError:
        return None

    return value if math.isfinite(value) else None


def parse_label(raw):

    if raw is None:
        return None

    text = str(raw).strip().lower()

    if text in ("1", "1.0", "true", "yes", "y", "evet", "hallucination"):
        return 1

    if text in ("0", "0.0", "false", "no", "n", "hayır", "hayir", "correct"):
        return 0

    return None


def parse_sample_answers(raw):
    if raw is None or not str(raw).strip():
        return []
    text = str(raw).strip()
    if text.startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("sample_answers geçerli bir JSON listesi olmalı.") from exc
        if not isinstance(data, list) or any(not isinstance(item, str) for item in data):
            raise ValueError("sample_answers yalnızca metinlerden oluşmalı.")
        return [item.strip() for item in data if item.strip()]
    return [part.strip() for part in text.split(SAMPLE_SEPARATOR) if part.strip()]


def parse_hidden_state(raw):
    # CSV'deki ham pooled hidden-state JSON listesini doğrular.
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        values = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError('hidden_state sütununda geçersiz JSON var.') from exc
    if not isinstance(values, list) or not values:
        raise ValueError('hidden_state sütunu boş olmayan bir JSON listesi olmalı.')
    result = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError('hidden_state içinde sayısal olmayan değer var.') from exc
        if not math.isfinite(number):
            raise ValueError('hidden_state içinde NaN/Inf değer var.')
        result.append(number)
    return result


def signals_from_csv_row(row, signal_columns):
    """Sadece keşfedilmiş sayısal sinyalleri okur; text metadata'yı atlar."""
    signals = {}
    for column in signal_columns:
        signals[column] = parse_float(row.get(column))

    answer = (row.get(CSV_ANSWER_COLUMN) or "").strip()
    samples = parse_sample_answers(row.get(CSV_SAMPLES_COLUMN))
    if samples:
        main_text = answer if answer else samples[0]
        # Örnek cevap metinlerinden türetilebilen sinyaller de otomatik eklenir.
        signals.update(semantic_signals(samples, main_text))
        signals.update(lexical_signals(samples))
    return signals


# ============================================================
#                 EĞİTİM MODU (CSV)
# ============================================================

def train_calibrator_from_csv(max_samples=None, extract_signals=False, signal_cache="artifacts/signals"):
    positive_limit(max_samples)
    outputs = [Path(path).resolve() for path in
               (CALIBRATOR_SAVE_PATH, TRAIN_FEATURES_EXPORT_PATH, SIGNAL_REPORT_PATH) if path]
    if len(set(outputs)) != len(outputs) or Path(TRAIN_CSV_PATH).resolve() in outputs:
        raise ValueError("Girdi CSV ve çıktı dosyalarının yolları birbirinden farklı olmalı.")
    if not 0 <= VALIDATION_FRACTION < 1 or MASKING_EVAL_REPEATS < 1:
        raise ValueError("Doğrulama oranı veya tekrar sayısı geçersiz.")
    if not os.path.isfile(TRAIN_CSV_PATH):
        raise FileNotFoundError(f"CSV bulunamadı: {TRAIN_CSV_PATH}")

    csv.field_size_limit(100_000_000)
    delimiter = detect_delimiter(TRAIN_CSV_PATH)
    columns, rows = read_training_csv(TRAIN_CSV_PATH, delimiter)
    rows = training_partition(rows)

    available_training_rows = sum(parse_label(row.get(CSV_LABEL_COLUMN)) is not None for row in rows)
    if max_samples is not None:
        rows = select_training_rows(rows, sys.modules[__name__], max_samples)
        print(f"[EĞİTİM SINIRI] İlk {len(rows)}/{available_training_rows} etiketli eğitim kaydı")
    if extract_signals:
        if len({parse_label(row.get(CSV_LABEL_COLUMN)) for row in rows if parse_label(row.get(CSV_LABEL_COLUMN)) is not None}) < 2:
            raise ValueError("Seçilen eğitim örneklerinde hem 0 hem 1 etiketi bulunmalı; N değerini artırın.")
        rows = extract_rows(select_training_rows(rows, sys.modules[__name__]), sys.modules[__name__], signal_cache)
        columns = list(dict.fromkeys(key for row in rows for key in row))

    if "__feature_space" in columns or any(name.startswith("hidden_state_proj:") for name in columns):
        raise ValueError("Dönüştürülmüş özellik raporu eğitim girdisi değildir; ham sinyal CSV veya kullanım logunu kullanın.")
    if CSV_LABEL_COLUMN not in columns:
        raise ValueError(f"CSV'de etiket sütunu yok: '{CSV_LABEL_COLUMN}'")

    print("\n========== CSV İLE EĞİTİM BAŞLIYOR ==========")
    print("Dosya:", TRAIN_CSV_PATH)
    print("CSV satır sayısı:", len(rows))

    numeric_columns = detect_numeric_feature_columns(
        columns, [row for row in rows if parse_label(row.get(CSV_LABEL_COLUMN)) is not None]
    )
    detected_signal_columns = [
        name for name in numeric_columns if not name.startswith(GROUP_PREFIX)
    ]
    explicit_group_columns = [
        name for name in numeric_columns if name.startswith(GROUP_PREFIX)
    ]

    if (
        not detected_signal_columns
        and not explicit_group_columns
        and HIDDEN_STATE_COLUMN not in columns
        and CSV_SAMPLES_COLUMN not in columns
    ):
        raise ValueError(
            "CSV'de label/prompt/answer dışında sayısal sinyal sütunu bulunamadı. "
            "En az bir sayısal özellik, sample_answers veya hidden_state sütunu gerekli."
        )

    print(f"Otomatik bulunan sayısal sinyal sütunu: {len(detected_signal_columns)}")
    if detected_signal_columns:
        print("Sinyaller:", ", ".join(detected_signal_columns))
    print(f"Otomatik bulunan grup skoru sütunu: {len(explicit_group_columns)}")
    print("Hidden-state sütunu:", "var" if HIDDEN_STATE_COLUMN in columns else "yok")

    prepared = []
    skipped_label = 0
    hidden_dim = None
    model_names_set = set()
    model_revisions_set = set()
    hidden_column_exists = HIDDEN_STATE_COLUMN in columns and USE_HIDDEN_STATES

    use_pool = "__dataset_format" in columns and hidden_column_exists
    if use_pool:
        identities = {((r.get(MODEL_COLUMN) or "").strip() or "unknown",
                       (r.get(MODEL_REVISION_COLUMN) or "").strip() or "unknown")
                      for r in rows if r.get(HIDDEN_STATE_COLUMN) and parse_label(r.get(CSV_LABEL_COLUMN)) is not None}
        chosen_space = pooled_hidden_space(identities, USE_MODEL_NAME, USE_MODEL_REVISION)
    for row_index, row in enumerate(rows, start=2):
        label = parse_label(row.get(CSV_LABEL_COLUMN))
        if label is None:
            skipped_label += 1
            continue

        raw_hidden = None
        if hidden_column_exists:
            try:
                raw_hidden = parse_hidden_state(row.get(HIDDEN_STATE_COLUMN))
            except ValueError as exc:
                raise ValueError(f"CSV satır {row_index}: {exc}") from exc

        model_name = (row.get(MODEL_COLUMN) or "").strip() or "unknown"
        revision = (row.get(MODEL_REVISION_COLUMN) or "unknown").strip() or "unknown"
        if use_pool and (model_name, revision) != chosen_space:
            raw_hidden = None
        if raw_hidden is not None:
            if model_name == "unknown":
                raise ValueError(
                    f"CSV satır {row_index}: hidden_state var ama '{MODEL_COLUMN}' "
                    "sütunu boş. Hidden-state koordinatlarının hangi modele ait olduğu gerekli."
                )
            if hidden_dim is None:
                hidden_dim = len(raw_hidden)
            elif len(raw_hidden) != hidden_dim:
                raise ValueError(
                    f"CSV satır {row_index}: hidden_state boyutu {len(raw_hidden)}, "
                    f"beklenen {hidden_dim}. Aynı hidden boyutuna sahip tek model kullan."
                )
            model_names_set.add(model_name)
            model_revisions_set.add(revision)

        vocab_size = parse_float(row.get(CSV_VOCAB_COLUMN))
        vocab_size = int(vocab_size) if vocab_size and vocab_size > 1 else CSV_DEFAULT_VOCAB_SIZE
        prepared.append((row, label, vocab_size, raw_hidden, model_name, revision))

    if not prepared:
        raise ValueError("Etiketi geçerli eğitim satırı bulunamadı.")
    labels = [item[1] for item in prepared]
    if len(set(labels)) < 2:
        raise ValueError("Eğitim için hem 0 hem 1 etiketleri gereklidir.")

    hidden_enabled = hidden_dim is not None
    if hidden_enabled and (len(model_names_set) != 1 or len(model_revisions_set) != 1):
        raise ValueError(
            "Hidden-state vektörleri farklı model/checkpoint'lerden birleştirilemez. "
            f"Modeller={sorted(model_names_set)}, revisions={sorted(model_revisions_set)}"
        )

    training_model_name = next(iter(model_names_set)) if hidden_enabled else None
    training_model_revision = next(iter(model_revisions_set)) if hidden_enabled else None
    projection = (
        create_hidden_projection(hidden_dim, HIDDEN_STATE_PROJECTION_DIM)
        if hidden_enabled else None
    )
    projection_dim = int(projection.shape[1]) if projection is not None else 0

    groups_list = []
    raw_feature_values = []
    vocab_sizes = set()

    # İlk geçiş: CSV sinyallerini oku; varsa sample_answers'tan türetilenleri ekle.
    for index, (row, label, vocab_size, raw_hidden, model_name, revision) in enumerate(prepared, start=1):
        signals = signals_from_csv_row(row, detected_signal_columns)
        try:
            groups, _ = calculate_group_scores(signals, vocab_size)
        except ValueError:
            groups = {}

        # Kaynak sinyal yoksa CSV group:* değerini kullan; varsa güncel formülü uygula.
        for column in explicit_group_columns:
            value = parse_float(row.get(column))
            group_name = column[len(GROUP_PREFIX):]
            if value is not None and group_name not in groups:
                groups[group_name] = value

        projected_hidden = (
            project_hidden_state(raw_hidden, projection)
            if raw_hidden is not None and projection is not None else None
        )
        groups_list.append(groups)
        raw_feature_values.append((signals, groups, projected_hidden))
        vocab_sizes.add(vocab_size)
        if index % 100 == 0:
            print(f"[CSV] {index}/{len(prepared)} satır işlendi")

    # Özellik adlarını sütun sırasına göre, sonra metinden türeyen sinyallerle genişlet.
    scalar_feature_names = list(detected_signal_columns)
    for known_name in SIGNAL_NAMES:
        if known_name not in scalar_feature_names and any(
            item[0].get(known_name) is not None for item in raw_feature_values
        ):
            scalar_feature_names.append(known_name)
    # CSV'nin dışında gelebilecek, semantic/lexical olmayan türetilmiş sayısal sinyaller.
    for signals, _, _ in raw_feature_values:
        for name, value in signals.items():
            if (
                name not in scalar_feature_names
                and parse_float(value) is not None
            ):
                scalar_feature_names.append(name)

    group_feature_names = list(explicit_group_columns)
    for group_name in GROUP_WEIGHTS:
        feature_name = GROUP_PREFIX + group_name
        if feature_name not in group_feature_names and any(
            group_name in groups for groups in groups_list
        ):
            group_feature_names.append(feature_name)
    # Kaynak CSV'de GROUP_WEIGHTS dışında group:* sütunları varsa onları da koru.
    for column in explicit_group_columns:
        if column not in group_feature_names:
            group_feature_names.append(column)

    hidden_feature_names = hidden_projection_feature_names(projection_dim) if hidden_enabled else []
    feature_names = scalar_feature_names + group_feature_names + hidden_feature_names
    if not feature_names:
        raise ValueError("Etiket dışında kullanılabilir sayısal özellik bulunamadı.")

    features_list = []
    for signals, groups, projected_hidden in raw_feature_values:
        row_features = {}
        for name in scalar_feature_names:
            row_features[name] = transform_signal(name, signals.get(name))
        for feature_name in group_feature_names:
            group_name = feature_name[len(GROUP_PREFIX):]
            row_features[feature_name] = transform_signal(
                feature_name, groups.get(group_name)
            )
        for index, name in enumerate(hidden_feature_names):
            value = projected_hidden[index] if projected_hidden is not None else None
            row_features[name] = transform_signal(name, value)
        features_list.append(row_features)

    coverage = {
        name: sum(1 for feature_row in features_list if feature_row.get(name) is not None)
        for name in feature_names
    }
    feature_names = [name for name in feature_names if coverage[name] > 0]
    scalar_feature_names = [name for name in scalar_feature_names if coverage[name] > 0]
    group_feature_names = [name for name in group_feature_names if coverage[name] > 0]
    if not feature_names:
        raise ValueError("Etiketli satırlarda kullanılabilir özellik yok.")
    if any(not any(row.get(name) is not None for name in feature_names) for row in features_list):
        raise ValueError("Bazı etiketli satırlarda hiçbir kullanılabilir özellik yok.")

    print(f"\nKullanılan örnek: {len(labels)}")
    if skipped_label:
        print(f"Etiketi okunamayan satır (atlandı): {skipped_label}")
    print(f"Etiket dağılımı: 0={labels.count(0)} 1={labels.count(1)}")
    print(f"Calibrator özellik sayısı: {len(feature_names)}")
    print(f"  CSV'den otomatik bulunan scalar sinyal: {len(scalar_feature_names)}")
    print(f"  Grup skoru: {len(group_feature_names)}")
    print(f"  Hidden-state projeksiyonu: {projection_dim}")
    print("Özellik kapsamı:")
    for name in feature_names:
        print(f"  {name:<38} {coverage[name]}/{len(labels)}")

    feature_group_ids, feature_groups = feature_group_index(feature_names)
    print(f"Maskelenebilir özellik grubu sayısı: {len(feature_groups)}")
    if len(labels) < 10 * len(feature_names):
        print(
            f"[UYARI] {len(feature_names)} özellik için {len(labels)} örnek az olabilir. "
            "Random masking eksik özellik dayanıklılığını artırır; veri azlığını veya "
            "etiket hatasını ortadan kaldırmaz."
        )

    # Doğrulama: doğal veri + belirtilen rastgele sinyal sayıları.
    validation = None
    group_keys = []
    for row, *_ in prepared:
        explicit_group = source_group_key(row)
        if explicit_group is not None:
            group_keys.append(explicit_group)
            continue
        question = (row.get(CSV_QUESTION_COLUMN) or row.get("prompt") or "").strip()
        # Aynı soruyu grup yap; metin yoksa birebir aynı kayıtları birlikte tut.
        group_keys.append(("question", " ".join(question.split())) if question else
                          ("row", json.dumps({k: v for k, v in row.items()
                                              if (k.lower() not in CSV_NON_FEATURE_COLUMNS and
                                                  k not in (CSV_LABEL_COLUMN, CSV_VOCAB_COLUMN, MODEL_COLUMN, MODEL_REVISION_COLUMN))
                                              or k in (CSV_ANSWER_COLUMN, CSV_SAMPLES_COLUMN, HIDDEN_STATE_COLUMN)},
                                             sort_keys=True, ensure_ascii=False)))
    split = split_validation(labels, group_keys, VALIDATION_FRACTION, SEED)
    if VALIDATION_FRACTION and split is None:
        print("[DOĞRULAMA] Ayrık gruplarda iki sınıflı holdout oluşturulamadı; metrik üretilmedi.")
    if split is not None:
        train_idx, val_idx = split
        tr_feats = [features_list[i] for i in train_idx]
        tr_labels = [labels[i] for i in train_idx]
        va_feats = [features_list[i] for i in val_idx]
        va_labels = [labels[i] for i in val_idx]

        if len(set(tr_labels)) == 2 and len(set(va_labels)) == 2:
            print("\n========== DOĞRULAMA ==========")
            validation_model = fit_calibrator(
                tr_feats, tr_labels, verbose=False,
                names=[name for name in feature_names if any(row.get(name) is not None for row in tr_feats)]
            )
            natural_acc, natural_auc = evaluate_calibrator(
                validation_model, va_feats, va_labels
            )
            print(
                f"Doğal eksiklik             accuracy: {natural_acc:.4f}  "
                f"AUC: {format_metric(natural_auc)}"
            )
            masked_validation = {}
            available_group_count = len(feature_group_index(validation_model["features"])[1])
            eval_counts = [
                count for count in MASKING_EVAL_KEEP_COUNTS
                if count < available_group_count
            ]
            if available_group_count > 1 and not eval_counts:
                eval_counts = [max(1, available_group_count // 2)]

            for keep_count in eval_counts:
                acc_values = []
                auc_values = []
                for repeat in range(MASKING_EVAL_REPEATS):
                    acc, auc = evaluate_calibrator(
                        validation_model,
                        va_feats,
                        va_labels,
                        mask_keep_groups=keep_count,
                        seed=MASKING_SEED + 1000 * repeat + keep_count,
                        repeats=1,
                    )
                    acc_values.append(acc)
                    if auc is not None:
                        auc_values.append(auc)
                avg_acc = mean(acc_values)
                avg_auc = mean(auc_values) if auc_values else None
                masked_validation[str(keep_count)] = {
                    "accuracy": avg_acc,
                    "auc": avg_auc,
                    "repeats": MASKING_EVAL_REPEATS,
                }
                print(
                    f"En fazla {keep_count:>2} grup bırakıldı  "
                    f"accuracy: {avg_acc:.4f}  AUC: {format_metric(avg_auc)}"
                )

            validation = {
                "split": "stratified_group_holdout",
                "training_samples": len(tr_labels),
                "features": validation_model["features"],
                "probability_metrics": probability_metrics(
                    [predict_calibrator(row, validation_model) for row in va_feats], va_labels),
                "samples": len(va_labels),
                "natural_accuracy": natural_acc,
                "natural_auc": natural_auc,
                "masked_subsets": masked_validation,
            }
        else:
            print("\n[DOĞRULAMA] Atlandı: eğitim/doğrulama bölmelerinde iki etiket de yok.")

    print("\n========== CALIBRATOR EĞİTİMİ ==========")
    print(f"Özellik kümesi: otomatik ({len(feature_names)} özellik)")
    print(
        "Random masking:",
        "açık" if RANDOM_SIGNAL_MASKING else "kapalı",
        f"(keep={MASKING_MIN_KEEP_GROUPS}..{MASKING_MAX_KEEP_GROUPS or 'max'} grup)",
    )
    fitted = fit_calibrator(features_list, labels, names=feature_names)
    fitted["version"] = 4
    fitted["implementation_revision"] = 5
    source_pipelines = []
    for row, *_ in prepared:
        raw_pipeline = (row.get("signal_pipeline") or "").strip()
        if raw_pipeline:
            try:
                pipeline = json.loads(raw_pipeline)
            except json.JSONDecodeError as exc:
                raise ValueError("signal_pipeline geçerli JSON olmalı.") from exc
            if not isinstance(pipeline, dict):
                raise ValueError("signal_pipeline bir JSON nesnesi olmalı.")
            source_pipelines.append(pipeline)
    unique_pipelines = []
    for pipeline in source_pipelines:
        if pipeline not in unique_pipelines:
            unique_pipelines.append(pipeline)
    if len(unique_pipelines) > 1:
        warnings.warn("CSV birden fazla sinyal üretim ayarı içeriyor; kaynak profilleri modele kaydedildi.")
    complete_provenance = len(source_pipelines) == len(prepared)
    fitted["signal_pipeline"] = unique_pipelines[0] if complete_provenance and len(unique_pipelines) == 1 else None
    fitted["signal_pipelines"] = unique_pipelines
    fitted["training_pipeline"] = signal_pipeline_config()
    fitted["source_pipeline_verified"] = complete_provenance
    fitted["feature_set"] = "auto_discovered_mask_aware_signals_groups_hidden_state"
    fitted["signal_columns"] = scalar_feature_names
    fitted["group_columns"] = group_feature_names
    fitted["hidden_state_enabled"] = bool(hidden_enabled)
    fitted["hidden_state_dim"] = hidden_dim if hidden_enabled else 0
    fitted["hidden_state_projection_dim"] = projection_dim
    fitted["hidden_state_projection"] = projection.tolist() if projection is not None else []
    fitted["hidden_state_projection_seed"] = HIDDEN_STATE_PROJECTION_SEED
    fitted["hidden_state_pooling"] = HIDDEN_STATE_POOLING if hidden_enabled else None
    fitted["hidden_state_layer"] = "last_transformer_layer" if hidden_enabled else None
    fitted["hidden_state_model"] = training_model_name
    fitted["hidden_state_model_revision"] = training_model_revision
    fitted["source_csv"] = os.path.basename(TRAIN_CSV_PATH)
    fitted["max_train_samples"] = max_samples
    fitted["available_training_samples"] = available_training_rows
    fitted["training_overlap_keys"] = sorted({key for row, *_ in prepared for key in overlap_keys(row)})
    if extract_signals:
        fitted["answer_signal_profile"] = ANSWER_SIGNAL_PROFILE
        fitted["signal_source_model"] = loaded_model_name
        fitted["signal_source_revision"] = model_revision
    fitted["vocab_sizes"] = sorted(vocab_sizes)
    fitted["validation"] = validation
    fitted["feature_group_count"] = len(feature_groups)

    statistics = signal_statistics(features_list, labels, fitted)
    fitted["signal_statistics"] = statistics
    ordered = (
        write_signal_report(statistics, SIGNAL_REPORT_PATH)
        if SIGNAL_REPORT_PATH
        else sorted(
            statistics,
            key=lambda row: (row["separation"] is None, -(row["separation"] or 0)),
        )
    )

    print("\nÖzellikler (tek başına ayrım gücüne göre; * = ham sinyal):")
    print(f"  {'özellik':<38}{'kapsama':>8}{'AUC':>9}{'değer w':>10}{'maske w':>10}")
    for row in ordered:
        auc_text = "n/a" if row["auc"] is None else f"{row['auc']:.4f}"
        print(
            f"  {row['feature']:<38}{row['coverage']:>8.2f}"
            f"{auc_text:>9}{row['weight']:>10.4f}{row['mask_weight']:>10.4f}"
        )

    atomic_write_json(CALIBRATOR_SAVE_PATH, fitted)
    print(f"\n[CALIBRATOR] Kaydedildi: {CALIBRATOR_SAVE_PATH}")

    if SIGNAL_REPORT_PATH:
        print(f"[RAPOR]      Kaydedildi: {SIGNAL_REPORT_PATH}")
    if TRAIN_FEATURES_EXPORT_PATH:
        write_train_features(
            features_list,
            labels,
            feature_names,
            TRAIN_FEATURES_EXPORT_PATH,
        )
        print(f"[ÖZELLİKLER] Kaydedildi: {TRAIN_FEATURES_EXPORT_PATH}")

    print("\n========== EĞİTİM TAMAMLANDI ==========")
    return fitted


# ============================================================
#                    KULLANIM MODU
# ============================================================

def load_calibrator():
    if not os.path.isfile(CALIBRATOR_SAVE_PATH):
        raise FileNotFoundError(f"Calibrator bulunamadı: {CALIBRATOR_SAVE_PATH}")

    with open(CALIBRATOR_SAVE_PATH, "r", encoding="utf-8") as file:
        calibrator = json.load(file)

    validate_calibrator_numbers(calibrator)
    if calibrator.get("type") != "logistic_regression" or calibrator.get("version") != 4:
        raise ValueError(
            "Bu sürüm v4 mask-aware calibrator bekliyor. v3 ve daha eski "
            "calibrator dosyaları uyumlu değil; CSV'den yeniden eğitim yap."
        )

    features = calibrator.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("Calibrator özellik listesi bulunamadı/boş.")
    if len(set(features)) != len(features):
        raise ValueError("Calibrator özellik listesinde tekrar eden isimler var.")

    dimension = len(features)
    for field in ("weights", "mask_weights", "means", "stds"):
        if not isinstance(calibrator.get(field), list) or len(calibrator[field]) != dimension:
            raise ValueError(f"Calibrator '{field}' boyutu özellik sayısıyla uyuşmuyor.")

    if not all(float(value) > 0 for value in calibrator["stds"]):
        raise ValueError("Calibrator std değerleri pozitif olmalı.")

    hidden_names = [
        name for name in features
        if re.fullmatch(r"hidden_state_proj:\d+", name)
    ]
    if type(calibrator.get("hidden_state_enabled", False)) is not bool:
        raise ValueError("hidden_state_enabled boolean olmalı.")
    if any(name.startswith("hidden_state_proj:") and not re.fullmatch(r"hidden_state_proj:\d+", name) for name in features):
        raise ValueError("Hidden-state özellik adı geçersiz.")
    hidden_enabled = calibrator.get("hidden_state_enabled", False)
    projection_dim = int(calibrator.get("hidden_state_projection_dim", 0) or 0)

    if hidden_enabled:
        expected_hidden_names = hidden_projection_feature_names(projection_dim)
        if hidden_names != expected_hidden_names:
            raise ValueError("Hidden-state projeksiyon özellikleri eksik veya sırası bozuk.")
        hidden_dim = int(calibrator.get("hidden_state_dim", 0) or 0)
        projection = calibrator.get("hidden_state_projection")
        if not hidden_dim or not projection_dim or not isinstance(projection, list):
            raise ValueError("Calibrator hidden-state projeksiyon bilgileri eksik.")
        if len(projection) != hidden_dim or any(
            not isinstance(row, list) or len(row) != projection_dim for row in projection
        ):
            raise ValueError("Calibrator hidden-state projeksiyon matrisi boyutu hatalı.")
        if not calibrator.get("hidden_state_model") or not calibrator.get("hidden_state_model_revision"):
            raise ValueError("Calibrator hidden-state model/revision bilgisi eksik.")
    elif hidden_names or projection_dim or calibrator.get("hidden_state_dim", 0) or calibrator.get("hidden_state_projection"):
        raise ValueError("Hidden-state ayarları tutarsız: etkin değil ama projeksiyon alanları var.")

    if not isinstance(calibrator.get("masking"), dict) or not calibrator["masking"].get("availability_mask"):
        raise ValueError("Calibrator availability-mask bilgisi içermiyor.")

    print(
        f"[CALIBRATOR] v4 yüklendi ({dimension} otomatik özellik; "
        f"availability mask açık; hidden-state {'var' if hidden_enabled else 'yok'})."
    )
    return calibrator


def log_use_result(
    question,
    analysis,
    report,
    model_name,
    vocab_size,
    scoring,
):
    """Sinyalleri ve ham pooled hidden state'i eğitim CSV'sine uygun kaydeder."""
    if not USE_LOG_PATH:
        return

    fieldnames = (
        ["timestamp", "question", "answer", "sample_answers", "label", "vocab_size", MODEL_COLUMN, MODEL_REVISION_COLUMN]
        + SIGNAL_NAMES
        + ["semantic_cluster_sizes", "signal_pipeline"]
        + [GROUP_PREFIX + group for group in GROUP_WEIGHTS]
        + [HIDDEN_STATE_COLUMN, "hidden_state_dim", "hallucination_percent", "probability",
           "risk_level", "scoring_mode"]
    )

    signals = analysis["signals"]
    hidden_vector = analysis.get("hidden_state_vector")
    row = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "answer": analysis["answer"],
        "sample_answers": json.dumps(analysis["sample_answers"], ensure_ascii=False),
        "label": "",
        "vocab_size": vocab_size,
        MODEL_COLUMN: model_name,
        MODEL_REVISION_COLUMN: model_revision or "unknown",
        "semantic_cluster_sizes": json.dumps(signals.get("semantic_cluster_sizes")),
        "signal_pipeline": json.dumps(signal_pipeline_config(), sort_keys=True),
        HIDDEN_STATE_COLUMN: (
            json.dumps(hidden_vector, ensure_ascii=False, separators=(",", ":"))
            if hidden_vector is not None else ""
        ),
        "hidden_state_dim": len(hidden_vector) if hidden_vector is not None else "",
        "hallucination_percent": report["hallucination_percent"],
        "probability": report["probability"],
        "risk_level": report["risk_level"],
        "scoring_mode": scoring,
    }

    for name in SIGNAL_NAMES:
        value = signals.get(name)
        row[name] = "" if value is None else value

    for group in GROUP_WEIGHTS:
        value = report["group_scores"].get(group)
        row[GROUP_PREFIX + group] = "" if value is None else round(value, 6)

    Path(USE_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    log_delimiter = ","
    exists = os.path.isfile(USE_LOG_PATH) and os.path.getsize(USE_LOG_PATH) > 0
    if exists:
        with open(USE_LOG_PATH, "r", encoding="utf-8-sig", newline="") as existing_file:
            first_line = existing_file.readline()
        log_delimiter = detect_delimiter(USE_LOG_PATH, use_config=False)
        existing_header = next(csv.reader([first_line], delimiter=log_delimiter))
        if existing_header != fieldnames:
            raise ValueError(
                f"{USE_LOG_PATH} eski/farklı sütun yapısına sahip. "
                "Yeni log için farklı bir USE_LOG_PATH seç; eski CSV'ye "
                "yeni biçimde satır eklenemez."
            )

    with open(
        USE_LOG_PATH,
        "a" if exists else "w",
        encoding="utf-8" if exists else "utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore", delimiter=log_delimiter)
        if not exists:
            writer.writeheader()
        writer.writerow(row)




def build_result_output(question, analysis, report, model_name, scoring_name,
                        answer_calibrator_path=None, token_calibrator_path=None):
    return {
        "question": question,
        "answer": analysis["answer"],
        "sample_answers": analysis["sample_answers"],
        "answer_hallucination_score": report["probability"],
        "hallucination_probability": report["probability"],
        "hallucination_percent": report["hallucination_percent"],
        "risk_level": report["risk_level"],
        "risk_report": report,
        "token_scores": analysis["token_scores"],
        "token_score_summary": analysis["token_score_summary"],
        "token_calibrator": token_calibrator_path,
        "signals": analysis["signals"],
        "hidden_state": analysis["hidden_state_info"],
        "model": model_name,
        "scoring_mode": scoring_name,
        "calibrator": answer_calibrator_path,
    }


def use_mode(require_token_calibrator=False):
    scoring = USE_SCORING.strip().upper()
    if scoring not in ("C", "F"):
        raise ValueError('USE_SCORING yalnızca "C" veya "F" olabilir.')

    calibrator = load_calibrator() if scoring == "C" else None
    token_calibrator = None
    if TOKEN_CALIBRATOR_PATH and (require_token_calibrator or os.path.isfile(TOKEN_CALIBRATOR_PATH)):
        token_calibrator = load_token_calibrator(TOKEN_CALIBRATOR_PATH)
        print(f"[TOKEN] Probe yüklendi: {TOKEN_CALIBRATOR_PATH}")
    else:
        print("[TOKEN] Eğitilmiş token probe yok; token skorları kalibre edilmemiş şüphe skorlarıdır.")
    model_name = (USE_MODEL_NAME or "").strip()
    if not model_name:
        model_name = input("Model adı (Hugging Face): ").strip()
    if not model_name:
        raise ValueError("Model adı boş olamaz.")

    load_test_model(model_name)
    if token_calibrator and token_calibrator["hidden_dim"] and USE_HIDDEN_STATES:
        if token_calibrator["model"] != model_name:
            raise ValueError("Token probe başka bir model için eğitilmiş.")
        if token_calibrator["model_revision"] not in ("unknown", model_revision):
            raise ValueError("Token probe başka bir checkpoint için eğitilmiş.")
    if calibrator is not None:
        if calibrator.get("signal_source_model") and calibrator["signal_source_model"] != model_name:
            raise ValueError("Calibrator sinyalleri başka bir hedef modelden çıkarılmış; --model değerini eşleştirin.")
        if calibrator.get("signal_source_revision") not in (None, "unknown", model_revision):
            raise ValueError("Calibrator sinyalleri başka bir checkpoint'ten çıkarılmış.")
        check_signal_pipeline(calibrator)
    vocab_size = model.config.vocab_size

    if calibrator is not None:
        if calibrator.get("hidden_state_enabled") and USE_HIDDEN_STATES:
            expected_model = calibrator.get("hidden_state_model")
            if expected_model and expected_model != "unknown" and model_name != expected_model:
                raise ValueError(
                    "Hidden-state calibrator farklı bir model için eğitilmiş. "
                    f"Calibrator modeli: {expected_model!r}; kullanım modeli: {model_name!r}. "
                    "Raw hidden-state koordinatları modeller arasında taşınamaz."
                )
            expected_revision = calibrator.get("hidden_state_model_revision")
            if expected_revision not in (None, "unknown", model_revision):
                raise ValueError("Yüklenen model revision calibrator ile uyuşmuyor.")
            expected_dim = int(calibrator["hidden_state_dim"])
            if model_hidden_size is not None and model_hidden_size != expected_dim:
                raise ValueError(
                    f"Model hidden size ({model_hidden_size}) calibrator boyutuyla "
                    f"({expected_dim}) uyuşmuyor."
                )

        if calibrator.get("vocab_sizes") and vocab_size not in calibrator["vocab_sizes"]:
            print(
                f"[UYARI] Bu modelin vocab boyutu ({vocab_size}), calibrator'ın "
                f"eğitildiği vocab boyut(lar)ından {calibrator['vocab_sizes']} farklı."
            )
    else:
        print(
            "\n[UYARI] F modu heuristik grup formülünü kullanır; hidden-state "
            "ve mask-aware calibrator kullanılmaz. Sinyaller ve hidden state "
            "daha sonra T modunda eğitim için loglanır."
        )

    print(
        "\n========== KULLANIM MODU "
        f"({'Calibrator' if scoring == 'C' else 'Formül / veri toplama'}) =========="
    )

    while True:
        question = input("\nPrompt (çıkmak için exit): ").strip()
        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue

        analysis = answer_with_signals(question, token_calibrator=token_calibrator)
        actual_hidden_dim = len(analysis["hidden_state_vector"] or [])

        if (
            calibrator is not None
            and calibrator.get("hidden_state_enabled")
            and analysis["hidden_state_vector"] is not None
            and actual_hidden_dim != calibrator["hidden_state_dim"]
        ):
            raise ValueError(
                f"Gerçek hidden-state boyutu {actual_hidden_dim}; calibrator "
                f"{calibrator['hidden_state_dim']} bekliyor."
            )

        report = estimate_hallucination_percent(
            analysis["signals"],
            vocab_size,
            calibrator=calibrator,
            hidden_state_vector=analysis["hidden_state_vector"],
        )

        scoring_name = ("calibrator_hidden_state" if report["hidden_state_used"] else "calibrator") if scoring == "C" else "formula_collection_only"
        log_use_result(
            question,
            analysis,
            report,
            model_name,
            vocab_size,
            scoring_name,
        )

        log_token_result(TOKEN_LOG_PATH, question, analysis, model_name, model_revision)
        output = build_result_output(
            question, analysis, report, model_name, scoring_name,
            answer_calibrator_path=CALIBRATOR_SAVE_PATH if scoring == "C" else None,
            token_calibrator_path=TOKEN_CALIBRATOR_PATH if token_calibrator else None,
        )

        print("\n========== SONUÇ ==========")
        print(json.dumps(output, ensure_ascii=False, indent=2))




# ============================================================
#                       MAIN
# ============================================================

def signal_pipeline_config():
    return {
        "revision": 5,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "semantic_cluster_threshold": SEMANTIC_CLUSTER_THRESHOLD,
        "low_conf_prob": LOW_CONF_PROB,
        "hidden_pooling": HIDDEN_STATE_POOLING,
        "chat_template": USE_CHAT_TEMPLATE,
        "num_samples": NUM_SAMPLES,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "self_evaluation": USE_SELF_EVALUATION,
        "mc_dropout": USE_MC_DROPOUT,
        "mc_dropout_passes": MC_DROPOUT_PASSES,
    }


def check_signal_pipeline(calibrator):
    current = signal_pipeline_config()
    profiles = calibrator.get("signal_pipelines", [])
    if calibrator.get("source_pipeline_verified") and current in profiles:
        return
    expected = calibrator.get("signal_pipeline")
    if expected and expected.get("extraction_profile") == ANSWER_SIGNAL_PROFILE:
        differences = [key for key in ("chat_template", "low_conf_prob", "hidden_pooling")
                       if current.get(key) != expected.get(key)]
        if differences:
            warnings.warn("Eğitim ve kullanım sinyal ayarları farklı: " + ", ".join(differences))
        return
    if not expected:
        warnings.warn("Calibrator sinyal üretim ayarlarını içermiyor; sürüm/dağılım uyumu doğrulanamadı.")
        return
    current = signal_pipeline_config()
    differences = [key for key, value in expected.items() if current.get(key) != value]
    if differences:
        warnings.warn("Eğitim ve kullanım sinyal ayarları farklı: " + ", ".join(differences))


def main(argv=None):
    global MODE, USE_SCORING, TRAIN_CSV_PATH, CALIBRATOR_SAVE_PATH, USE_MODEL_NAME
    global USE_MODEL_REVISION, CALIBRATOR_EPOCHS, USE_HIDDEN_STATES, USE_CHAT_TEMPLATE
    global TRAIN_FEATURES_EXPORT_PATH, SIGNAL_REPORT_PATH, USE_LOG_PATH, CSV_FEATURE_COLUMNS
    global TOKEN_CALIBRATOR_PATH, TOKEN_LOG_PATH, TOKEN_HIDDEN_LAYER
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config")
    preliminary, _ = pre_parser.parse_known_args(argv)
    run_config = load_run_config(preliminary.config) if preliminary.config else {}
    parser = argparse.ArgumentParser(description="LLM sinyallerinden eksik özelliklere dayanıklı risk tahmini")
    parser.add_argument("--config", help="JSON çalışma ayarları; göreli yollar ayar dosyasına göredir")
    parser.add_argument("--model-bundle", help="İki modelin manifesti: T modunda yazılır, U modunda doğrulanarak yüklenir")
    parser.add_argument("--mode", choices=("T", "U", "E"), default=MODE,
                        help="T: eğitim, U: etkileşimli kullanım, E: ayrılmış test kümesi")
    parser.add_argument("--scoring", choices=("C", "F"), default=USE_SCORING)
    parser.add_argument("--train-csv", default=TRAIN_CSV_PATH)
    parser.add_argument("--calibrator", default=CALIBRATOR_SAVE_PATH)
    parser.add_argument("--model", default=USE_MODEL_NAME)
    parser.add_argument("--revision", default=USE_MODEL_REVISION)
    parser.add_argument("--epochs", type=int, default=CALIBRATOR_EPOCHS)
    parser.add_argument("--max-train-samples", type=int, help="Yalnız ilk N etiketli eğitim kaydı; sinyal çıkarmadan önce uygulanır")
    parser.add_argument("--test-csv", help="E modu için ayrılmış test CSV dosyası")
    parser.add_argument("--max-test-samples", type=int, help="İlk N test kaydı; varsayılan tüm test kümesi")
    parser.add_argument("--eval-scoring", choices=("C", "F", "both"), default="both")
    parser.add_argument("--threshold", type=float, default=.5, help="Testte pozitif sınıf karar eşiği; varsayılan 0.5")
    parser.add_argument("--extract-signals", action="store_true", help="T/E modunda hazır cevaplardan forward sinyallerini otomatik çıkar")
    parser.add_argument("--signal-cache", default="artifacts/signals", help="Yeniden kullanılabilir forward sinyal önbelleği")
    parser.add_argument("--evaluation-report", help="Test sonuçları JSON dosyası")
    parser.add_argument("--train-target", choices=("answer", "token", "both"), default="both")
    parser.add_argument("--token-train-data", help="Ayrı token JSONL/CSV; varsayılan --train-csv")
    parser.add_argument("--token-calibrator", help="Token probe JSON yolu; açık verilirse kullanımda zorunlu")
    parser.add_argument("--token-hidden-layer", type=int, default=TOKEN_HIDDEN_LAYER)
    parser.add_argument("--token-epochs", type=int, default=TOKEN_TRAINING_EPOCHS)
    parser.add_argument("--token-feature-mode", choices=("signals", "hidden", "hybrid"), default="hybrid")
    parser.add_argument("--token-loss", choices=("bce", "bce_span"), default="bce_span")
    parser.add_argument("--token-span-weight", type=float, default=.8)
    parser.add_argument("--token-entity-weight", type=float, default=10.)
    parser.add_argument("--no-token-log", action="store_true", help="Token JSONL kaydını kapat")
    parser.add_argument("--features", help="Virgülle ayrılmış ham CSV özellik listesi; varsayılan otomatik")
    parser.add_argument("--no-hidden-states", action="store_true")
    parser.add_argument("--raw-prompt", action="store_true", help="Chat template uygulama")
    parser.add_argument("--output-dir", help="Rapor, özellik ve kullanım loglarının klasörü")
    parser.set_defaults(**run_config)
    args = parser.parse_args(argv)
    positive_limit(args.max_train_samples)
    positive_limit(args.max_test_samples)
    if args.mode == "E" and not args.test_csv:
        parser.error("E modu için --test-csv gerekli.")
    MODE, USE_SCORING = args.mode, args.scoring
    TRAIN_CSV_PATH, CALIBRATOR_SAVE_PATH = args.train_csv, args.calibrator
    USE_MODEL_NAME, USE_MODEL_REVISION = args.model, args.revision
    CALIBRATOR_EPOCHS = args.epochs
    if args.token_calibrator:
        TOKEN_CALIBRATOR_PATH = args.token_calibrator
    TOKEN_HIDDEN_LAYER = args.token_hidden_layer
    if args.no_token_log:
        TOKEN_LOG_PATH = None
    if args.features is not None:
        CSV_FEATURE_COLUMNS = [name.strip() for name in args.features.split(",") if name.strip()]
    if args.no_hidden_states:
        USE_HIDDEN_STATES = False
    if args.raw_prompt:
        USE_CHAT_TEMPLATE = False
    if args.output_dir:
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        if TRAIN_FEATURES_EXPORT_PATH:
            TRAIN_FEATURES_EXPORT_PATH = str(output / Path(TRAIN_FEATURES_EXPORT_PATH).name)
        if SIGNAL_REPORT_PATH:
            SIGNAL_REPORT_PATH = str(output / Path(SIGNAL_REPORT_PATH).name)
        if USE_LOG_PATH:
            USE_LOG_PATH = str(output / Path(USE_LOG_PATH).name)
        if TOKEN_LOG_PATH:
            TOKEN_LOG_PATH = str(output / Path(TOKEN_LOG_PATH).name)
    if MODE in ("U", "E") and args.model_bundle:
        paths = load_model_bundle(args.model_bundle)
        CALIBRATOR_SAVE_PATH, TOKEN_CALIBRATOR_PATH = paths["answer"], paths["token"]
        USE_SCORING = "C"
    seed_everything()
    if MODE == "T":
        token_source = args.token_train_data or TRAIN_CSV_PATH
        bundle_path = args.model_bundle or str(Path(args.output_dir or ".") / "model_bundle.json")
        if args.model_bundle and args.train_target != "both":
            raise ValueError("Model paketi üretmek için --train-target both gerekli.")
        token_sequences = None
        if args.train_target in ("token", "both"):
            if args.extract_signals:
                raise ValueError("Otomatik ham cevap sinyalleri --train-target answer içindir; token eğitimi için token/span özelliklerini ayrıca hazırlayın.")
            feature_mode = args.token_feature_mode
            if args.no_hidden_states:
                if feature_mode == "hidden":
                    raise ValueError("--no-hidden-states is incompatible with --token-feature-mode hidden")
                feature_mode = "signals"
            configuration = TokenTrainingConfig(
                epochs=args.token_epochs, feature_mode=feature_mode,
                loss=args.token_loss, span_weight_end=args.token_span_weight,
                entity_weight=args.token_entity_weight,
            )
            configuration.validate()
            # İkinci veri kaynağının yokluğunu, ilk modeli eğitip yazmadan önce bildir.
            token_sequences = read_token_data(token_source, pooled_target=(USE_MODEL_NAME, USE_MODEL_REVISION)
                if configuration.feature_mode == "hybrid" else None)
            if args.max_train_samples is not None:
                token_sequences = token_sequences[:args.max_train_samples]
            if {label for seq in token_sequences for label in seq["labels"] if label is not None} != {0, 1}:
                raise ValueError("Token eğitimi hem 0 hem 1 etiketleri gerektirir.")
            if Path(token_source).resolve() == Path(TOKEN_CALIBRATOR_PATH).resolve():
                raise ValueError("Token eğitim girdisi ve model çıktısı aynı olamaz.")
        if args.train_target == "both":
            # Herhangi bir çıktı eğitim girdilerini veya diğer model dosyasını ezmesin.
            outputs = [Path(path).resolve() for path in (CALIBRATOR_SAVE_PATH, TOKEN_CALIBRATOR_PATH, bundle_path,
                       TRAIN_FEATURES_EXPORT_PATH, SIGNAL_REPORT_PATH) if path]
            inputs = {Path(TRAIN_CSV_PATH).resolve(), Path(token_source).resolve()}
            if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
                raise ValueError("Cevap/token eğitim girdileri ve çıktıları farklı yollar olmalı.")
        if args.train_target in ("answer", "both"):
            train_calibrator_from_csv(args.max_train_samples, args.extract_signals, args.signal_cache)
        if args.train_target in ("token", "both"):
            fitted = train_token_calibrator(token_sequences, configuration)
            atomic_write_json(TOKEN_CALIBRATOR_PATH, fitted)
            print(f"[TOKEN] Calibrator kaydedildi: {TOKEN_CALIBRATOR_PATH}")
            print(json.dumps({key: fitted[key] for key in ("training_tokens", "split_groups",
                              "probability_calibration", "validation")}, ensure_ascii=False, indent=2))
        if args.train_target == "both":
            write_model_bundle(bundle_path, CALIBRATOR_SAVE_PATH, TOKEN_CALIBRATOR_PATH)
            print(f"[MODELLER] Cevap + token modeli birlikte kaydedildi: {bundle_path}")
    elif MODE == "E":
        from answer_dataset import evaluate
        evaluate(sys.modules[__name__], args.test_csv, scoring=args.eval_scoring, limit=args.max_test_samples,
                 extract_signals=args.extract_signals, cache_dir=args.signal_cache,
                 report_path=args.evaluation_report or str(Path(args.output_dir or "artifacts") / "evaluation.json"),
                 threshold=args.threshold)
    else:
        use_mode(require_token_calibrator=bool(args.token_calibrator or args.model_bundle))


if __name__ == "__main__":
    main()
