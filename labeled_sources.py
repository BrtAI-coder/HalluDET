"""Corpus-specific conversions for the labeled training recipe."""
import json
import re


def faithdial(raw):
    turns = raw["utterances"]
    if not turns:
        return
    for turn in turns:
        tags = turn.get("BEGIN") or []
        if not turn.get("original_response") or not ({"Hallucination", "Entailment"} & set(tags)):
            continue
        yield dict(question="\n".join(turn["history"]), context=turn["knowledge"],
                   answer=turn["original_response"], label=int("Hallucination" in tags),
                   group_id="faithdial:" + turns[0]["history"][0])


def anah(raw):
    # Only explicit contradictory facts count as positive. Unverifiable statements,
    # no-fact answers and unknown annotation formats cannot establish a negative.
    for model, field in (("GPT3.5", "GPT3.5_answers_D"), ("InternLM", "InternLM_answers")):
        triples = zip(raw["selected_questions"], raw[field], raw["human_" + field + "_ann"], strict=True)
        for question, answer, annotations in triples:
            flags = []
            for annotation in annotations:
                match = re.search(r"<(?:Hallucination|幻觉)>[ \t]*([^\n<]*)", annotation, re.I)
                verdict = match[1].strip().rstrip(".。").lower() if match else ""
                flags.append({"contradictory": 1, "矛盾": 1, "none": 0, "无": 0}.get(verdict))
            if 1 in flags or flags and all(v == 0 for v in flags):
                yield dict(question=question, answer=answer, label=int(1 in flags), model_id=model,
                           language=raw["language"], group_id="anah:" + raw["name"])


def halueval_general(raw):
    answer = raw["chatgpt_response"]
    value = {"yes": 1, "no": 0}[raw["hallucination"].strip().lower()]
    row = dict(question=raw["user_query"], answer=answer, label=value)
    # Only supervise the positively marked tokens if an excerpt is unambiguous.
    spans = []
    if value:
        for excerpt in raw.get("hallucination_spans") or []:
            if excerpt.strip() and answer.count(excerpt) == 1:
                start = answer.index(excerpt)
                spans.append(dict(start=start, end=start + len(excerpt), label=1))
    if spans:
        row.update(char_spans=spans, annotations_complete=False)
    yield row


def ragtruth_tr(raw):
    # This translation has offsets but no quoted span text or alignment proof.
    if not isinstance(raw["labels"], list):
        raise ValueError("Missing Turkish RAGTruth annotations")
    yield dict(question=raw["prompt"], answer=raw["answer"], label=int(bool(raw["labels"])),
               language="tr", task_type=raw["task_type"])


def ragtruth_processed(raw):
    answer = raw["output"]
    entries = json.loads(raw["hallucination_labels"])
    if not isinstance(entries, list):
        raise ValueError("Missing RAGTruth annotations")
    good = raw["quality"] == "good"
    spans = [dict(start=s["start"], end=s["end"], text=s["text"], label=1) for s in entries]
    # input_str is a judge prompt containing the candidate answer. Extract the
    # generator input from the task instruction/query and its source material.
    question, context = raw["query"], raw["context"]
    if raw["task_type"] in {"Summary", "Data2txt"}:
        # Group repeated generations by the actual document, not a shared instruction.
        question, context = question + "\n\n" + context, ""
    yield dict(question=question, context=context, answer=answer, char_spans=spans,
               annotations_complete=good, label=1 if entries else (0 if good else None))


def positive_ranges(answer, ranges):
    if not isinstance(ranges, list):
        raise ValueError("Missing span annotations")
    return dict(answer=answer, char_spans=[dict(start=a, end=b, label=1) for a, b in ranges],
                label=int(bool(ranges)), annotations_complete=True)


def psiloqa(raw):
    yield dict(positive_ranges(raw["llm_answer"], raw["labels"]), question=raw["question"],
               context=raw["wiki_passage"], model_id=raw["llm_checkpoint"], language=raw["lang"])


def mu_shroom(raw):
    yield dict(positive_ranges(raw["model_output_text"], raw["hard_labels"]),
               question=raw["model_input"], model_id=raw["model_id"], language=raw["lang"])


CONVERTERS = {"faithdial": faithdial, "anah": anah, "halueval_general": halueval_general,
              "ragtruth_processed": ragtruth_processed,
              "ragtruth_tr_answer": ragtruth_tr, "psiloqa": psiloqa, "mu_shroom": mu_shroom}
