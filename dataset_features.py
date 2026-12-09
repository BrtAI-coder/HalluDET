"""Model-independent measurements shared by preparation and live scoring."""
import re
from collections import Counter

WORD = re.compile(r"\w+", re.UNICODE)


def words(text):
    return WORD.findall(text.casefold())


def text_signals(prompt, answer):
    tokens = words(answer)
    context = set(words(prompt))
    return {
        "text_word_count": len(tokens),
        "text_unique_fraction": len(set(tokens)) / len(tokens) if tokens else None,
        "text_prompt_overlap": sum(t in context for t in tokens) / len(tokens) if tokens and context else None,
    }


def token_text_signals(prompt, records):
    context = set(words(prompt))
    counts = Counter()
    result = []
    for record in records:
        if record.get("text") is None:
            result.append({"piece_char_count": None, "piece_prior_count": None, "piece_in_prompt_words": None})
            continue
        text = record["text"].strip().casefold()
        result.append({"piece_char_count": len(text), "piece_prior_count": counts[text],
                       "piece_in_prompt_words": int(text in context) if context and text else None})
        counts[text] += 1
    return result
