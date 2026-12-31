"""Prefill an opening brace and stop as soon as one JSON object is complete.

This controls serialization only: all claims/queries still come from Qwen.
No partial object is repaired, and content validation happens afterwards.
"""
import json

from transformers import StoppingCriteria


def completed_object(text):
    try:
        value, _ = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


class JSONCompletionCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer, self.prompt_length = tokenizer, prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        text = "{" + self.tokenizer.decode(input_ids[0, self.prompt_length:].tolist(), skip_special_tokens=True)
        return completed_object(text) is not None
