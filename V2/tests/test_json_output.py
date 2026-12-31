import json

import torch

from web_verifier.json_output import JSONCompletionCriteria, completed_object


def test_stops_at_first_complete_object_even_if_a_token_contains_trailing_text():
    assert completed_object('{"queries":["A"]} trailing') == {"queries": ["A"]}
    assert completed_object('{"text":"a } inside a string","nested":{"a":1}}') is not None
    assert completed_object('{"queries":["A"') is None
    assert completed_object('[]') is None
    assert completed_object('{"bad": unquoted}') is None


def test_completion_criteria_only_decodes_generated_suffix():
    class Tokenizer:
        def decode(self, ids, **kwargs):
            assert ids == [7, 8]
            return '"queries":["A"]}'
    stop = JSONCompletionCriteria(Tokenizer(), 3)
    assert stop(torch.tensor([[1, 2, 3, 7, 8]]), None)
