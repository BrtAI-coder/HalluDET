"""Learn separate risk combinations from the five fixed head probabilities."""
import torch
from torch import nn


CALIBRATOR_ARCHITECTURE = "head-probabilities-5-139-65-1-v1"


class Calibrators(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = self._mlp()
        self.answer = self._mlp()

    @staticmethod
    def _mlp():
        # (5+1)*139 + (139+1)*65 + (65+1)*1 = 10,000.
        return nn.Sequential(nn.Linear(5, 139), nn.GELU(), nn.Linear(139, 65),
                             nn.GELU(), nn.Linear(65, 1))


@torch.no_grad()
def extract_features(model, tokenizer, row, *, max_length, stride, max_question_tokens,
                     batch_size, device):
    """Return one feature vector per labeled or unlabeled answer token and document."""
    from .model import collect_head_features

    features = collect_head_features(model, tokenizer, row, max_length=max_length, stride=stride,
                                     max_question_tokens=max_question_tokens,
                                     batch_size=batch_size, device=device)
    return {key: features[key].to(device) for key in ("token_heads", "answer_heads", "token_targets")}
