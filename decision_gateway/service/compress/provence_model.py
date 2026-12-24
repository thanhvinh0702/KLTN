"""DeBERTa backbone and pruning head from the published Provence checkpoint."""

from torch import nn
from transformers import DebertaV2Model, DebertaV2PreTrainedModel


class ProvencePruningModel(DebertaV2PreTrainedModel):
    _keys_to_ignore_on_load_unexpected = [r"^pooler\.", r"^classifier\."]

    def __init__(self, config):
        super().__init__(config)
        self.deberta = DebertaV2Model(config)
        self.token_classifier = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def forward(self, input_ids, attention_mask):
        hidden = self.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.token_classifier(hidden)
