import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from engram import Engram, engram_cfg, backbone_config


class MonadWithEngram(AutoModelForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.engram_l2 = Engram(layer_id=2)
        self.engram_l6 = Engram(layer_id=6)

    @classmethod
    def from_pretrained_with_base(cls, model_name, **kwargs):
        base = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model = cls(base.config)
        model.load_state_dict(base.state_dict(), strict=False)
        return model

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        **kwargs,
    ):
        model = self.model

        hidden_states = model.embed_tokens(input_ids)

        for i, layer in enumerate(model.layers):
            if i == 2:
                hs = hidden_states.unsqueeze(2)
                hs = self.engram_l2(hs, input_ids)
                hidden_states = hidden_states + hs[:, :, 0, :]

            if i == 6:
                hs = hidden_states.unsqueeze(2)
                hs = self.engram_l6(hs, input_ids)
                hidden_states = hidden_states + hs[:, :, 0, :]

            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                **kwargs,
            )[0]

        hidden_states = model.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
        )
