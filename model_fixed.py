import torch.nn as nn
from transformers import LlamaForCausalLM

@dataclass
class EngramConfig:
    tokenizer_name_or_path: str = "PleIAs/Monad"
    engram_vocab_size: List[int] = field(default_factory=lambda: [4000*5, 4000*5])
    max_ngram_size: int = 3
    n_embed_per_ngram: int = 512
    n_head_per_ngram: int = 8
    layer_ids: List[int] = field(default_factory=lambda: [2, 6])
    pad_id: int = 2
    seed: int = 0
    kernel_size: int = 4
    
@dataclass
class BackBoneConfig:
    hidden_size: int = 256
    hc_mult: int = 1
    vocab_size: int = 129280
    num_layers: int = 30
    
engram_cfg = EngramConfig()
backbone_config = BackBoneConfig()

class LlamaAttentionWithEngram(nn.Module):
    def __init__(self, attn, engram):
        super().__init__()
        self.attn = attn
        self.engram = engram

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        output_attentions=False,
        use_cache=False,
        position_embeddings=None,
        **kwargs,             
    ):

        if self.engram is not None:
            hidden_states = self.engram(hidden_states=hidden_states,input_ids=input_id_cache.input_ids) + hidden_states

        if self.training and not hidden_states.requires_grad:
            hidden_states = hidden_states.requires_grad_()
            
        attn_output, attn_weights = self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
        )

        return attn_output, attn_weights

# Engram needs input ids, but HF do not forward it, so we need to cache it at embedding level
class InputIdCache:
    def __init__(self):
        self.input_ids = None

input_id_cache = InputIdCache()

def cache_input_ids(module, inputs, output):
    input_id_cache.input_ids = inputs[0]



def add_engram_to_llama(
    model_name: str,
    target_layers=(2, 6),
):
    model = LlamaForCausalLM.from_pretrained(model_name)
    
    #add hook to cache input ids
    model.model.embed_tokens.register_forward_hook(cache_input_ids)
    
    hidden_size = model.config.hidden_size

    for layer_id in target_layers:
        layer = model.model.layers[layer_id]

        engram = Engram(
            layer_id=layer_id
        )

        layer.self_attn = LlamaAttentionWithEngram(
            attn=layer.self_attn,
            engram=engram,
        )

    return model


def freeze_except_engram_and_attention(model, target_layers=(2, 6)):
    for param in model.parameters():
        param.requires_grad = False

    for layer_id in target_layers:
        layer = model.model.layers[layer_id]

        for param in layer.self_attn.attn.parameters():
            param.requires_grad = True

        for param in layer.self_attn.engram.parameters():
            param.requires_grad = True
