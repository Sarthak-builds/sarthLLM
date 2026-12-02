import torch
from torch import nn

from sarthllm.model.layers import LayerNorm
from sarthllm.model.transformer import TransformerBlock


class SarthLLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.context_length = cfg["context_length"]

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

        self.out_head.weight = self.tok_emb.weight

    def forward(self, input_ids, past_kv=None, use_cache=False):
        # input_ids: [batch_size, num_tokens] -> logits: [batch_size, num_tokens, vocab_size]
        # With use_cache the result is (logits, present_kv), one (keys, values) pair per layer;
        # pass present_kv back as past_kv together with only the new tokens.
        _, num_tokens = input_ids.shape
        past_len = 0 if past_kv is None else past_kv[0][0].shape[2]
        if past_len + num_tokens > self.context_length:
            raise ValueError(f"got {past_len + num_tokens} tokens, max is {self.context_length}")

        token_embeds = self.tok_emb(input_ids)
        positions = torch.arange(past_len, past_len + num_tokens, device=input_ids.device)
        position_embeds = self.pos_emb(positions)

        hidden_states = self.drop_emb(token_embeds + position_embeds)
        present = []
        if use_cache or past_kv is not None:
            for index, block in enumerate(self.trf_blocks):
                hidden_states, layer_kv = block.forward_cached(
                    hidden_states, None if past_kv is None else past_kv[index]
                )
                present.append(layer_kv)
        else:
            hidden_states = self.trf_blocks(hidden_states)
        hidden_states = self.final_norm(hidden_states)
        logits = self.out_head(hidden_states)
        return (logits, present) if use_cache else logits
