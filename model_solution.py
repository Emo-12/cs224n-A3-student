"""
A bare-bones GPT-2 style transformer.
"""

import math
from typing import Dict

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from jaxtyping import Float, Int
from torch.nn.functional import softmax
from dataclasses import dataclass
from einops import rearrange
from transformers import GPT2LMHeadModel
import huggingface_hub

from utils import state_dict_converter


# TODO: Add in attention mask to the entire assignment
# TODO: Maybe add KV caching


@dataclass
class ModelConfig:
    d_model: int
    n_heads: int
    n_layers: int
    context_length: int
    vocab_size: int


class CausalAttention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        # Using attention dim from attention is all you need
        assert config.d_model % config.n_heads == 0
        self.d_attention = int(config.d_model / config.n_heads)
        self.n_heads = config.n_heads

        #self.c_attn = nn.Linear(config.d_model, 3 * config.d_model)

        self.W_k = nn.Linear(config.d_model, self.d_attention * config.n_heads)
        self.W_q = nn.Linear(config.d_model, self.d_attention * config.n_heads)
        self.W_v = nn.Linear(config.d_model, self.d_attention * config.n_heads)

        self.W_o = nn.Linear(self.d_attention * config.n_heads, config.d_model)

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.context_length, config.context_length)).view(
                1, 1, config.context_length, config.context_length
            ),
            persistent=False
        )

    def forward(
        self, x: Float[Tensor, "batch seq_len d_model"]
    ) -> Float[Tensor, "batch seq_len d_model"]:

        # TODO, complete 
        batch, seq_len, d_model = x.shape
        # 1.将x线性投影得到K,Q,V  (batch, seq_len, d_attention * n_heads)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        # 2.将K,Q,V拆分成多头 (batch, n_heads, seq_len, d_attention)
        Q = Q.view(batch, seq_len, self.n_heads, self.d_attention).transpose(1, 2)
        K = K.view(batch, seq_len, self.n_heads, self.d_attention).transpose(1, 2)
        V = V.view(batch, seq_len, self.n_heads, self.d_attention).transpose(1, 2)
        # 3.计算注意力分数 batch, n_heads, seq_len, seq_len
        scores = torch.matmul(Q, K.transpose(2, 3)) / math.sqrt(self.d_attention)
        # 4.应用causal mask，使用负无穷来屏蔽掉未来的token
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(mask == 0, float("-inf"))
        # 5.对注意力分数进行softmax，得到注意力权重 (batch, n_heads, seq_len, seq_len)
        weights = softmax(scores, dim = -1)
        # 6.将注意力权重与V相乘，得到多头注意力 (batch, n_heads, seq_len, d_attention)
        attention = torch.matmul(weights, V)
        # 7.将多头注意力拼接起来 batch, seq_len, d_attention * n_heads
        attention = attention.transpose(1, 2).contiguous()
        attention = attention.view(batch, seq_len, self.d_attention * self.n_heads)
        # 8.通过线性层得到最终的输出 (batch, seq_len, d_model)
        output = self.W_o(attention)
        return output


class GELU(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """

    def forward(self, x: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))  # fmt: skip

class MLP(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.fc1 = nn.Linear(config.d_model, 4 * config.d_model)
        self.fc2 = nn.Linear(4 * config.d_model, config.d_model)
        self.gelu = GELU()

    def forward(
        self, x: Float[Tensor, "batch seq_len d_model"]
    ) -> Float[Tensor, "batch seq_len d_model"]:

        # TODO, complete
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        return x
        

class DecoderBlock(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.mlp = MLP(config)
        self.attention = CausalAttention(config)
        self.pre_layer_norm = nn.LayerNorm(config.d_model)
        self.post_layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self, x: Float[Tensor, "batch seq_len d_model"]
    ) -> Float[Tensor, "batch seq_len d_model"]:

        # TODO complete
        # 1.attention layer (batch, seq_len, d_model)
        x = x + self.attention(self.pre_layer_norm(x))
        # 2. MLP layer (batch, seq_len, d_model)
        x = x+ self.mlp(self.post_layer_norm(x))
        return x


class Transformer(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embeddings = nn.Embedding(config.context_length, config.d_model)
        self.backbone = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.final_layer_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):

        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.zeros_(module.bias)
                torch.nn.init.ones_(module.weight)

        # init all weights, and apply a special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * self.config.n_layers)
                )

    def forward(
        self, x: Int[Tensor, "batch_size seq_len"]
    ) -> Float[Tensor, "batch seq_len vocab_size"]:

        # TODO, complete
        # 1. 生成词向量
        token_embeddings = self.embeddings(x) # (batch, seq_len, d_model)
        # 2. 生成位置编码
        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0) # (1, seq_len)
        position_embeddings = self.position_embeddings(positions) # (1, seq_len, d_model)
        # 3. 将词向量和位置编码相加，得到输入到transformer block的表示
        x = token_embeddings + position_embeddings # (batch, seq_len, d_model)
        # 4. 依次通过每个transformer block
        for block in self.backbone:
            x = block(x)
        # 5. 最后通过一个layer norm和线性层得到logits
        x = self.final_layer_norm(x) # (batch, seq_len, d_model)
        logits = self.lm_head(x) # (batch, seq_len, vocab_size)
        return logits

    @torch.no_grad()
    def generate(
        self,
        x: Int[Tensor, "batch_size seq_len"],
        num_new_tokens: int,
    ) -> Int[Tensor, "batch_size seq_len+num_new_tokens"]:

        # TODO, complete
        for _ in range(num_new_tokens):
            logits = self.forward(x) # (batch, seq_len, vocab_size)
            next_token_logits = logits[:, -1, :] # (batch, vocab_size)
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True) # (batch, 1)
            x = torch.cat([x, next_token], dim=1) # (batch, seq_len+1)
        return x


    def get_loss_on_batch(
        self,
        input_ids: Int[Tensor, "batch_size seq_len"], 
    ) -> Float[Tensor, ""]:

        # TODO, complete
        # 1. 前向传播得到logits
        logits = self.forward(input_ids)
        batch, seq_len, vocab_size = logits.shape
        # 2.构造labels
        labels = input_ids[:, 1:].contiguous() # (batch, seq_len-1)
        logits = logits[:, :-1, :].contiguous() # (batch, seq_len-1, vocab_size)
        # 3.重塑logits和labels以计算交叉熵损失
        logits = logits.view(-1, vocab_size) # (batch*(seq_len-1), vocab_size)
        labels = labels.view(-1) # (batch*(seq_len-1))
        # 4. 计算交叉熵损失
        loss = F.cross_entropy(logits, labels)
        return loss


    @classmethod
    def from_pretrained(cls):
        """
        We simply always load up the GPT-2 model
        """

        # Config for GPT-2
        config = ModelConfig(
            d_model=768,
            n_heads=12,
            n_layers=12,
            context_length=1024,
            vocab_size=50257,
        )

        model = cls(config)

        # Load weights from HuggingFace
        model_hf = GPT2LMHeadModel.from_pretrained("gpt2")
        converted_state_dict: Dict[str, Tensor] = state_dict_converter(model_hf.state_dict())

        model.load_state_dict(converted_state_dict)

        return model


if __name__ == "__main__":

    # Uncomment this if you are not logged in
    # huggingface_hub.login()
    
    model = Transformer.from_pretrained()
