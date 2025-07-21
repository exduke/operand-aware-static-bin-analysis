"""
@describe:
@fileName: model.py
@time    : 2025/7/15 14:54
@author  : duke
"""
import math
import torch
import torch.nn as nn
from config import *


# def masked_mean_pooling(x, mask):
#     # attn_mask: 0 for padding, 1 for valid, [batch, seq_len]
#     mask = mask.unsqueeze(-1).type(x.dtype)
#
#     x_masked = x * mask
#     summed = x_masked.sum(dim=1)
#     count = mask.sum(dim=1)
#
#     pooled = summed / count.clamp(min=1)
#     return pooled


class AttnPooling(nn.Module):
    def __init__(self, dim, num_queries=1, num_heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim * num_queries)

    def forward(self, x, attn_mask):
        batch = x.size(0)
        query = self.query.expand(batch, -1, -1)
        x, _ = self.attn(query, x, x, key_padding_mask=attn_mask)  # [batch, num_queries, dim]
        x = x.reshape(batch, -1)  # [batch, num_queries * dim]
        x = self.norm(x)
        return x


class FunctionEncoder(nn.Module):
    def __init__(self, emb_dim, num_vocabs, pretrained_w2v=None, max_seq_len=MAX_SEQ_LEN_FUNC,
                 num_queries_pool=NUM_QUERIES_POOL_FUNC):
        super().__init__()
        self.token_emb = nn.Embedding(num_vocabs, emb_dim)
        if pretrained_w2v is not None:
            # self.token_emb = nn.Embedding.from_pretrained(pretrained_w2v, freeze=False)
            self.token_emb.weight.data.copy_(pretrained_w2v)
            self.token_emb.weight.requires_grad = True
        self.pos_emb = nn.Embedding(max_seq_len, emb_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=NUM_HEAD_FUNC, dim_feedforward=DIM_FEEDFORWARD_FUNC, activation="gelu",
            dropout=DROP_OUT_FUNC, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYER_FUNC)
        self.pool = AttnPooling(emb_dim, num_queries=num_queries_pool, num_heads=NUM_HEAD_FUNC)

    def forward(self, x, attn_mask):
        batch, seq_len = x.shape

        # emb
        x = self.token_emb(x)  # batch, seq_len, emb_dim

        # pos
        pos = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
        x = x + self.pos_emb(pos)  # batch, seq_len, emb_dim

        # encode
        x = self.encoder(x, src_key_padding_mask=attn_mask)  # batch, seq_len, emb_dim

        # pool
        x = self.pool(x, attn_mask)  # batch, num_queries_pool * emb_dim

        return x  # batch, num_queries_pool * emb_dim


class ProgramEncoder(nn.Module):
    def __init__(self, d_model, max_seq_len=MAX_SEQ_LEN_PROG, num_queries_pool=NUM_QUERIES_POOL_PROG):
        super().__init__()
        self.pos_embedding = nn.Parameter(self._get_pos_encoding(max_seq_len, d_model), requires_grad=False)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=NUM_HEAD_PROG, dim_feedforward=DIM_FEEDFORWARD_PROG, activation="gelu",
            dropout=DROP_OUT_PROG, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYER_PROG)
        self.pool = AttnPooling(d_model, num_queries=num_queries_pool, num_heads=NUM_HEAD_PROG)

    @staticmethod
    def _get_pos_encoding(max_len, dim):
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, max_len, dim)

    def forward(self, x, attn_mask):
        batch, seq_len, d_model = x.shape

        # pos
        x = x + self.pos_embedding[:, :seq_len, :]  # batch, seq_len, d_model

        # encode
        x = self.encoder(x, src_key_padding_mask=attn_mask)  # batch, seq_len, d_model

        # pool
        x = self.pool(x, attn_mask)  # batch, num_queries_pool * d_model

        return x  # batch, num_queries_pool * d_model


class Classifier(nn.Module):
    def __init__(self, d_model, num_layer=NUM_LAYER_CLS, num_classes=NUM_CLASSES):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(DROP_OUT_CLS)
        # self.norm1 = nn.LayerNorm(d_model)

        layers = []
        for _ in range(num_layer):
            # layers.append(nn.LayerNorm(d_model))
            layers.append(nn.Linear(d_model, d_model // 2))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(DROP_OUT_CLS))
            d_model //= 2
        layers.append(nn.Linear(d_model, num_classes))

        self.net2 = nn.Sequential(*layers)

    def forward(self, x):
        # post-norm
        # residual = x
        x = self.linear1(x)
        x = self.act1(x)
        x = self.drop1(x)
        # x = x + residual
        # x = self.norm1(x)

        x = self.net2(x)

        return x


class MainNet(nn.Module):
    def __init__(self, emb_dim, num_vocabs, pretrained_w2v=None,
                 max_seq_len_func=MAX_SEQ_LEN_FUNC, max_seq_len_prog=MAX_SEQ_LEN_PROG,
                 num_queries_pool_func=NUM_QUERIES_POOL_FUNC, num_queries_pool_prog=NUM_QUERIES_POOL_PROG,
                 num_layer_cls=NUM_LAYER_CLS, num_classes=NUM_CLASSES):
        super().__init__()
        self.encoder_func = FunctionEncoder(emb_dim, num_vocabs, pretrained_w2v=pretrained_w2v,
                                            max_seq_len=max_seq_len_func,
                                            num_queries_pool=num_queries_pool_func)
        self.encoder_prog = ProgramEncoder(emb_dim * num_queries_pool_func,
                                           max_seq_len=max_seq_len_prog, num_queries_pool=num_queries_pool_prog)
        self.cls_head = Classifier(emb_dim * num_queries_pool_func * num_queries_pool_prog,
                                   num_layer=num_layer_cls, num_classes=num_classes)

    def forward(self, x, attn_mask_func, attn_mask_insn):
        batch_size, func_num, insn_seq_len = x.shape

        x_flat = x.view(batch_size * func_num, insn_seq_len)
        attn_mask_insn_flat = attn_mask_insn.view(batch_size * func_num, insn_seq_len)

        batch_idx, func_idx = attn_mask_func.nonzero(as_tuple=True)
        flat_idx = batch_idx * func_num + func_idx

        valid_x = x_flat[flat_idx]
        valid_mask = attn_mask_insn_flat[flat_idx]

        valid_func_emb = self.encoder_func(valid_x, ~valid_mask)

        device = x.device
        all_func_emb = torch.zeros(batch_size * func_num, valid_func_emb.size(-1), device=device,
                                   dtype=valid_func_emb.dtype)
        all_func_emb[flat_idx] = valid_func_emb
        all_func_emb = all_func_emb.view(batch_size, func_num, -1)

        prog_emb = self.encoder_prog(all_func_emb, ~attn_mask_func)

        logits = self.cls_head(prog_emb)

        return logits
