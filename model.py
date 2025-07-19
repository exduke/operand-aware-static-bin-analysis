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


class FunctionEncoder(nn.Module):
    def __init__(self, w2v, emb_dim, max_seq_len=MAX_SEQ_LEN_FUNC, agg_token_num=NUM_AGG_TOKEN_ENCODER_FUNC):
        super().__init__()
        # emb_dim = w2v.size(1)
        self.token_emb = nn.Embedding.from_pretrained(w2v, freeze=False)
        self.pos_emb = nn.Embedding(max_seq_len + agg_token_num, emb_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=N_HEAD_FUNC, dim_feedforward=DIM_FEEDFORWARD_FUNC, activation="gelu",
            dropout=DROP_OUT_FUNC, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYER_FUNC)
        self.agg_tokens = nn.Parameter(torch.zeros(1, agg_token_num, emb_dim))
        self.agg_token_num = agg_token_num
        self.emb_dim = emb_dim

    def forward(self, x, attn_mask):
        batch, seq_len = x.shape

        # emb
        x = self.token_emb(x)  # batch, seq_len, emb_dim

        # agg
        agg_tokens = self.agg_tokens.expand(batch, self.agg_token_num, -1)
        x = torch.cat([agg_tokens, x], dim=1)  # batch, seq_len + agg_token_num, emb_dim
        attn_mask = torch.cat(
            [torch.zeros((batch, self.agg_token_num), dtype=attn_mask.dtype, device=attn_mask.device), attn_mask],
            dim=1)

        # pos
        pos = torch.arange(0, seq_len + self.agg_token_num, device=x.device).unsqueeze(0)
        x = x + self.pos_emb(pos)  # batch, seq_len + agg_token_num, emb_dim

        # encode
        x = self.encoder(x, src_key_padding_mask=attn_mask)  # batch, seq_len + agg_token_num, emb_dim

        # agg
        x = x[:, :self.agg_token_num, :]  # batch, agg_token_num, emb_dim
        x = x.view(batch, self.emb_dim * self.agg_token_num)  # batch, agg_token_num * emb_dim

        return x  # batch, agg_token_num * emb_dim


class ProgramEncoder(nn.Module):
    def __init__(self, d_model, max_seq_len=MAX_SEQ_LEN_PROG, agg_token_num=NUM_AGG_TOKEN_ENCODER_PROG):
        super().__init__()
        self.pos_embedding = nn.Parameter(self._get_pos_encoding(max_seq_len + agg_token_num, d_model),
                                          requires_grad=False)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEAD_PROG, dim_feedforward=DIM_FEEDFORWARD_PROG, activation="gelu",
            dropout=DROP_OUT_PROG, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYER_PROG)
        self.agg_tokens = nn.Parameter(torch.zeros(1, agg_token_num, d_model))
        self.agg_token_num = agg_token_num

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

        # agg
        agg_tokens = self.agg_tokens.expand(batch, self.agg_token_num, -1)
        x = torch.cat([agg_tokens, x], dim=1)  # batch, seq_len + agg_token_num, d_model
        attn_mask = torch.cat(
            [torch.zeros((batch, self.agg_token_num), dtype=attn_mask.dtype, device=attn_mask.device), attn_mask],
            dim=1)

        # pos
        x = x + self.pos_embedding[:, :seq_len + self.agg_token_num, :]  # batch, seq_len + agg_token_num, d_model

        # encode
        x = self.encoder(x, src_key_padding_mask=attn_mask)  # batch, seq_len + agg_token_num, d_model

        # agg
        x = x[:, :self.agg_token_num, :]  # batch, agg_token_num, d_model
        x = x.view(batch, self.agg_token_num * d_model)

        return x  # batch, agg_token_num * d_model


class Classifier(nn.Module):
    def __init__(self, d_model, num_layer=NUM_LAYER_CLS, num_classes=NUM_CLASSES):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(0.1)

        layers = []

        for _ in range(num_layer):
            layers.append(nn.Linear(d_model, d_model // 2))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(0.1))
            layers.append(nn.LayerNorm(d_model // 2))
            d_model //= 2

        layers.append(nn.Linear(d_model, num_classes))

        self.net2 = nn.Sequential(*layers)

    def forward(self, x):
        residual = x
        x = self.linear1(x)
        x = self.act1(x)
        x = self.drop1(x)
        x = x + residual
        x = self.norm1(x)

        # Linear → GELU → Dropout → LayerNorm -> Linear
        x = self.net2(x)

        return x


class MainNet(nn.Module):
    def __init__(self, w2v, emb_dim, max_seq_len_func=MAX_SEQ_LEN_FUNC, max_seq_len_prog=MAX_SEQ_LEN_PROG,
                 agg_token_num_func=NUM_AGG_TOKEN_ENCODER_FUNC, agg_token_num_prog=NUM_AGG_TOKEN_ENCODER_PROG,
                 num_layer_cls=NUM_LAYER_CLS, num_classes=NUM_CLASSES):
        super().__init__()
        self.encoder_func = FunctionEncoder(w2v, emb_dim,
                                            max_seq_len=max_seq_len_func, agg_token_num=agg_token_num_func)
        self.encoder_prog = ProgramEncoder(emb_dim * agg_token_num_func,
                                           max_seq_len=max_seq_len_prog, agg_token_num=agg_token_num_prog)
        self.cls_head = Classifier(emb_dim * agg_token_num_func * agg_token_num_prog,
                                   num_layer=num_layer_cls, num_classes=num_classes)
        self.norm1 = nn.LayerNorm(emb_dim * agg_token_num_func)
        self.norm2 = nn.LayerNorm(emb_dim * agg_token_num_func * agg_token_num_prog)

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

        all_func_emb = self.norm1(all_func_emb)
        prog_emb = self.encoder_prog(all_func_emb, ~attn_mask_func)
        prog_emb = self.norm2(prog_emb)

        logits = self.cls_head(prog_emb)

        return logits
