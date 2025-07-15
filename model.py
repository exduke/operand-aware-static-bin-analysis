"""
@describe:
@fileName: model.py
@time    : 2025/7/15 14:54
@author  : duke
"""
import math
import torch
import torch.nn as nn
from utils import MAX_SEQ_LEN_INSNS, MAX_SEQ_LEN_FUNCS


def masked_mean_pooling(x, mask):
    # attn_mask: 0 for padding, 1 for valid, [batch, seq_len]
    mask = mask.unsqueeze(-1).type(x.dtype)

    x_masked = x * mask
    summed = x_masked.sum(dim=1)
    count = mask.sum(dim=1)

    pooled = summed / count.clamp(min=1)
    return pooled


class FunctionEncoder(nn.Module):
    def __init__(self, w2v, emb_dim=64, max_seq_len=MAX_SEQ_LEN_INSNS):
        super().__init__()
        self.token_emb = nn.Embedding.from_pretrained(w2v, freeze=False)
        self.pos_emb = nn.Embedding(max_seq_len, emb_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=4, dim_feedforward=256, activation="gelu", dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

    def forward(self, x, attn_mask):
        # x: [batch, seq_len]
        pos = torch.arange(0, x.size(1), device=x.device).unsqueeze(0)
        x = self.token_emb(x) + self.pos_emb(pos)
        x = self.encoder(x, src_key_padding_mask=attn_mask)
        x = masked_mean_pooling(x, attn_mask)
        return x  # x: [batch, emd_dim]


class ProgramEncoder(nn.Module):
    def __init__(self, d_model=64, max_seq_len=MAX_SEQ_LEN_FUNCS):
        super().__init__()
        self.pos_embedding = nn.Parameter(self._get_pos_encoding(max_seq_len, d_model), requires_grad=False)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, activation="gelu", dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

    @staticmethod
    def _get_pos_encoding(max_len, dim):
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, max_len, dim)

    def forward(self, x, attn_mask):
        # x: [batch, seq_len, d_model]
        x = x + self.pos_embedding[:, :x.size(1), :]
        x = self.encoder(x, src_key_padding_mask=attn_mask)
        x = masked_mean_pooling(x, attn_mask)
        return x  # x: [batch, emd_dim]


class Classifier(nn.Module):
    def __init__(self, w2v, emb_dim=64, num_classes=9,
                 max_seq_len_insns=MAX_SEQ_LEN_INSNS, max_seq_len_funcs=MAX_SEQ_LEN_FUNCS):
        super().__init__()
        self.encoder_func = FunctionEncoder(w2v, emb_dim=emb_dim, max_seq_len=max_seq_len_insns)
        self.encoder_prog = ProgramEncoder(d_model=emb_dim, max_seq_len=max_seq_len_funcs)
        self.cls_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(emb_dim, num_classes),
        )

    def forward(self, x, attn_mask_func, attn_mask_insn):
        # x: [batch, func_num, insn_seq_len]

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

        func_emb = all_func_emb.view(batch_size, func_num, -1)

        prog_emb = self.encoder_prog(func_emb, ~attn_mask_func)

        logits = self.cls_head(prog_emb)  # [batch, num_classes]

        return logits
