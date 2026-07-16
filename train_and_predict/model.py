"""
Multimodal Cross-Attention model architecture (Positional Encoding +
bidirectional cross-attention across text/video/audio + pooling +
Gated Multimodal Unit fusion + MLP classifier).

This is a direct, unmodified transcription of the original script's
architecture - no layer, dimension, or computation has been changed.
Only comments were translated to English and the classes were moved
into their own module.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, num_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_ctx = nn.LayerNorm(d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context, x_mask=None, ctx_mask=None):
        kpm = (~ctx_mask) if ctx_mask is not None else None
        attn_out, _ = self.cross_attn(
            query=self.norm_q(x), key=self.norm_ctx(context), value=context, key_padding_mask=kpm
        )
        x = x + self.dropout(attn_out)
        return x + self.dropout(self.ffn(self.norm_ffn(x)))


class MultimodalCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads, ffn_dim, dropout=0.1, num_layers=1):
        super().__init__()
        self.text_from_video = nn.ModuleList(
            [CrossAttentionBlock(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )
        self.text_from_audio = nn.ModuleList(
            [CrossAttentionBlock(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )
        self.video_from_text = nn.ModuleList(
            [CrossAttentionBlock(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )
        self.video_from_audio = nn.ModuleList(
            [CrossAttentionBlock(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )
        self.audio_from_text = nn.ModuleList(
            [CrossAttentionBlock(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )
        self.audio_from_video = nn.ModuleList(
            [CrossAttentionBlock(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )

    def forward(self, text, text_mask, video, video_mask, audio, audio_mask):
        t, v, a = text, video, audio
        for layer in self.text_from_video:
            t = layer(t, video, text_mask, video_mask)
        for layer in self.text_from_audio:
            t = layer(t, audio, text_mask, audio_mask)
        for layer in self.video_from_text:
            v = layer(v, text, video_mask, text_mask)
        for layer in self.video_from_audio:
            v = layer(v, audio, video_mask, audio_mask)
        for layer in self.audio_from_text:
            a = layer(a, text, audio_mask, text_mask)
        for layer in self.audio_from_video:
            a = layer(a, video, audio_mask, video_mask)
        return t, v, a


class MeanPooling(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, seq, mask=None):
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            return self.norm((seq * m).sum(1) / m.sum(1).clamp(min=1e-8))
        return self.norm(seq.mean(dim=1))


class MaxPooling(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, seq, mask=None):
        if mask is not None:
            seq = seq.masked_fill(~mask.unsqueeze(-1).expand_as(seq), float('-inf'))
        return self.norm(seq.max(dim=1).values)


class AttentionPooling(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Linear(d_model, 1, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, seq, mask=None):
        scores = self.score(seq)
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(-1), float('-inf'))
        weights = F.softmax(scores, dim=1)
        return self.norm((seq * weights).sum(dim=1))


def build_pooling(pooling_type, d_model):
    return {"mean": MeanPooling, "max": MaxPooling, "attention": AttentionPooling}[pooling_type](d_model)


class GatedFusion(nn.Module):
    def __init__(self, d_model, gate_dim=256):
        super().__init__()
        self.ctx_proj = nn.Sequential(nn.Linear(d_model * 3, gate_dim), nn.Tanh(), nn.Dropout(0.1))
        self.gate_text = nn.Sequential(nn.Linear(gate_dim, d_model), nn.Sigmoid())
        self.gate_video = nn.Sequential(nn.Linear(gate_dim, d_model), nn.Sigmoid())
        self.gate_audio = nn.Sequential(nn.Linear(gate_dim, d_model), nn.Sigmoid())
        self.out_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))

    def forward(self, t, v, a):
        ctx = self.ctx_proj(torch.cat([t, v, a], dim=-1))
        g_t = self.gate_text(ctx)
        g_v = self.gate_video(ctx)
        g_a = self.gate_audio(ctx)
        fused = g_t * t + g_v * v + g_a * a
        gates = torch.stack([g_t.mean(dim=-1), g_v.mean(dim=-1), g_a.mean(dim=-1)], dim=-1)
        return self.out_proj(fused), gates


def build_classifier(d_model, hidden_dims, activation, dropout):
    acts = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
    act = acts[activation]
    layers = [nn.LayerNorm(d_model)]
    in_dim = d_model
    for h in hidden_dims:
        layers += [nn.Linear(in_dim, h), act(), nn.Dropout(dropout)]
        in_dim = h
    layers.append(nn.Linear(in_dim, 1))
    return nn.Sequential(*layers)


class MultimodalCrossAttnModel(nn.Module):
    def __init__(
        self, d_text, d_video, d_audio,
        d_model=256, num_heads=4, ffn_dim=512, num_layers=1,
        dropout=0.1, pooling="attention", gate_dim=256,
        clf_hidden=None, clf_act="gelu", clf_drop=0.2,
    ):
        super().__init__()
        if clf_hidden is None:
            clf_hidden = [128]
        while d_model % num_heads != 0:
            num_heads = max(1, num_heads // 2)
        self.proj_text = nn.Sequential(nn.Linear(d_text, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.proj_video = nn.Sequential(nn.Linear(d_video, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.proj_audio = nn.Sequential(nn.Linear(d_audio, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.pos_encoder = PositionalEncoding(d_model)
        self.cross_attn = MultimodalCrossAttention(d_model, num_heads, ffn_dim, dropout, num_layers)
        self.pool_text = build_pooling(pooling, d_model)
        self.pool_video = build_pooling(pooling, d_model)
        self.pool_audio = build_pooling(pooling, d_model)
        self.fusion = GatedFusion(d_model, gate_dim)
        self.classifier = build_classifier(d_model, clf_hidden, clf_act, clf_drop)

    def forward(self, text, text_mask, video, video_mask, audio, audio_mask):
        t = self.pos_encoder(self.proj_text(text))
        v = self.pos_encoder(self.proj_video(video))
        a = self.pos_encoder(self.proj_audio(audio))
        t, v, a = self.cross_attn(t, text_mask, v, video_mask, a, audio_mask)
        t_vec = self.pool_text(t, text_mask)
        v_vec = self.pool_video(v, video_mask)
        a_vec = self.pool_audio(a, audio_mask)
        fused, gates = self.fusion(t_vec, v_vec, a_vec)
        return self.classifier(fused).squeeze(-1), gates
