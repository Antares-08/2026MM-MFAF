import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import *
from .trm import *


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class PosEncoding_fix(nn.Module):
    def __init__(self, d_word_vec):
        super(PosEncoding_fix, self).__init__()
        self.d_word_vec = d_word_vec
        self.w_k = np.array([1 / (np.power(10000, 2 * (i // 2) / d_word_vec)) for i in range(d_word_vec)])

    def forward(self, inputs):
        pos_embs = []
        for pos in inputs:
            pos_emb = torch.tensor([self.w_k[i] * pos.cpu() for i in range(self.d_word_vec)])
            if pos != 0:
                pos_emb[0::2] = np.sin(pos_emb[0::2])
                pos_emb[1::2] = np.cos(pos_emb[1::2])
                pos_embs.append(pos_emb)
            else:
                pos_embs.append(torch.zeros(self.d_word_vec))
        pos_embs = torch.stack(pos_embs)
        return pos_embs.cuda()


class DurationEncoding(nn.Module):
    def __init__(self, dim, dataset):
        super(DurationEncoding, self).__init__()
        if dataset == 'fakett':
            #'./fea/fakett/fakett_segment_duration.json' record the duration of each clip(segment) for each video
            with open('', 'r') as json_file:
                seg_dura_info = json.load(json_file)
        elif dataset == 'fakesv':
            #'./fea/fakesv/fakesv_segment_duration.json' record the duration of each clip(segment) for each video
            with open('', 'r') as json_file:
                seg_dura_info = json.load(json_file)

        self.all_seg_duration = seg_dura_info['all_seg_duration']
        self.all_seg_dura_ratio = seg_dura_info['all_seg_dura_ratio']
        self.absolute_bin_edges = torch.quantile(
            torch.tensor(self.all_seg_duration).to(torch.float64),
            torch.arange(0, 1.01, 0.01).to(torch.float64)
        ).cuda()
        self.relative_bin_edges = torch.quantile(
            torch.tensor(self.all_seg_dura_ratio).to(torch.float64),
            torch.arange(0, 1.01, 0.02).to(torch.float64)
        ).cuda()
        self.ab_duration_embed = torch.nn.Embedding(101, dim)
        self.re_duration_embed = torch.nn.Embedding(51, dim)

        self.ocr_all_seg_duration = seg_dura_info['ocr_all_seg_duration']
        self.ocr_all_seg_dura_ratio = seg_dura_info['ocr_all_seg_dura_ratio']
        self.ocr_absolute_bin_edges = torch.quantile(
            torch.tensor(self.ocr_all_seg_duration).to(torch.float64),
            torch.arange(0, 1.01, 0.01).to(torch.float64)
        ).cuda()
        self.ocr_relative_bin_edges = torch.quantile(
            torch.tensor(self.ocr_all_seg_dura_ratio).to(torch.float64),
            torch.arange(0, 1.01, 0.02).to(torch.float64)
        ).cuda()
        self.ocr_ab_duration_embed = torch.nn.Embedding(101, dim)
        self.ocr_re_duration_embed = torch.nn.Embedding(51, dim)

        self.result_dim = dim

    def forward(self, time_value, attribute):
        all_segs_embedding = []
        if attribute == 'natural_ab':
            for dv in time_value:
                bucket_indice = torch.searchsorted(self.absolute_bin_edges, torch.tensor(dv, dtype=torch.float64))
                dura_embedding = self.ab_duration_embed(bucket_indice)
                all_segs_embedding.append(dura_embedding)
        elif attribute == 'natural_re':
            for dv in time_value:
                bucket_indice = torch.searchsorted(self.relative_bin_edges, torch.tensor(dv, dtype=torch.float64))
                dura_embedding = self.re_duration_embed(bucket_indice)
                all_segs_embedding.append(dura_embedding)
        elif attribute == 'ocr_ab':
            for dv in time_value:
                bucket_indice = torch.searchsorted(self.ocr_absolute_bin_edges, torch.tensor(dv, dtype=torch.float64))
                dura_embedding = self.ocr_ab_duration_embed(bucket_indice)
                all_segs_embedding.append(dura_embedding)

        elif attribute == 'ocr_re':
            for dv in time_value:
                bucket_indice = torch.searchsorted(self.ocr_relative_bin_edges, torch.tensor(dv, dtype=torch.float64))
                dura_embedding = self.ocr_re_duration_embed(bucket_indice)
                all_segs_embedding.append(dura_embedding)

        if len(all_segs_embedding) == 0:
            return torch.zeros((1, self.result_dim)).cuda()
        return torch.stack(all_segs_embedding, dim=0).cuda()


def get_dura_info_visual(segs, fps, total_frame):
    duration_frames = []
    duration_time = []
    for seg in segs:
        if seg[0] == -1 and seg[1] == -1:
            continue
        if seg[0] == 0 and seg[1] == 0:
            continue
        else:
            duration_frames.append(seg[1] - seg[0] + 1)
            duration_time.append((seg[1] - seg[0] + 1) / fps)
    duration_ratio = [min(dura / total_frame, 1) for dura in duration_frames]
    return torch.tensor(duration_time).cuda(), torch.tensor(duration_ratio).cuda()

class _Model(torch.nn.Module):

    def __init__(self, dataset, fusion_method: str = "sum", temperature: float = 0.1):
        super(_Model, self).__init__()
        self.content_branch = AE(dataset=dataset)
        self.editing_branch = TE(dataset=dataset)
        self.tanh = nn.Tanh()

        # 根据数据集选择文本语义特征维度（FakeTT=512, FakeSV=768），避免 Conv1d 维度不匹配
        self.text_in_dim = 512 if dataset == 'fakett' else 768

        # Text: 使用 all_phrase_semantic_fea (B, T_l, 768)
        self.text_conv = nn.Conv1d(self.text_in_dim, 128, kernel_size=1, bias=False)
        # Visual: 使用 visual_frames_fea (B, T_v, 512)
        self.visual_conv = nn.Conv1d(512, 128, kernel_size=1, bias=False)
        # Audio: 使用 raw_audio_emo (B, 768)
        self.audio_proj = nn.Linear(768, 128, bias=False)

        # 高级编码 (Step III)
        self.text_encoder = nn.TransformerEncoderLayer(d_model=128, nhead=2, batch_first=True)
        self.visual_encoder = nn.TransformerEncoderLayer(d_model=128, nhead=2, batch_first=True)
        # 音频较短，这里直接使用一层前馈近似 Transformer encoder
        self.audio_ffn = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
        )

        # 事件特征编码器（输入维度512，输出128）
        self.event_encoder = nn.Sequential(
            nn.Linear(512, 256),  # 输入维度512
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128)   # 输出维度128，与其他模态对齐
        )

        # ===== 信息瓶颈（VIB）模块：在计算 Router 权重前对各模态特征进行“降噪”压缩 =====
        self.ib_latent_dim = 128  # 与各模态 embedding 维度一致

        # 为每个模态分别学习 (μ, logσ²)
        self.ib_text_mu = nn.Linear(128, self.ib_latent_dim)
        self.ib_text_logvar = nn.Linear(128, self.ib_latent_dim)

        self.ib_visual_mu = nn.Linear(128, self.ib_latent_dim)
        self.ib_visual_logvar = nn.Linear(128, self.ib_latent_dim)

        self.ib_audio_mu = nn.Linear(128, self.ib_latent_dim)
        self.ib_audio_logvar = nn.Linear(128, self.ib_latent_dim)

        self.ib_event_mu = nn.Linear(128, self.ib_latent_dim)
        self.ib_event_logvar = nn.Linear(128, self.ib_latent_dim)

        # 基于瓶颈特征 f_m 的单模态分类头，用于 L_CE,m
        def _make_ib_head():
            return nn.Sequential(
                nn.Linear(self.ib_latent_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 2),
            )

        self.ib_head_text = _make_ib_head()
        self.ib_head_visual = _make_ib_head()
        self.ib_head_audio = _make_ib_head()
        self.ib_head_event = _make_ib_head()

        # Router 网络 (MoME, Step II) - 修改为支持4个模态
        self.temperature = temperature
        self.router_mlp = nn.Sequential(
            nn.Linear(128 * 4, 128),  # 修改：从128*3改为128*4
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 4),  # 修改：从3改为4（text, visual, audio, event）
        )

        # 动态融合策略 (Step IV)
        assert fusion_method in ["sum", "concat"]
        self.fusion_method = fusion_method

        # 预测头 (Step V)
        num_classes = 2
        # 单模态头
        self.head_text = nn.Linear(128, num_classes)
        self.head_visual = nn.Linear(128, num_classes)
        self.head_audio = nn.Linear(128, num_classes)
        # 添加事件单模态头
        self.head_event = nn.Linear(128, num_classes)
        # 多模态头
        if self.fusion_method == "sum":
            self.head_multi = nn.Linear(128, num_classes)
        else:
            self.head_multi = nn.Linear(128 * 4, num_classes)  # 修改：从128*3改为128*4

    def _ib_encode(self, x, mu_layer, logvar_layer):
        """
        信息瓶颈编码：给定输入特征 x，输出采样后的 f_m 以及对应 KL 散度（对 batch 取平均）。
        """
        mu = mu_layer(x)              # (B, D)
        logvar = logvar_layer(x)      # (B, D)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std            # 采样得到 f_m
        # KL[p(z|x) || N(0,I)]，先对特征维度求和，再对 batch 取平均
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - std.pow(2), dim=1).mean()
        return z, kl

    def _framework_forward(self, **kwargs):

        # ------- 低级特征准备 -------
        # Text 语义特征: (B, T_l, 768)
        all_phrase_semantic_fea = kwargs['all_phrase_semantic_fea']  # from dataloader, 已 pad 到统一长度
        # Visual 时序特征: (B, T_v, 512)
        visual_frames_fea = kwargs['visual_frames_fea']
        # Audio 情感特征: (B, 768) 或 (B, 1, 768)
        raw_audio_emo = kwargs['raw_audio_emo']
        if raw_audio_emo.dim() == 3:
            # (B, 1, 768) -> (B, 768)
            raw_audio_emo = raw_audio_emo.squeeze(1)

        # Step I: Conv1D + 简单编码，得到低级模态特征 f_m
        # Text
        x_l = all_phrase_semantic_fea.transpose(1, 2)  # (B, 768, T_l)
        f_l_low = self.text_conv(x_l).transpose(1, 2)  # (B, T_l, 128)
        # Visual
        x_v = visual_frames_fea.transpose(1, 2)  # (B, 512, T_v)
        f_v_low = self.visual_conv(x_v).transpose(1, 2)  # (B, T_v, 128)
        # Audio
        f_a_low = self.audio_proj(raw_audio_emo).unsqueeze(1)  # (B, 1, 128)

        # 添加事件特征处理（输入形状: (B, 512)）
        event_fea = kwargs.get('event_fea')  # (B, 512)
        if event_fea is not None:
            # 确保事件特征在正确的设备上
            if event_fea.device != raw_audio_emo.device:
                event_fea = event_fea.to(raw_audio_emo.device)
            # 通过事件编码器得到 (B, 128)
            f_e_emb = self.event_encoder(event_fea)  # (B, 512) -> (B, 128)
            f_e_low = f_e_emb.unsqueeze(1)  # (B, 1, 128)
            f_e_vec = f_e_emb  # (B, 128)
        else:
            # 如果事件特征不存在，使用零向量
            f_e_vec = torch.zeros(raw_audio_emo.shape[0], 128).to(raw_audio_emo.device)
            f_e_low = f_e_vec.unsqueeze(1)
            f_e_emb = f_e_vec

        # Step III: 高级特征编码 (Transformer / FFN)
        f_l_high = self.text_encoder(f_l_low)  # (B, T_l, 128)
        f_v_high = self.visual_encoder(f_v_low)  # (B, T_v, 128)
        # 对音频直接使用 FFN
        f_a_high = self.audio_ffn(f_a_low.squeeze(1))  # (B, 128)
        # 事件特征已经通过encoder，直接使用
        f_e_high = f_e_emb  # (B, 128)

        # 对文本、视觉做时序汇聚，得到固定维度 embedding
        f_l_emb = f_l_high.mean(dim=1)  # (B, 128)
        f_v_emb = f_v_high.mean(dim=1)  # (B, 128)
        f_a_emb = f_a_high  # (B, 128)
        # f_e_emb 已经在上面计算好了

        # ===== 信息瓶颈：对各模态高层特征做 VIB 压缩，得到去噪后的 f_m =====
        f_l_ib, kl_l = self._ib_encode(f_l_emb, self.ib_text_mu, self.ib_text_logvar)
        f_v_ib, kl_v = self._ib_encode(f_v_emb, self.ib_visual_mu, self.ib_visual_logvar)
        f_a_ib, kl_a = self._ib_encode(f_a_emb, self.ib_audio_mu, self.ib_audio_logvar)
        f_e_ib, kl_e = self._ib_encode(f_e_emb, self.ib_event_mu, self.ib_event_logvar)

        # 基于瓶颈特征的单模态 logits（用于 L_CE,m）
        ib_logits_l = self.ib_head_text(f_l_ib)
        ib_logits_v = self.ib_head_visual(f_v_ib)
        ib_logits_a = self.ib_head_audio(f_a_ib)
        ib_logits_e = self.ib_head_event(f_e_ib)

        # 使用去噪后的 f_m 计算 Router 权重
        f_concat = torch.cat([f_l_ib, f_v_ib, f_a_ib, f_e_ib], dim=-1)  # (B, 512)
        logits_router = self.router_mlp(f_concat)  # (B, 4)
        m_w = torch.softmax(logits_router / self.temperature, dim=-1)  # (B, 4)

        # Step IV: 动态融合 (加权求和 / 加权拼接) - 包含事件特征
        w_l = m_w[:, 0].unsqueeze(-1)  # (B, 1)
        w_v = m_w[:, 1].unsqueeze(-1)  # (B, 1)
        w_a = m_w[:, 2].unsqueeze(-1)  # (B, 1)
        w_e = m_w[:, 3].unsqueeze(-1)  # (B, 1)

        if self.fusion_method == "sum":
            f_c = w_l * f_l_emb + w_v * f_v_emb + w_a * f_a_emb + w_e * f_e_emb  # (B, 128)
        else:
            f_c = torch.cat([w_l * f_l_emb, w_v * f_v_emb, w_a * f_a_emb, w_e * f_e_emb], dim=-1)  # (B, 512)

        # Step V: 多模态与单模态预测头
        logits_l = self.head_text(f_l_emb)     # (B, 2)
        logits_v = self.head_visual(f_v_emb)   # (B, 2)
        logits_a = self.head_audio(f_a_emb)    # (B, 2)
        logits_e = self.head_event(f_e_emb)    # (B, 2) 新增
        logits_c = self.head_multi(f_c)        # (B, 2)

        return {
            "logits_c": logits_c,
            "logits_l": logits_l,
            "logits_v": logits_v,
            "logits_a": logits_a,
            "logits_e": logits_e,  # 新增
            "router_weight": m_w,
            "f_l_emb": f_l_emb,
            "f_v_emb": f_v_emb,
            "f_a_emb": f_a_emb,
            "f_e_emb": f_e_emb,  # 新增
            "f_c_emb": f_c,
            # 信息瓶颈相关输出（供 Trainer 计算 L_IB）
            "ib_kl_l": kl_l,
            "ib_kl_v": kl_v,
            "ib_kl_a": kl_a,
            "ib_kl_e": kl_e,
            "ib_logits_l": ib_logits_l,
            "ib_logits_v": ib_logits_v,
            "ib_logits_a": ib_logits_a,
            "ib_logits_e": ib_logits_e,
        }

    def forward(self, use_framework: bool = False, **kwargs):

        if use_framework:
            return self._framework_forward(**kwargs)

        output_AE = self.content_branch(**kwargs)
        output_TE = self.editing_branch(**kwargs)
        output = output_AE * self.tanh(output_TE)
        return output, output_AE, output_TE