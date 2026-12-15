"""
模块 5（终极优化版）：PyTorch GRU+目标注意力三时间尺度软门控多任务网络（GRU-Attn MMoE）
------------------------------------------------------------------------------------------
核心架构：
  1. 专家 E0（实时序列专家）为 **GRU + DIN 目标注意力序列编码器**：
     - 读取刚看完的前 12 条已完成视频有序张量 (B, 12, 10)（互动、深看、完播、观看时长、相对时长、
       视频原时长与跨场景切换标记，只用当前曝光之前的记录）
     - 1 层 GRU 捕获分钟级有序刷屏心流演化，叠加当前候选视频表征 hc 驱动的 DIN Target Attention
  2. 回归头使用锐化 L1 损失（SmoothL1 beta=0.015，权重 3.5）直击连续相对观看时长 NMAE。
  3. 统一对比协议（修正版）：
     - 单塔 MLP / 固定权重 5 专家 / 软门控 MMoE 全部使用相同的 3 个种子、只在 train 上训练并早停于 val，
       报告种子均值±标准差与 3 种子集成，三者口径完全一致（mmoe_ladder_test_preds.npz 供配对检验）；
     - 软门控 MMoE 另按 val 锁定的轮数在 train+val (<=11/02) 上重训 3 种子集成，用于与同样重训的 GBDT 融合。
  4. 融合：主结果使用预先固定的 50/50 等权融合（不在 test 上调参）；
     同时报告在 val 上为每个任务寻优的融合权重作为敏感性分析（注意 MMoE 的 val 预测来自以 val 早停的模型，
     对 MMoE 略偏乐观）。
  5. 可解释性：记录三项任务的全部门控；案例按公开规则选取（类别内按预测值取中位数，含失败案例）；
     专家屏蔽实验检验门控权重是否真实反映各专家对预测的贡献。
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from utils_eval import (
    OUT_DATA,
    OUT_RES,
    evaluate_business_lift,
    evaluate_predictions,
    get_feature_sets,
    load_full_dataframe,
    within_user_auc,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.25):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.ln2 = nn.LayerNorm(out_dim)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        h = self.drop(self.act(self.ln1(self.fc1(x))))
        h = self.ln2(self.fc2(h) + self.skip(x))
        return self.act(h)


class SingleTowerMTL(nn.Module):
    """特征拼接多任务单塔 MLP 对照基线。"""
    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        self.head_eng = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 1))
        self.head_deep = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 1))
        self.head_rel = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x_all):
        h = self.in_proj(x_all)
        h = self.act(h + self.block1(h))
        return (
            self.head_eng(h).squeeze(-1),
            self.head_deep(h).squeeze(-1),
            torch.sigmoid(self.head_rel(h).squeeze(-1)),
            None,
        )


class SingleTowerGRUAttn(nn.Module):
    """单塔 MLP + GRU-TargetAttention 对照（直接拼接全特征与序列编码，无专家分组与门控）。"""
    def __init__(self, in_dim: int, d_content: int, seq_dim: int = 10, hidden_seq: int = 48, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        exp_dim = 112
        self.content_enc = MLPBlock(d_content, 176, exp_dim, dropout=dropout)
        self.seq_in = nn.Sequential(
            nn.Linear(seq_dim, hidden_seq),
            nn.LayerNorm(hidden_seq),
            nn.GELU(),
        )
        self.gru = nn.GRU(input_size=hidden_seq, hidden_size=hidden_seq, num_layers=1, batch_first=True)
        self.q_proj = nn.Linear(exp_dim, hidden_seq)
        self.attn_net = nn.Sequential(
            nn.Linear(hidden_seq * 4, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )
        self.trunk = SingleTowerMTL(in_dim + hidden_seq * 2, hidden=hidden, dropout=dropout)

    def forward(self, x_all, x_seq, x_c):
        hc = self.content_enc(x_c)
        valid_mask = x_seq[:, :, 0] > 0.5
        has_any = valid_mask.any(dim=1, keepdim=True).float()
        s_emb = self.seq_in(x_seq)
        gru_out, h_n = self.gru(s_emb)
        h_last = h_n.squeeze(0) * has_any
        q = self.q_proj(hc).unsqueeze(1).expand_as(gru_out)
        din_in = torch.cat([gru_out, q, gru_out * q, gru_out - q], dim=-1)
        logits = self.attn_net(din_in).squeeze(-1).masked_fill(~valid_mask, -1e4)
        w = torch.softmax(logits, dim=-1) * valid_mask.float()
        h_attn = torch.sum(gru_out * w.unsqueeze(-1), dim=1) * has_any
        return self.trunk(torch.cat([x_all, h_last, h_attn], dim=-1))


class RealtimeGRUAttentionExpert(nn.Module):
    """
    专家 E0：1 层 GRU + DIN Target Attention 实时序列专家
      - 输入 x_seq: (B, 12, 10)，ch0 为有效步掩码（1=真实已完成历史视频，0=左侧零填充）
      - 输入 hc   : (B, exp_dim)，当前候选视频的多模态内容/时长/热度表征（作为 DIN Attention Query）
      - 输入 x_rt : (B, d_rt)，实时汇总统计、连赞/连划动量与实时 BGE 语义匹配
    """
    def __init__(self, seq_dim: int, d_rt: int, exp_dim: int, hidden_seq: int = 48, dropout: float = 0.25):
        super().__init__()
        self.seq_in = nn.Sequential(
            nn.Linear(seq_dim, hidden_seq),
            nn.LayerNorm(hidden_seq),
            nn.GELU(),
        )
        self.gru = nn.GRU(input_size=hidden_seq, hidden_size=hidden_seq, num_layers=1, batch_first=True)
        self.q_proj = nn.Linear(exp_dim, hidden_seq)
        # DIN-style activation unit: [H, Q, H*Q, H-Q] -> scalar attention logit
        self.attn_net = nn.Sequential(
            nn.Linear(hidden_seq * 4, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )
        self.fuse = MLPBlock(d_rt + exp_dim + hidden_seq * 2, 192, exp_dim, dropout=dropout)

    def forward(self, x_seq, x_rt, hc):
        # x_seq: (B, L, D)
        valid_mask = x_seq[:, :, 0] > 0.5  # (B, L)
        has_any = valid_mask.any(dim=1, keepdim=True).float()  # (B, 1)

        s_emb = self.seq_in(x_seq)  # (B, L, H)
        gru_out, h_n = self.gru(s_emb)  # gru_out: (B, L, H), h_n: (1, B, H)
        h_last = h_n.squeeze(0) * has_any  # (B, H)

        q = self.q_proj(hc).unsqueeze(1).expand_as(gru_out)  # (B, L, H)
        din_in = torch.cat([gru_out, q, gru_out * q, gru_out - q], dim=-1)  # (B, L, 4H)
        logits = self.attn_net(din_in).squeeze(-1)  # (B, L)
        logits = logits.masked_fill(~valid_mask, -1e4)
        w = torch.softmax(logits, dim=-1) * valid_mask.float()  # (B, L)
        h_attn = torch.sum(gru_out * w.unsqueeze(-1), dim=1) * has_any  # (B, H)

        return self.fuse(torch.cat([x_rt, hc, h_last, h_attn], dim=-1))


class ThreeTimescaleGatedMMoE(nn.Module):
    """
    三时间尺度 GRU-Attention 软门控多任务网络（5 专家）
      E0: 实时序列专家（GRU + DIN Target Attention，分钟级有序心流）
      E1: 短期习惯专家（近 3 天）
      E2: 长期人格专家（前 25 天 + 时长分桶观看习惯）
      E3: 跨场景与画像专家（搜索/商城/客服 + user_profile）
      E4: 纯内容专家（视频时长/热度/负反馈/认证/BGE 32维主题）
    """
    def __init__(
        self,
        d_content: int,
        d_rt: int,
        d_short: int,
        d_long: int,
        d_cross: int,
        d_prof: int,
        d_gate: int,
        seq_dim: int = 10,
        exp_dim: int = 112,
        dropout: float = 0.25,
        mode: str = "soft_gate",
    ):
        super().__init__()
        self.mode = mode
        self.content_enc = MLPBlock(d_content, 176, exp_dim, dropout=dropout)

        # 5 specialized experts (E0 upgraded to GRU + Target Attention!)
        self.exp_rt = RealtimeGRUAttentionExpert(seq_dim, d_rt, exp_dim, hidden_seq=48, dropout=dropout)
        self.exp_short = MLPBlock(d_short + exp_dim, 160, exp_dim, dropout=dropout)
        self.exp_long = MLPBlock(d_long + exp_dim, 160, exp_dim, dropout=dropout)
        self.exp_cross = MLPBlock(d_cross + d_prof + exp_dim, 144, exp_dim, dropout=0.38)
        self.exp_content = MLPBlock(exp_dim, 144, exp_dim, dropout=dropout)

        # PLE-style lightweight shared skip for smooth cross-timescale interaction
        self.shared_skip = MLPBlock(d_content + d_rt + d_short + d_long, 192, exp_dim, dropout=0.28)
        self.skip_scale = nn.Parameter(torch.full((3,), 0.25))

        if mode == "soft_gate":
            self.gates = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_gate, 64),
                    nn.LayerNorm(64),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(64, 5),
                )
                for _ in range(3)
            ])
        else:
            self.fixed_logits = nn.Parameter(torch.zeros(3, 5))

        self.towers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(exp_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.18),
                nn.Linear(64, 1),
            )
            for _ in range(3)
        ])
        # 专家屏蔽实验用：expert_mask (5,) 置 0 的专家其门控权重清零后重新归一化；skip_off=True 关闭共享旁路
        self.expert_mask = None
        self.skip_off = False

    def forward(self, x_seq, x_c, x_rt, x_s, x_l, x_cr, x_p, x_g):
        hc = self.content_enc(x_c)
        e0 = self.exp_rt(x_seq, x_rt, hc)
        e1 = self.exp_short(torch.cat([x_s, hc], dim=-1))
        e2 = self.exp_long(torch.cat([x_l, hc], dim=-1))
        e3 = self.exp_cross(torch.cat([x_cr, x_p, hc], dim=-1))
        e4 = self.exp_content(hc)
        h_shared = self.shared_skip(torch.cat([x_c, x_rt, x_s, x_l], dim=-1))

        E = torch.stack([e0, e1, e2, e3, e4], dim=1)  # (B, 5, exp_dim)

        outs = []
        gate_list = []
        for t in range(3):
            if self.mode == "soft_gate":
                g_w = torch.softmax(self.gates[t](x_g), dim=-1)  # (B, 5)
            else:
                g_w = torch.softmax(self.fixed_logits[t], dim=-1).unsqueeze(0).expand(x_c.size(0), -1)
            if self.expert_mask is not None:
                g_w = g_w * self.expert_mask
                g_w = g_w / g_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            h_t = torch.sum(E * g_w.unsqueeze(-1), dim=1)
            if not self.skip_off:
                h_t = h_t + torch.sigmoid(self.skip_scale[t]) * h_shared
            outs.append(self.towers[t](h_t).squeeze(-1))
            gate_list.append(g_w)

        gates_all = torch.stack(gate_list, dim=1)  # (B, 3, 5)
        return outs[0], outs[1], torch.sigmoid(outs[2]), gates_all


def fit_scalers_and_tensors(
    df_tr, df_val, df_te,
    seq_tr, seq_val, seq_te,
    col_groups: dict[str, list[str]],
    device: torch.device,
):
    out = {"train": {}, "val": {}, "test": {}}
    for gname, cols in col_groups.items():
        sc = StandardScaler()
        x_tr = np.clip(sc.fit_transform(df_tr[cols].values.astype(np.float32)), -5.0, 5.0).astype(np.float32)
        x_val = np.clip(sc.transform(df_val[cols].values.astype(np.float32)), -5.0, 5.0).astype(np.float32)
        x_te = np.clip(sc.transform(df_te[cols].values.astype(np.float32)), -5.0, 5.0).astype(np.float32)
        out["train"][gname] = torch.from_numpy(x_tr).to(device)
        out["val"][gname] = torch.from_numpy(x_val).to(device)
        out["test"][gname] = torch.from_numpy(x_te).to(device)

    out["train"]["seq"] = torch.from_numpy(seq_tr.astype(np.float32)).to(device)
    out["val"]["seq"] = torch.from_numpy(seq_val.astype(np.float32)).to(device)
    out["test"]["seq"] = torch.from_numpy(seq_te.astype(np.float32)).to(device)
    return out


def build_model(model_type: str, tensors: dict, device: torch.device):
    if model_type == "single_mlp":
        return SingleTowerMTL(tensors["train"]["all"].shape[1]).to(device)
    if model_type == "single_mlp_gru_attn":
        return SingleTowerGRUAttn(
            in_dim=tensors["train"]["all"].shape[1],
            d_content=tensors["train"]["c"].shape[1],
            seq_dim=tensors["train"]["seq"].shape[2],
        ).to(device)
    mode = "soft_gate" if model_type == "soft_gated_mmoe" else "fixed_blend"
    return ThreeTimescaleGatedMMoE(
        d_content=tensors["train"]["c"].shape[1],
        d_rt=tensors["train"]["rt"].shape[1],
        d_short=tensors["train"]["s"].shape[1],
        d_long=tensors["train"]["l"].shape[1],
        d_cross=tensors["train"]["cr"].shape[1],
        d_prof=tensors["train"]["p"].shape[1],
        d_gate=tensors["train"]["g"].shape[1],
        seq_dim=tensors["train"]["seq"].shape[2],
        exp_dim=112,
        dropout=0.25,
        mode=mode,
    ).to(device)


@torch.no_grad()
def predict_split(model, model_type: str, tensors: dict, split_name: str, N: int):
    model.eval()
    pe = np.zeros(N, dtype=np.float32)
    pd_ = np.zeros(N, dtype=np.float32)
    pr = np.zeros(N, dtype=np.float32)
    gates_out = np.zeros((N, 3, 5), dtype=np.float32) if model_type not in ("single_mlp", "single_mlp_gru_attn") else None
    bs = 8192
    sp = tensors[split_name]
    for s in range(0, N, bs):
        e = min(s + bs, N)
        if model_type == "single_mlp":
            le, ld, r_hat, _ = model(sp["all"][s:e])
        elif model_type == "single_mlp_gru_attn":
            le, ld, r_hat, _ = model(sp["all"][s:e], sp["seq"][s:e], sp["c"][s:e])
        else:
            le, ld, r_hat, g_w = model(
                sp["seq"][s:e], sp["c"][s:e], sp["rt"][s:e], sp["s"][s:e],
                sp["l"][s:e], sp["cr"][s:e], sp["p"][s:e], sp["g"][s:e],
            )
            gates_out[s:e] = g_w.cpu().numpy()
        pe[s:e] = torch.sigmoid(le).cpu().numpy()
        pd_[s:e] = torch.sigmoid(ld).cpu().numpy()
        pr[s:e] = r_hat.cpu().numpy()
    return pe, pd_, pr, gates_out


def train_one_model(
    model_type: str,
    tensors: dict,
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    device: torch.device,
    seed: int = 42,
    epochs: int = 28,
    batch_size: int = 2048,
    lr: float = 9.0e-4,
):
    set_seed(seed)
    N_tr = len(df_tr)
    ye_tr = torch.from_numpy(df_tr["y_engage"].values.astype(np.float32)).to(device)
    yd_tr = torch.from_numpy(df_tr["y_deep10"].values.astype(np.float32)).to(device)
    yr_tr = torch.from_numpy(df_tr["y_rel_ratio"].values.astype(np.float32)).to(device)

    model = build_model(model_type, tensors, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    bce = nn.BCEWithLogitsLoss()
    # Sharp SmoothL1 (beta=0.015) directly optimizes NMAE while remaining smooth near 0!
    sharp_l1 = nn.SmoothL1Loss(beta=0.015, reduction="none")

    best_score = -1e9
    best_state = None
    best_ep = 0
    patience = 7
    no_imp = 0

    sp_tr = tensors["train"]
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for s in range(0, N_tr, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            if model_type == "single_mlp":
                le, ld, r_hat, _ = model(sp_tr["all"][idx])
            elif model_type == "single_mlp_gru_attn":
                le, ld, r_hat, _ = model(sp_tr["all"][idx], sp_tr["seq"][idx], sp_tr["c"][idx])
            else:
                le, ld, r_hat, _ = model(
                    sp_tr["seq"][idx], sp_tr["c"][idx], sp_tr["rt"][idx], sp_tr["s"][idx],
                    sp_tr["l"][idx], sp_tr["cr"][idx], sp_tr["p"][idx], sp_tr["g"][idx],
                )

            ye, yd, yr = ye_tr[idx], yd_tr[idx], yr_tr[idx]
            loss_e = bce(le, ye)
            loss_d = bce(ld, yd)
            valid_r = (yr >= 0).float()
            loss_r = (sharp_l1(r_hat, torch.clamp(yr, 0.0, 1.0)) * valid_r).sum() / (valid_r.sum() + 1e-6)
            loss = 2.0 * loss_e + 1.0 * loss_d + 3.5 * loss_r
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        pe_v, pd_v, pr_v, _ = predict_split(model, model_type, tensors, "val", len(df_val))
        vm = evaluate_predictions(df_val, pe_v, pd_v, pr_v)
        comp_score = (
            0.35 * vm["eng_within_user_auc"]
            + 0.25 * vm["eng_global_auc"]
            + 0.20 * vm["deep_within_user_auc"]
            + 0.20 * (1.0 - vm["rel_nmae"])
        )
        if comp_score > best_score:
            best_score = comp_score
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    pe_v, pd_v, pr_v, _ = predict_split(model, model_type, tensors, "val", len(df_val))
    pe_t, pd_t, pr_t, gates_t = predict_split(model, model_type, tensors, "test", len(df_te))
    val_m = evaluate_predictions(df_val, pe_v, pd_v, pr_v)
    te_m = evaluate_predictions(df_te, pe_t, pd_t, pr_t)
    return {
        "best_epoch": best_ep,
        "val": val_m,
        "test": te_m,
        "val_preds": (pe_v, pd_v, pr_v),
        "test_preds": (pe_t, pd_t, pr_t),
        "test_gates": gates_t,
    }


def refit_trainval_model(
    model_type: str,
    tensors: dict,
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    device: torch.device,
    seed: int,
    n_epochs: int,
    batch_size: int = 2048,
    lr: float = 9.0e-4,
):
    """按验证集锁定的精确轮数在 train+val (<=11/02) 上严格因果重训，吸收 10 月末最近演化。"""
    set_seed(seed)
    tv_tensors = {
        k: torch.cat([tensors["train"][k], tensors["val"][k]], dim=0)
        for k in ("all", "seq", "c", "rt", "s", "l", "cr", "p", "g")
    }
    ye_tv = torch.from_numpy(np.concatenate([df_tr["y_engage"].values, df_val["y_engage"].values]).astype(np.float32)).to(device)
    yd_tv = torch.from_numpy(np.concatenate([df_tr["y_deep10"].values, df_val["y_deep10"].values]).astype(np.float32)).to(device)
    yr_tv = torch.from_numpy(np.concatenate([df_tr["y_rel_ratio"].values, df_val["y_rel_ratio"].values]).astype(np.float32)).to(device)
    N_tv = len(ye_tv)

    model = build_model(model_type, tensors, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 10), eta_min=5e-5)
    bce = nn.BCEWithLogitsLoss()
    sharp_l1 = nn.SmoothL1Loss(beta=0.015, reduction="none")

    for _ in range(n_epochs):
        model.train()
        perm = torch.randperm(N_tv, device=device)
        for s in range(0, N_tv, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            if model_type == "single_mlp":
                le, ld, r_hat, _ = model(tv_tensors["all"][idx])
            elif model_type == "single_mlp_gru_attn":
                le, ld, r_hat, _ = model(tv_tensors["all"][idx], tv_tensors["seq"][idx], tv_tensors["c"][idx])
            else:
                le, ld, r_hat, _ = model(
                    tv_tensors["seq"][idx], tv_tensors["c"][idx], tv_tensors["rt"][idx], tv_tensors["s"][idx],
                    tv_tensors["l"][idx], tv_tensors["cr"][idx], tv_tensors["p"][idx], tv_tensors["g"][idx],
                )
            ye, yd, yr = ye_tv[idx], yd_tv[idx], yr_tv[idx]
            valid_r = (yr >= 0).float()
            loss_r = (sharp_l1(r_hat, torch.clamp(yr, 0.0, 1.0)) * valid_r).sum() / (valid_r.sum() + 1e-6)
            loss = 2.0 * bce(le, ye) + 1.0 * bce(ld, yd) + 3.5 * loss_r
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    pe_t, pd_t, pr_t, gates_t = predict_split(model, model_type, tensors, "test", len(df_te))
    return pe_t, pd_t, pr_t, gates_t, model


def refit_trainval_mmoe(
    tensors: dict,
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    device: torch.device,
    seed: int,
    n_epochs: int,
    batch_size: int = 2048,
    lr: float = 9.0e-4,
):
    """兼容旧接口：调用通用 refit_trainval_model('soft_gated_mmoe', ...)。"""
    return refit_trainval_model("soft_gated_mmoe", tensors, df_tr, df_val, df_te, device, seed, n_epochs, batch_size, lr)


def tune_blend_weights_on_val(df_val: pd.DataFrame, gb_val: dict, nn_val: tuple):
    """在验证集（val，10/27–11/02）上为三项任务分别寻找 GBDT 与 GRU-Attn MMoE 的融合权重（敏感性分析，不触碰 test）。
    网格包含 0 与 1（允许退化为单模型）；MMoE 的 val 预测来自以 val 早停的模型，结果对 MMoE 略偏乐观。"""
    uids = df_val["uid"].values
    ye = df_val["y_engage"].values.astype(np.int32)
    yd = df_val["y_deep10"].values.astype(np.int32)
    yr = df_val["y_rel_ratio"].values.astype(np.float64)
    valid_r = yr >= 0.0

    grid = np.linspace(0.0, 1.0, 21)

    best_we, best_se = 0.55, -1e9
    for w in grid:
        p = w * gb_val["p_eng"] + (1.0 - w) * nn_val[0]
        wu, _ = within_user_auc(uids, ye, p)
        if wu > best_se:
            best_se, best_we = wu, float(w)

    best_wd, best_sd = 0.55, -1e9
    for w in grid:
        p = w * gb_val["p_deep"] + (1.0 - w) * nn_val[1]
        wu, _ = within_user_auc(uids, yd, p)
        if wu > best_sd:
            best_sd, best_wd = wu, float(w)

    best_wr, best_sr = 0.50, 1e9
    for w in grid:
        p = w * gb_val["p_rel"] + (1.0 - w) * nn_val[2]
        nmae = float(np.mean(np.abs(yr[valid_r] - p[valid_r])))
        if nmae < best_sr:
            best_sr, best_wr = nmae, float(w)

    return {"w_gbdt_eng": best_we, "w_gbdt_deep": best_wd, "w_gbdt_rel": best_wr}


def analyze_gates(df_te: pd.DataFrame, gates: np.ndarray) -> dict:
    """深入分析 5 专家三时间尺度软门控权重随任务、实时心流、跨场景上下文、近 3 天活跃度与语义漂移的动态路由。"""
    tasks = ["engage", "deep10", "rel_ratio"]
    experts = ["realtime", "short_3d", "long_25d", "cross_prof", "content"]
    out = {
        "overall_mean_by_task": {},
        "by_rt_flow_state": {},
        "by_post_cross_context": {},
        "by_short_active_days": {},
        "by_sem_drift_quartile": {},
    }

    for ti, tn in enumerate(tasks):
        g = gates[:, ti, :]
        out["overall_mean_by_task"][tn] = {
            experts[ei]: {"mean": float(g[:, ei].mean()), "std": float(g[:, ei].std())}
            for ei in range(5)
        }

    prev_e = df_te["rt_prev1_eng"].values
    sk_s = df_te["rt_skip_streak"].values
    r3_d = df_te["rt_r3_deep10_rate"].values
    flow_masks = [
        ("连划冷却(≥3连秒划)", (sk_s >= 3) & (prev_e == 0)),
        ("常规刷屏", (sk_s < 3) & (prev_e == 0) & (r3_d < 0.65)),
        ("深看心流(近3条深看)", (prev_e == 0) & (r3_d >= 0.65)),
        ("刚发生互动(前1条赞评)", prev_e >= 0.5),
    ]
    for flab, m in flow_masks:
        if m.sum() == 0:
            continue
        out["by_rt_flow_state"][flab] = {
            "n": int(m.sum()),
            **{tn: {experts[ei]: float(gates[m, ti, ei].mean()) for ei in range(5)} for ti, tn in enumerate(tasks)},
        }

    s_search = np.expm1(df_te["rt_x_steps_since_search"].values)
    s_mall = np.expm1(df_te["rt_x_steps_since_mall"].values)
    s_cs = np.expm1(df_te["rt_x_steps_since_cs"].values)
    ctx_masks = [
        ("平时纯刷视频", (s_search > 10.5) & (s_mall > 10.5) & (s_cs > 10.5)),
        ("刚搜索后(≤10条)", s_search <= 10.5),
        ("刚逛商城后(≤10条)", s_mall <= 10.5),
    ]
    for clab, m in ctx_masks:
        if m.sum() == 0:
            continue
        out["by_post_cross_context"][clab] = {
            "n": int(m.sum()),
            **{tn: {experts[ei]: float(gates[m, ti, ei].mean()) for ei in range(5)} for ti, tn in enumerate(tasks)},
        }

    sh_days = df_te["sh_active_days"].values
    for dval in (0, 1, 2, 3):
        m = sh_days == dval
        if m.sum() == 0:
            continue
        out["by_short_active_days"][str(dval)] = {
            "n": int(m.sum()),
            **{tn: {experts[ei]: float(gates[m, ti, ei].mean()) for ei in range(5)} for ti, tn in enumerate(tasks)},
        }

    valid_drift = (df_te["sem_has_sh_comb"].values > 0.5) & (df_te["sem_has_lg_comb"].values > 0.5)
    drifts = df_te.loc[valid_drift, "sem_drift_sh_lg"].values
    qs = np.quantile(drifts, [0.0, 0.25, 0.5, 0.75, 1.0])
    for qi, qname in enumerate(["Q1_最稳定", "Q2_较稳定", "Q3_较偏移", "Q4_剧烈偏移"]):
        lo, hi = qs[qi], qs[qi + 1]
        m = valid_drift & (df_te["sem_drift_sh_lg"].values >= lo) & (df_te["sem_drift_sh_lg"].values <= hi)
        out["by_sem_drift_quartile"][qname] = {
            "n": int(m.sum()),
            "drift_range": [float(lo), float(hi)],
            **{tn: {experts[ei]: float(gates[m, ti, ei].mean()) for ei in range(5)} for ti, tn in enumerate(tasks)},
        }
    return out


EXPERTS = ["realtime", "short_3d", "long_25d", "cross_prof", "content"]
TASKS = ["engage", "deep10", "rel_ratio"]
CASE_SELECTION_RULE = (
    "每个类别先按公开条件筛出全部符合的测试样本（成功类案例排除重复曝光），"
    "再按该类别的排序分数取中位数那一条作为“典型样本”，不挑最优；同时给出该类别的样本数与整体表现。"
)


def extract_case_studies(df_te: pd.DataFrame, p_eng_mmoe, p_deep_mmoe, p_rel_mmoe, gates: np.ndarray,
                         p_eng_gb: np.ndarray, p_eng_hyb: np.ndarray) -> list[dict]:
    """按公开规则选取案例：成功、对比与失败各类别均取类别内中位数样本，并附类别级统计。"""
    cases = []
    has_snip = df_te["video_text_snippet"].fillna("").str.len().values >= 12
    ye = df_te["y_engage"].values
    yd = df_te["y_deep10"].values
    uids = df_te["uid"].values
    rep = df_te["is_repeat_exposure"].values == 1
    sh_days = df_te["sh_active_days"].values
    # 同一用户内的预测排序百分位（1 = 该用户所有测试视频中最靠前）
    pct_hyb = pd.Series(p_eng_hyb).groupby(uids).rank(pct=True).values

    def median_pick(elig, score):
        ids = np.where(elig)[0]
        order = ids[np.argsort(score[ids], kind="stable")]
        return int(order[len(order) // 2])

    def pack(idx, key, tag, desc, elig, rank_by):
        r = df_te.iloc[idx]
        rec = {
            "case_key": key,
            "case_type": tag,
            "explanation": desc,
            "selection_rule": CASE_SELECTION_RULE,
            "rank_by": rank_by,
            "category_n": int(elig.sum()),
            "category_n_users": int(np.unique(uids[elig]).size),
            "category_engage_rate": float(ye[elig].mean()),
            "category_deep10_rate": float(yd[elig].mean()),
            "category_mean_pred_eng_mmoe": float(p_eng_mmoe[elig].mean()),
            "category_mean_pred_eng_gbdt": float(p_eng_gb[elig].mean()),
            "category_mean_user_pct_hybrid": float(pct_hyb[elig].mean()),
            "uid": str(r["uid"]),
            "date": str(r["date"]),
            "video_text_snippet": str(r["video_text_snippet"]),
            "duration_sec": float(r["duration"]),
            "y_engage": int(r["y_engage"]),
            "y_deep10": int(r["y_deep10"]),
            "y_rel_ratio": float(r["y_rel_ratio"]),
            "is_repeat_exposure": int(r["is_repeat_exposure"]),
            "rt_r10_eng_rate": float(r["rt_r10_eng_rate"]),
            "rt_prev1_eng": int(r["rt_prev1_eng"]),
            "rt_skip_streak": float(r["rt_skip_streak"]),
            "sh_active_days": int(r["sh_active_days"]),
            "lg_active_days": int(r["lg_active_days"]),
            "sem_sim_sh_comb": float(r["sem_sim_sh_comb"]),
            "sem_sim_lg_eng": float(r["sem_sim_lg_eng"]),
            "rt_sem_sim_last_eng": float(r["rt_sem_sim_last_eng"]),
            "pred_eng_mmoe": float(p_eng_mmoe[idx]),
            "pred_eng_gbdt": float(p_eng_gb[idx]),
            "pred_eng_hybrid": float(p_eng_hyb[idx]),
            "user_pct_hybrid": float(pct_hyb[idx]),
            "pred_deep_mmoe": float(p_deep_mmoe[idx]),
            "pred_rel_mmoe": float(p_rel_mmoe[idx]),
        }
        for ti, tshort in enumerate(("eng", "deep", "rel")):
            for ei, eshort in enumerate(("rt", "short", "long", "cross", "content")):
                rec[f"gate_{tshort}_{eshort}"] = float(gates[idx, ti, ei])
        return rec

    # 1. 实时心流 + 语义共振的真实互动
    m1 = has_snip & ~rep & (ye == 1) & (df_te["rt_prev1_eng"].values == 1) & (df_te["sem_sim_lg_eng"].values > 0.55)
    if m1.any():
        cases.append(pack(median_pick(m1, p_eng_mmoe), "rt_flow_semantic_pos", "实时心流+语义共振正例",
                          "前一条视频刚发生互动、且当前视频与长期互动兴趣语义接近（sem_sim_lg_eng>0.55）的真实互动样本",
                          m1, "MMoE 互动预测值"))

    # 2. 近 3 天无记录用户的深看样本（门控变化用全体测试样本的数据说明，不做预设结论）
    m2 = has_snip & ~rep & (sh_days == 0) & (df_te["lg_active_days"].values >= 5) & (yd == 1)
    if m2.any() and (sh_days == 0).any() and (sh_days > 0).any():
        g0 = gates[sh_days == 0, 1, :].mean(axis=0)
        g1 = gates[sh_days > 0, 1, :].mean(axis=0)
        desc2 = (
            f"近 3 天无观看记录、但长期活跃 ≥5 天的真实深看样本。全体测试样本中，深看任务门控从“近 3 天有记录”到“无记录”："
            f"实时 {g1[0]*100:.1f}%→{g0[0]*100:.1f}%，短期 {g1[1]*100:.1f}%→{g0[1]*100:.1f}%，"
            f"长期 {g1[2]*100:.1f}%→{g0[2]*100:.1f}%"
        )
        cases.append(pack(median_pick(m2, p_deep_mmoe), "short_gap_deep", "近 3 天断档用户的深看样本", desc2, m2, "MMoE 深看预测值"))

    # 3. 连续划走 + 全站高赞的真实负例
    m3 = (has_snip & ~rep & (ye == 0) & (yd == 0) & (df_te["pop_log_like"].values > 7.5)
          & (df_te["rt_skip_streak"].values >= 3) & (df_te["lg_vid_eng_rate"].values > 0.04))
    if m3.any():
        cases.append(pack(median_pick(m3, p_eng_mmoe), "skip_streak_hot_neg", "连划冷却+热门失配负例",
                          "全站高赞（曝光前点赞数 >1800）但用户正处于连续划走（≥3 条）状态的真实负例",
                          m3, "MMoE 互动预测值"))

    # 4/5. MMoE 与 GBDT 在真实互动样本上的双向分歧（成对给出，避免只展示有利一侧）
    diff = p_eng_mmoe - p_eng_gb
    m4 = has_snip & ~rep & (ye == 1) & (diff > 0.08)
    m5 = has_snip & ~rep & (ye == 1) & (diff < -0.08)
    pair_note = f"真实互动样本中 MMoE 比 GBDT 高 0.08 以上的 {int(m4.sum())} 条，GBDT 比 MMoE 高 0.08 以上的 {int(m5.sum())} 条"
    if m4.any():
        cases.append(pack(median_pick(m4, diff), "mmoe_beats_gbdt", "MMoE 优于 GBDT 的正例", pair_note, m4, "MMoE−GBDT 差值"))
    if m5.any():
        cases.append(pack(median_pick(m5, -diff), "gbdt_beats_mmoe", "GBDT 优于 MMoE 的正例", pair_note, m5, "GBDT−MMoE 差值"))

    # 6. 失败案例：融合模型全局 Top 1% 中的假阳性
    k1 = max(1, int(len(df_te) * 0.01))
    top1 = np.zeros(len(df_te), dtype=bool)
    top1[np.argsort(-p_eng_hyb)[:k1]] = True
    m6 = has_snip & top1 & (ye == 0)
    if m6.any():
        desc6 = (f"融合模型全局 Top 1%（{k1} 条）中的假阳性共 {int((top1 & (ye == 0)).sum())} 条，"
                 f"其中重复曝光占 {rep[top1 & (ye == 0)].mean()*100:.1f}%")
        cases.append(pack(median_pick(m6, p_eng_hyb), "false_positive_top1", "失败案例：高置信假阳性", desc6, m6, "融合模型互动预测值"))

    # 7. 失败案例：被排在该用户后半段的真实互动
    m7 = has_snip & ~rep & (ye == 1) & (pct_hyb <= 0.5)
    if m7.any():
        desc7 = (f"真实互动却被排在该用户全部测试视频后 50% 的样本：占全部真实互动的 "
                 f"{((ye == 1) & (pct_hyb <= 0.5)).sum() / max((ye == 1).sum(), 1) * 100:.1f}%")
        cases.append(pack(median_pick(m7, p_eng_hyb), "missed_positive", "失败案例：漏判的真实互动", desc7, m7, "融合模型互动预测值"))

    return cases


def ensemble_predict(models: list, tensors: dict, N: int, expert_mask=None, skip_off: bool = False):
    pe, pd_, pr = np.zeros(N), np.zeros(N), np.zeros(N)
    for mdl in models:
        dev = next(mdl.parameters()).device
        mdl.expert_mask = None if expert_mask is None else torch.tensor(expert_mask, dtype=torch.float32, device=dev)
        mdl.skip_off = skip_off
        a, b, c, _ = predict_split(mdl, "soft_gated_mmoe", tensors, "test", N)
        pe += a / len(models)
        pd_ += b / len(models)
        pr += c / len(models)
        mdl.expert_mask = None
        mdl.skip_off = False
    return pe, pd_, pr


def expert_masking_analysis(models: list, tensors: dict, df_te: pd.DataFrame, gates_ens: np.ndarray) -> dict:
    """专家屏蔽：逐个把某专家的门控权重清零（其余重新归一化），观察各任务指标变化；
    并关闭共享旁路 / 关闭全部专家，检验预测究竟依赖门控专家还是绕过门控的共享旁路。"""
    from scipy.stats import spearmanr

    N = len(df_te)
    keys = ["eng_within_user_auc", "eng_global_auc", "eng_pr_auc", "deep_within_user_auc", "deep_global_auc", "rel_nmae"]
    base = evaluate_predictions(df_te, *ensemble_predict(models, tensors, N))
    out = {
        "note": "门控权重≠特征重要性：若某专家平均门控很高但屏蔽后指标几乎不变，说明门控权重不能直接解读为“模型依赖该专家”。",
        "baseline": {k: base[k] for k in keys},
        "mask_one_expert": {},
    }
    for ei, en in enumerate(EXPERTS):
        mask = np.ones(5, dtype=np.float32)
        mask[ei] = 0.0
        mm = evaluate_predictions(df_te, *ensemble_predict(models, tensors, N, expert_mask=mask))
        out["mask_one_expert"][en] = {
            "mean_gate_by_task": {tn: float(gates_ens[:, ti, ei].mean()) for ti, tn in enumerate(TASKS)},
            **{f"delta_{k}": float(mm[k] - base[k]) for k in keys},
        }
        print(f"     mask {en:10s} | ΔEngWU={mm['eng_within_user_auc']-base['eng_within_user_auc']:+.4f} "
              f"ΔDeepWU={mm['deep_within_user_auc']-base['deep_within_user_auc']:+.4f} ΔNMAE={mm['rel_nmae']-base['rel_nmae']:+.4f}", flush=True)
    mm = evaluate_predictions(df_te, *ensemble_predict(models, tensors, N, skip_off=True))
    out["shared_skip_off"] = {f"delta_{k}": float(mm[k] - base[k]) for k in keys}
    mm = evaluate_predictions(df_te, *ensemble_predict(models, tensors, N, expert_mask=np.zeros(5, dtype=np.float32)))
    out["all_experts_off_skip_only"] = {f"delta_{k}": float(mm[k] - base[k]) for k in keys}

    # 门控大小与屏蔽损失的一致性（每个任务 5 个专家的 Spearman，仅作描述）
    drop_key = {"engage": ("delta_eng_within_user_auc", -1.0), "deep10": ("delta_deep_within_user_auc", -1.0), "rel_ratio": ("delta_rel_nmae", 1.0)}
    out["gate_vs_drop_spearman"] = {}
    for tn, (dk, sign) in drop_key.items():
        gate_v = [out["mask_one_expert"][en]["mean_gate_by_task"][tn] for en in EXPERTS]
        drop_v = [sign * out["mask_one_expert"][en][dk] for en in EXPERTS]
        out["gate_vs_drop_spearman"][tn] = float(spearmanr(gate_v, drop_v).statistic)
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, prof_cols = load_full_dataframe()
    fsets = get_feature_sets(prof_cols)
    seq_npz = OUT_DATA / "rt_seq_12.npz"
    if seq_npz.exists():
        rt_seq = np.load(seq_npz)["rt_seq"]
    else:
        rt_seq = np.load(OUT_DATA / "rt_seq_12.npy")
    assert len(rt_seq) == len(df), f"rt_seq length mismatch: {len(rt_seq)} vs {len(df)}"

    m_tr = (df["split"] == "train").values
    m_val = (df["split"] == "val").values
    m_te = (df["split"] == "test").values

    df_tr = df.loc[m_tr].reset_index(drop=True)
    df_val = df.loc[m_val].reset_index(drop=True)
    df_te = df.loc[m_te].reset_index(drop=True)
    seq_tr, seq_val, seq_te = rt_seq[m_tr], rt_seq[m_val], rt_seq[m_te]
    del rt_seq

    col_groups = {
        "all": fsets["full_all"],
        "c": fsets["mmoe_content"],
        "rt": fsets["mmoe_rt"],
        "s": fsets["mmoe_short"],
        "l": fsets["mmoe_long"],
        "cr": fsets["mmoe_cross"],
        "p": fsets["mmoe_profile"],
        "g": fsets["mmoe_gate"],
    }
    n_full = len(fsets["full_all"])
    print(f"[05] Preparing standardized GPU tensors + rt_seq(12x10) on {device} | train={len(df_tr):,} | dims: " +
          ", ".join(f"{k}={len(v)}" for k, v in col_groups.items()))
    tensors = fit_scalers_and_tensors(df_tr, df_val, df_te, seq_tr, seq_val, seq_te, col_groups, device)

    out_json = {
        "device": str(device),
        "branch_dims": {k: len(v) for k, v in col_groups.items()},
        "seq_shape": [int(seq_tr.shape[1]), int(seq_tr.shape[2])],
        "models": {},
        "business_lift": {},
    }

    # 1–3. 统一协议的模型阶梯：单塔 MLP / 固定权重 5 专家 / 软门控 MMoE，均为相同 3 种子、train-only、val 早停
    seeds = [42, 1024, 2026]
    key_metrics = ["eng_global_auc", "eng_pr_auc", "eng_within_user_auc", "eng_within_user_auc_norepeat",
                   "deep_global_auc", "deep_within_user_auc", "deep_acc_05", "rel_nmae", "rel_spearman"]

    def run_seeds(model_type: str):
        runs = []
        val_ens = [np.zeros(len(df_val), dtype=np.float64) for _ in range(3)]
        te_ens = [np.zeros(len(df_te), dtype=np.float64) for _ in range(3)]
        g_ens = np.zeros((len(df_te), 3, 5), dtype=np.float64) if model_type not in ("single_mlp", "single_mlp_gru_attn") else None
        for sd in seeds:
            t1 = time.time()
            r = train_one_model(model_type, tensors, df_tr, df_val, df_te, device, seed=sd)
            runs.append({"seed": sd, "best_epoch": r["best_epoch"], "val": r["val"], "test": r["test"]})
            for i in range(3):
                val_ens[i] += r["val_preds"][i] / len(seeds)
                te_ens[i] += r["test_preds"][i] / len(seeds)
            if g_ens is not None:
                g_ens += r["test_gates"] / len(seeds)
            m = r["test"]
            print(f"     {model_type:24s} seed={sd:4d} (ep={r['best_epoch']:2d}, {time.time()-t1:5.0f}s) | "
                  f"Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f}, PR={m['eng_pr_auc']:.4f}) | "
                  f"Deep={m['deep_global_auc']:.4f} (WU={m['deep_within_user_auc']:.4f}) | NMAE={m['rel_nmae']:.4f}", flush=True)
        stats = {
            k: {"mean": float(np.mean([x["test"][k] for x in runs])), "std": float(np.std([x["test"][k] for x in runs]))}
            for k in key_metrics
        }
        return runs, stats, evaluate_predictions(df_val, *val_ens), evaluate_predictions(df_te, *te_ens), val_ens, te_ens, g_ens

    ladder_labels = {
        "single_mlp": f"单塔多任务 MLP（{n_full} 维全特征直接拼接）",
        "single_mlp_gru_attn": "单塔 MLP + GRU-Attn（全特征拼接 + 近期 12 条有序序列，无专家分组）",
        "fixed_blend_dual_expert": "固定权重 5 专家网络（含 GRU-Attn，无样本级门控）",
        "soft_gated_mmoe": "GRU-Attn 三时间尺度软门控 MMoE",
    }
    if "--only-single-gru-attn" in sys.argv:
        mt = "single_mlp_gru_attn"
        mlabel = ladder_labels[mt]
        res_path = OUT_RES / "mmoe_results.json"
        lad_path = OUT_RES / "mmoe_ladder_test_preds.npz"
        existing_json = json.loads(res_path.read_text(encoding="utf-8"))
        with np.load(lad_path) as zf:
            old_lad = {k: zf[k] for k in zf.files}

        ladder_n_params = {}
        for arch in ladder_labels:
            tmp_m = build_model(arch, tensors, device)
            ladder_n_params[arch] = int(sum(p.numel() for p in tmp_m.parameters() if p.requires_grad))
            del tmp_m

        print(f"\n[05] Incremental run: {mt} (params={ladder_n_params[mt]:,}) x {len(seeds)} seeds (train-only + val early stop)...", flush=True)
        t_mt0 = time.time()
        runs, stats, ens_val, ens_te, val_ens, te_ens, _ = run_seeds(mt)
        train_sec = float(time.time() - t_mt0)
        print(f"  >> {mt} 3-seed ensemble (train-only, {train_sec:.1f}s) | Eng={ens_te['eng_global_auc']:.4f} (WU={ens_te['eng_within_user_auc']:.4f}, "
              f"PR={ens_te['eng_pr_auc']:.4f}) | Deep={ens_te['deep_global_auc']:.4f} (WU={ens_te['deep_within_user_auc']:.4f}) | "
              f"NMAE={ens_te['rel_nmae']:.4f} | seed-mean WU={stats['eng_within_user_auc']['mean']:.4f}±{stats['eng_within_user_auc']['std']:.4f}", flush=True)

        new_entry = {
            "label": f"{mlabel}（3 种子集成，train-only）",
            "protocol": "3 seeds × train-only × val early stop",
            "n_params": ladder_n_params[mt],
            "train_seconds": train_sec,
            "best_epochs": [x["best_epoch"] for x in runs],
            "seed_stats": stats,
            "seeds": runs,
            "val": ens_val,
            "test": ens_te,
        }
        ordered_models = {}
        for k, v in existing_json["models"].items():
            if k == mt:
                continue
            ordered_models[k] = v
            if k == "single_mlp":
                ordered_models[mt] = new_entry
        if mt not in ordered_models:
            ordered_models[mt] = new_entry
        existing_json["models"] = ordered_models
        existing_json["ladder_n_params"] = ladder_n_params
        existing_json["protocol_note"] = (
            "单塔 MLP、单塔 MLP+GRU-Attn、固定权重 5 专家与软门控 MMoE 均使用相同 3 个种子、只在 train 上训练并以 val 早停，"
            "test 列为 3 种子集成；与 GBDT 融合的 soft_gated_mmoe 为按 val 锁定轮数在 train+val 上重训的版本。"
        )
        tmp_json = OUT_RES / "mmoe_results.tmp.json"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(existing_json, f, ensure_ascii=False, indent=2)
        os.replace(tmp_json, res_path)

        for i, t in enumerate(("eng", "deep", "rel")):
            old_lad[f"{mt}__{t}"] = np.asarray(te_ens[i], dtype=np.float32)
            old_lad[f"{mt}_val__{t}"] = np.asarray(val_ens[i], dtype=np.float32)
        tmp_lad = OUT_RES / "mmoe_ladder_test_preds.tmp.npz"
        np.savez_compressed(tmp_lad, **old_lad)
        os.replace(tmp_lad, lad_path)
        print(f"[05] Merged {mt} into mmoe_results.json & mmoe_ladder_test_preds.npz | Elapsed: {time.time() - t0:.1f}s")
        return

    if "--only-refit-single-gru-attn" in sys.argv:
        mt = "single_mlp_gru_attn"
        res_path = OUT_RES / "mmoe_results.json"
        gb_path = OUT_RES / "gbdt_test_preds.npz"
        existing_json = json.loads(res_path.read_text(encoding="utf-8"))
        if mt not in existing_json.get("models", {}):
            raise RuntimeError(f"Missing {mt} in mmoe_results.json; run --only-single-gru-attn first.")
        seed_runs_b = existing_json["models"][mt]["seeds"]
        assert [int(r["seed"]) for r in seed_runs_b] == seeds, f"Seed mismatch: {seed_runs_b}"
        with np.load(gb_path) as zgb:
            gb_ref = {k: zgb[k].astype(np.float64) for k in ("p_eng", "p_deep", "p_rel")}

        tmp_m = build_model(mt, tensors, device)
        n_params_b = int(sum(p.numel() for p in tmp_m.parameters() if p.requires_grad))
        del tmp_m

        refit_epochs = [max(8, int(sr["best_epoch"])) for sr in seed_runs_b]
        print(f"\n[05] Refitting 3-seed {mt} on train+val (<=11/02, strictly causal) for locked epochs={refit_epochs}...", flush=True)
        t_rf0 = time.time()
        pe_ens = np.zeros(len(df_te), dtype=np.float64)
        pd_ens = np.zeros(len(df_te), dtype=np.float64)
        pr_ens = np.zeros(len(df_te), dtype=np.float64)
        for sr, nep in zip(seed_runs_b, refit_epochs):
            t1 = time.time()
            pe_rf, pd_rf, pr_rf, _, _ = refit_trainval_model(
                mt, tensors, df_tr, df_val, df_te, device, seed=int(sr["seed"]), n_epochs=nep
            )
            pe_ens += pe_rf / len(seeds)
            pd_ens += pd_rf / len(seeds)
            pr_ens += pr_rf / len(seeds)
            print(f"     refit {mt} seed={sr['seed']:4d} ({nep} epochs, {time.time()-t1:.1f}s)", flush=True)
        refit_sec = float(time.time() - t_rf0)

        nn_te = evaluate_predictions(df_te, pe_ens, pd_ens, pr_ens)
        pe_hyb = 0.5 * (gb_ref["p_eng"] + pe_ens)
        pd_hyb = 0.5 * (gb_ref["p_deep"] + pd_ens)
        pr_hyb = 0.5 * (gb_ref["p_rel"] + pr_ens)
        hyb_te = evaluate_predictions(df_te, pe_hyb, pd_hyb, pr_hyb)
        print(
            f"  >> {mt} (Refit<=11/2, {refit_sec:.1f}s) | Eng={nn_te['eng_global_auc']:.4f} (WU={nn_te['eng_within_user_auc']:.4f}, PR={nn_te['eng_pr_auc']:.4f}) | "
            f"Deep WU={nn_te['deep_within_user_auc']:.4f} | NMAE={nn_te['rel_nmae']:.4f}",
            flush=True,
        )
        print(
            f"  >> Hybrid GBDT+{mt} 50/50 | Eng={hyb_te['eng_global_auc']:.4f} (WU={hyb_te['eng_within_user_auc']:.4f}, PR={hyb_te['eng_pr_auc']:.4f}) | "
            f"Deep WU={hyb_te['deep_within_user_auc']:.4f} | NMAE={hyb_te['rel_nmae']:.4f}",
            flush=True,
        )

        pred_path = OUT_RES / "single_mlp_gru_attn_refit_preds.npz"
        tmp_pred = OUT_RES / "single_mlp_gru_attn_refit_preds.tmp.npz"
        np.savez_compressed(
            tmp_pred,
            p_eng_nn=pe_ens.astype(np.float32),
            p_deep_nn=pd_ens.astype(np.float32),
            p_rel_nn=pr_ens.astype(np.float32),
            p_eng_hybrid=pe_hyb.astype(np.float32),
            p_deep_hybrid=pd_hyb.astype(np.float32),
            p_rel_hybrid=pr_hyb.astype(np.float32),
        )
        os.replace(tmp_pred, pred_path)

        k_nn_refit = "single_mlp_gru_attn_refit"
        k_hyb_b = "hybrid_gbdt_mlp_gru"
        entry_nn = {
            "label": "单塔 MLP + GRU-Attn（3 种子因果重训集成）",
            "protocol": "3 seeds × train+val causal refit using val-locked epochs",
            "n_params": n_params_b,
            "refit_epochs": refit_epochs,
            "refit_seconds": refit_sec,
            "test": nn_te,
        }
        entry_hyb = {
            "label": "深度 GBDT + 单塔 MLP+GRU-Attn 等权融合（50/50，预先固定）",
            "blend_weights": {"w_gbdt_eng": 0.50, "w_gbdt_deep": 0.50, "w_gbdt_rel": 0.50},
            "test": hyb_te,
        }
        ordered_models = {}
        for k, v in existing_json["models"].items():
            if k in (k_nn_refit, k_hyb_b):
                continue
            if k == "soft_gated_mmoe":
                ordered_models[k_nn_refit] = entry_nn
            if k == "hybrid_gbdt_mmoe":
                ordered_models[k_hyb_b] = entry_hyb
            ordered_models[k] = v
        if k_nn_refit not in ordered_models:
            ordered_models[k_nn_refit] = entry_nn
        if k_hyb_b not in ordered_models:
            ordered_models[k_hyb_b] = entry_hyb
        existing_json["models"] = ordered_models
        existing_json.setdefault("business_lift", {})[k_nn_refit] = evaluate_business_lift(df_te, pe_ens, pd_ens)
        existing_json["business_lift"][k_hyb_b] = evaluate_business_lift(df_te, pe_hyb, pd_hyb)

        tmp_json = OUT_RES / "mmoe_results.tmp.json"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(existing_json, f, ensure_ascii=False, indent=2)
        os.replace(tmp_json, res_path)
        print(f"[05] Saved {pred_path.name} and updated mmoe_results.json | Elapsed: {time.time() - t0:.1f}s")
        return
    ladder_preds = {}
    for mt, mlabel in ladder_labels.items():
        print(f"\n[05] Training {mt} x {len(seeds)} seeds (train-only + val early stop)...", flush=True)
        runs, stats, ens_val, ens_te, val_ens, te_ens, g_ens = run_seeds(mt)
        ladder_preds[mt] = te_ens
        print(f"  >> {mt} 3-seed ensemble (train-only) | Eng={ens_te['eng_global_auc']:.4f} (WU={ens_te['eng_within_user_auc']:.4f}, "
              f"PR={ens_te['eng_pr_auc']:.4f}) | Deep={ens_te['deep_global_auc']:.4f} (WU={ens_te['deep_within_user_auc']:.4f}) | "
              f"NMAE={ens_te['rel_nmae']:.4f} | seed-mean WU={stats['eng_within_user_auc']['mean']:.4f}±{stats['eng_within_user_auc']['std']:.4f}", flush=True)
        if mt == "soft_gated_mmoe":
            seed_runs = runs
            mmoe_val_ens = val_ens
            gates_ens_tr = g_ens
            out_json["models"]["soft_gated_mmoe_single_mean"] = {
                "label": f"{mlabel}（3 种子均值，train-only）", "seed_stats": stats, "seeds": runs,
            }
            out_json["models"]["soft_gated_mmoe_tronly"] = {
                "label": f"{mlabel}（3 种子集成，train-only）", "val": ens_val, "test": ens_te,
            }
        else:
            out_json["models"][mt] = {
                "label": f"{mlabel}（3 种子集成，train-only）",
                "protocol": "3 seeds × train-only × val early stop",
                "best_epochs": [x["best_epoch"] for x in runs],
                "seed_stats": stats,
                "seeds": runs,
                "val": ens_val,
                "test": ens_te,
            }
    out_json["protocol_note"] = (
        "单塔 MLP、固定权重 5 专家与软门控 MMoE 均使用相同 3 个种子、只在 train 上训练并以 val 早停，"
        "test 列为 3 种子集成；与 GBDT 融合的 soft_gated_mmoe 为按 val 锁定轮数在 train+val 上重训的版本。"
    )
    np.savez_compressed(
        OUT_RES / "mmoe_ladder_test_preds.npz",
        **{f"{mt}__{t}": np.asarray(v[i], dtype=np.float32) for mt, v in ladder_preds.items() for i, t in enumerate(("eng", "deep", "rel"))},
        **{f"soft_gated_mmoe_val__{t}": np.asarray(mmoe_val_ens[i], dtype=np.float32) for i, t in enumerate(("eng", "deep", "rel"))},
    )

    # 3b. Causal train+val refit (strictly <= 11/02) using exact val-locked best epochs
    print("\n[05] Refitting 3-seed GRU-Attn MMoE on train+val (<=11/02, strictly causal) for locked best epochs...", flush=True)
    pe_ens = np.zeros(len(df_te), dtype=np.float64)
    pd_ens = np.zeros(len(df_te), dtype=np.float64)
    pr_ens = np.zeros(len(df_te), dtype=np.float64)
    gates_ens = np.zeros((len(df_te), 3, 5), dtype=np.float64)
    refit_models = []
    for sr in seed_runs:
        t1 = time.time()
        pe_rf, pd_rf, pr_rf, g_rf, mdl = refit_trainval_mmoe(
            tensors, df_tr, df_val, df_te, device, seed=sr["seed"], n_epochs=max(8, sr["best_epoch"])
        )
        refit_models.append(mdl)
        pe_ens += pe_rf / len(seeds)
        pd_ens += pd_rf / len(seeds)
        pr_ens += pr_rf / len(seeds)
        gates_ens += g_rf / len(seeds)
        print(f"     refit seed={sr['seed']:4d} ({max(8, sr['best_epoch'])} epochs, {time.time()-t1:.0f}s)", flush=True)

    mmoe_ens_te = evaluate_predictions(df_te, pe_ens, pd_ens, pr_ens)
    out_json["models"]["soft_gated_mmoe"] = {
        "label": "GRU-Attn 三时间尺度软门控 MMoE（3 种子因果重训集成）",
        "test": mmoe_ens_te,
    }
    out_json["n_params_soft_gated_mmoe"] = int(sum(p.numel() for p in refit_models[0].parameters()))
    out_json["business_lift"]["soft_gated_mmoe"] = evaluate_business_lift(df_te, pe_ens, pd_ens)
    print(f"  >> MMoE 3-Seed (Refit<=11/2)| Eng={mmoe_ens_te['eng_global_auc']:.4f} (WU={mmoe_ens_te['eng_within_user_auc']:.4f}, PR={mmoe_ens_te['eng_pr_auc']:.4f}) | "
          f"Deep={mmoe_ens_te['deep_global_auc']:.4f} (WU={mmoe_ens_te['deep_within_user_auc']:.4f}, Acc={mmoe_ens_te['deep_acc_05']*100:.2f}%) | NMAE={mmoe_ens_te['rel_nmae']:.4f}", flush=True)

    # 4. 融合：主结果为预先固定的 50/50；val 寻优权重作为敏感性分析
    gb_npz = np.load(OUT_RES / "gbdt_test_preds.npz")
    gb_val_npz = np.load(OUT_RES / "gbdt_val_preds.npz")
    bw = {"w_gbdt_eng": 0.50, "w_gbdt_deep": 0.50, "w_gbdt_rel": 0.50}
    out_json["blend_weights"] = bw

    def blend(w):
        return (
            w["w_gbdt_eng"] * gb_npz["p_eng"] + (1.0 - w["w_gbdt_eng"]) * pe_ens,
            w["w_gbdt_deep"] * gb_npz["p_deep"] + (1.0 - w["w_gbdt_deep"]) * pd_ens,
            w["w_gbdt_rel"] * gb_npz["p_rel"] + (1.0 - w["w_gbdt_rel"]) * pr_ens,
        )

    pe_hyb, pd_hyb, pr_hyb = blend(bw)
    hyb_te = evaluate_predictions(df_te, pe_hyb, pd_hyb, pr_hyb)
    out_json["models"]["hybrid_gbdt_mmoe"] = {
        "label": "深度 GBDT + GRU-Attn MMoE 等权融合（50/50，预先固定）",
        "blend_weights": bw,
        "test": hyb_te,
    }

    bw_val = tune_blend_weights_on_val(
        df_val, {"p_eng": gb_val_npz["p_eng"], "p_deep": gb_val_npz["p_deep"], "p_rel": gb_val_npz["p_rel"]}, tuple(mmoe_val_ens)
    )
    pe_hv, pd_hv, pr_hv = blend(bw_val)
    out_json["blend_weights_val_tuned"] = bw_val
    out_json["models"]["hybrid_gbdt_mmoe_valtuned"] = {
        "label": "深度 GBDT + GRU-Attn MMoE（按 val 寻优的逐任务融合权重，敏感性分析）",
        "blend_weights": bw_val,
        "note": "权重在 val 上用 train-only 模型寻优后套用到 train+val 重训模型；MMoE 的 val 预测来自以 val 早停的模型，对 MMoE 略偏乐观。",
        "test": evaluate_predictions(df_te, pe_hv, pd_hv, pr_hv),
    }
    out_json["business_lift"]["gbdt_full"] = evaluate_business_lift(df_te, gb_npz["p_eng"], gb_npz["p_deep"])
    out_json["business_lift"]["hybrid_gbdt_mmoe"] = evaluate_business_lift(df_te, pe_hyb, pd_hyb)
    bl = out_json["business_lift"]["hybrid_gbdt_mmoe"]
    print(f"\n[05] Fusion 50/50 vs val-tuned GBDT weights: eng={bw_val['w_gbdt_eng']:.2f}, deep={bw_val['w_gbdt_deep']:.2f}, rel={bw_val['w_gbdt_rel']:.2f}")
    print(f"  >> Hybrid GBDT+MMoE  | Eng={hyb_te['eng_global_auc']:.4f} (WU={hyb_te['eng_within_user_auc']:.4f}, PR={hyb_te['eng_pr_auc']:.4f}) | "
          f"Deep={hyb_te['deep_global_auc']:.4f} (WU={hyb_te['deep_within_user_auc']:.4f}, Acc={hyb_te['deep_acc_05']*100:.2f}%) | NMAE={hyb_te['rel_nmae']:.4f}")
    hv = out_json["models"]["hybrid_gbdt_mmoe_valtuned"]["test"]
    print(f"  >> Hybrid val-tuned  | Eng={hv['eng_global_auc']:.4f} (WU={hv['eng_within_user_auc']:.4f}, PR={hv['eng_pr_auc']:.4f}) | "
          f"Deep WU={hv['deep_within_user_auc']:.4f} | NMAE={hv['rel_nmae']:.4f}")
    print(f"  >> Business Lift (Hybrid): Top1%={bl['engage_topk']['top_1pct']['hit_rate']*100:.2f}% ({bl['engage_topk']['top_1pct']['lift']:.1f}x, "
          f"{bl['engage_topk']['top_1pct']['n_users']} users) | Top5%={bl['engage_topk']['top_5pct']['hit_rate']*100:.2f}% | "
          f"Within-User Top20/Bot20={bl['engage_within_user_ratio']:.2f}x", flush=True)

    cases = extract_case_studies(df_te, pe_ens, pd_ens, pr_ens, gates_ens, gb_npz["p_eng"], pe_hyb)
    with open(OUT_RES / "case_studies.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    print(f"[05] Saved {len(cases)} case studies (median-of-category selection) to {OUT_RES / 'case_studies.json'}")

    # 5. 门控分析 + 专家屏蔽忠实度检验
    gate_analysis = analyze_gates(df_te, gates_ens)
    print("\n[05] Expert-masking faithfulness analysis on the refit ensemble...", flush=True)
    gate_analysis["expert_masking"] = expert_masking_analysis(refit_models, tensors, df_te, gates_ens)
    gate_analysis["train_only_overall_mean_by_task"] = {
        tn: {EXPERTS[ei]: float(gates_ens_tr[:, ti, ei].mean()) for ei in range(5)} for ti, tn in enumerate(TASKS)
    }
    with open(OUT_RES / "mmoe_gate_analysis.json", "w", encoding="utf-8") as f:
        json.dump(gate_analysis, f, ensure_ascii=False, indent=2)

    gate_cols = {}
    for ti, tshort in enumerate(("eng", "deep", "rel")):
        for ei, eshort in enumerate(("rt", "short", "long", "cross", "content")):
            gate_cols[f"g_{tshort}_{eshort}"] = gates_ens[:, ti, ei].astype(np.float32)
    gate_df = pd.DataFrame({
        "uid": df_te["uid"].values,
        "date": df_te["date"].values,
        "sh_active_days": df_te["sh_active_days"].values,
        "rt_prev1_eng": df_te["rt_prev1_eng"].values,
        "rt_skip_streak": df_te["rt_skip_streak"].values,
        "sem_drift_sh_lg": df_te["sem_drift_sh_lg"].values,
        "is_repeat_exposure": df_te["is_repeat_exposure"].values,
        "p_eng_mmoe": pe_ens.astype(np.float32),
        "p_deep_mmoe": pd_ens.astype(np.float32),
        "p_rel_mmoe": pr_ens.astype(np.float32),
        "p_eng_hybrid": pe_hyb.astype(np.float32),
        "p_deep_hybrid": pd_hyb.astype(np.float32),
        "p_rel_hybrid": pr_hyb.astype(np.float32),
        **gate_cols,
    })
    gate_df.to_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet", index=False)

    with open(OUT_RES / "mmoe_results.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(f"[05] Saved mmoe_results.json & mmoe_gate_analysis.json | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
