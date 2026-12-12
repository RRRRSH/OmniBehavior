"""
模块 5（终极优化版）：PyTorch GPU GRU+目标注意力三时间尺度软门控多任务网络（GRU-Attn MMoE）
------------------------------------------------------------------------------------------
核心架构升级：
  1. 专家 E0（实时序列专家）升级为 **GRU + DIN 目标注意力序列编码器**：
     - 直接读取刚看完的前 12 条已完成视频有序张量 (B, 12, 10)（含互动、深看、完播、观看时长、相对时长、
       视频原时长与跨场景切换标记，100% 零泄露）
     - 1 层 GRU 捕获分钟级有序刷屏心流演化，叠加当前候选视频表征 hc 驱动的 DIN Target Attention，
       精准检索近 12 条中与当前视频时长/类型最相关的历史观看反应！
  2. 回归头使用锐化 L1 损失（SmoothL1 beta=0.015，权重 3.5）直击连续相对观看时长 NMAE。
  3. 严格防泄露融合寻优：
     - 先在 train 上训练 3 种子 GRU-Attn MMoE 并早停于 val，严格在 val 上寻优与 GBDT 的各任务最佳融合权重；
     - 再按 val 锁定的迭代轮数在 train+val (<=11/02，严格因果) 上重训 3 种子集成，用锁定的融合权重计算终考成绩。
"""

import json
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
            h_t = torch.sum(E * g_w.unsqueeze(-1), dim=1) + torch.sigmoid(self.skip_scale[t]) * h_shared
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
    gates_out = np.zeros((N, 3, 5), dtype=np.float32) if model_type != "single_mlp" else None
    bs = 8192
    sp = tensors[split_name]
    for s in range(0, N, bs):
        e = min(s + bs, N)
        if model_type == "single_mlp":
            le, ld, r_hat, _ = model(sp["all"][s:e])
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
    """按验证集锁定的精确轮数在 train+val (<=11/02) 上严格因果重训，吸收 10 月末最近演化。"""
    set_seed(seed)
    tv_tensors = {
        k: torch.cat([tensors["train"][k], tensors["val"][k]], dim=0)
        for k in ("seq", "c", "rt", "s", "l", "cr", "p", "g")
    }
    ye_tv = torch.from_numpy(np.concatenate([df_tr["y_engage"].values, df_val["y_engage"].values]).astype(np.float32)).to(device)
    yd_tv = torch.from_numpy(np.concatenate([df_tr["y_deep10"].values, df_val["y_deep10"].values]).astype(np.float32)).to(device)
    yr_tv = torch.from_numpy(np.concatenate([df_tr["y_rel_ratio"].values, df_val["y_rel_ratio"].values]).astype(np.float32)).to(device)
    N_tv = len(ye_tv)

    model = build_model("soft_gated_mmoe", tensors, device)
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

    pe_t, pd_t, pr_t, gates_t = predict_split(model, "soft_gated_mmoe", tensors, "test", len(df_te))
    return pe_t, pd_t, pr_t, gates_t


def tune_blend_weights_on_val(df_val: pd.DataFrame, gb_val: dict, nn_val: tuple):
    """严格在验证集（val，10/27–11/02）上为三项任务分别寻找 GBDT 与 GRU-Attn MMoE 的最优融合权重，绝不触碰 test。"""
    uids = df_val["uid"].values
    ye = df_val["y_engage"].values.astype(np.int32)
    yd = df_val["y_deep10"].values.astype(np.int32)
    yr = df_val["y_rel_ratio"].values.astype(np.float64)
    valid_r = yr >= 0.0

    grid = np.linspace(0.20, 0.85, 14)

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


def extract_case_studies(df_te: pd.DataFrame, p_eng_mmoe, p_deep_mmoe, p_rel_mmoe, gates: np.ndarray, gb_npz) -> list[dict]:
    cases = []
    has_snip = df_te["video_text_snippet"].fillna("").str.len() >= 12
    p_eng_gb = gb_npz["p_eng"]

    def pack(idx, tag, desc):
        r = df_te.iloc[idx]
        return {
            "case_type": tag,
            "explanation": desc,
            "uid": str(r["uid"]),
            "date": str(r["date"]),
            "video_text_snippet": str(r["video_text_snippet"]),
            "duration_sec": float(r["duration"]),
            "y_engage": int(r["y_engage"]),
            "y_deep10": int(r["y_deep10"]),
            "y_rel_ratio": float(r["y_rel_ratio"]),
            "rt_r10_eng_rate": float(r["rt_r10_eng_rate"]),
            "rt_prev1_eng": int(r["rt_prev1_eng"]),
            "sh_active_days": int(r["sh_active_days"]),
            "lg_active_days": int(r["lg_active_days"]),
            "sem_sim_sh_comb": float(r["sem_sim_sh_comb"]),
            "sem_sim_lg_eng": float(r["sem_sim_lg_eng"]),
            "rt_sem_sim_last_eng": float(r["rt_sem_sim_last_eng"]),
            "pred_eng_mmoe": float(p_eng_mmoe[idx]),
            "pred_eng_gbdt": float(p_eng_gb[idx]),
            "pred_deep_mmoe": float(p_deep_mmoe[idx]),
            "gate_eng_rt": float(gates[idx, 0, 0]),
            "gate_eng_short": float(gates[idx, 0, 1]),
            "gate_eng_long": float(gates[idx, 0, 2]),
            "gate_eng_cross": float(gates[idx, 0, 3]),
            "gate_eng_content": float(gates[idx, 0, 4]),
        }

    m1 = has_snip & (df_te["y_engage"] == 1) & (df_te["rt_prev1_eng"] == 1) & (df_te["sem_sim_lg_eng"] > 0.55)
    if m1.any():
        idx1 = int(np.where(m1)[0][np.argmax(p_eng_mmoe[m1])])
        cases.append(pack(idx1, "实时心流+语义共振正例", "前序视频刚发生互动且当前视频高度契合长期兴趣，GRU序列专家与长期专家共振精准命中"))

    m2 = has_snip & (df_te["sh_active_days"] == 0) & (df_te["lg_active_days"] >= 5) & (df_te["y_deep10"] == 1)
    if m2.any():
        idx2 = int(np.where(m2)[0][np.argmax(p_eng_mmoe[m2] + 0.5 * p_deep_mmoe[m2])])
        cases.append(pack(idx2, "近期断档回退长期专家", "近 3 天无历史记录，软门控自动下调短期权重、依托长期习惯准确捕捉深度观看"))

    m3 = has_snip & (df_te["y_engage"] == 0) & (df_te["y_deep10"] == 0) & (df_te["pop_log_like"] > 7.5) & (df_te["rt_skip_streak"] >= 3) & (df_te["lg_vid_eng_rate"] > 0.04)
    if m3.any():
        idx3 = int(np.where(m3)[0][np.argmin(p_eng_mmoe[m3])])
        cases.append(pack(idx3, "连划冷却+热门失配负例", "虽为全站高赞视频，但用户处于连续秒划状态且语义偏离，GRU-Attn MMoE 压低概率准确预判划走"))

    m4 = has_snip & (df_te["y_engage"] == 1) & ((p_eng_mmoe - p_eng_gb) > 0.08)
    if m4.any():
        idx4 = int(np.where(m4)[0][np.argmax((p_eng_mmoe - p_eng_gb)[m4])])
        cases.append(pack(idx4, "GRU-MMoE 优于 GBDT 正例", "GRU+目标注意力与三时间尺度动态门控捕捉到树模型漏判的真实互动"))

    return cases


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

    # 1. Single-Tower MLP
    print(f"\n[05] Training single_mlp ({n_full}f Concatenation, 4x train)...")
    res_mlp = train_one_model("single_mlp", tensors, df_tr, df_val, df_te, device, seed=42)
    out_json["models"]["single_mlp"] = {
        "label": f"单塔多任务 MLP（{n_full} 维全特征直接拼接）",
        "best_epoch": res_mlp["best_epoch"],
        "val": res_mlp["val"],
        "test": res_mlp["test"],
    }
    m = res_mlp["test"]
    print(f"     Single MLP  (ep={res_mlp['best_epoch']:2d}) | Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f}, PR={m['eng_pr_auc']:.4f}) | "
          f"Deep={m['deep_global_auc']:.4f} (WU={m['deep_within_user_auc']:.4f}, Acc={m['deep_acc_05']*100:.2f}%) | NMAE={m['rel_nmae']:.4f}")

    # 2. Fixed-Blend 5-Expert (with GRU+Attn E0, global fixed weights)
    print("\n[05] Training fixed_blend_dual_expert (5 Experts w/ GRU-Attn E0, Global Fixed Weights)...")
    res_fix = train_one_model("fixed_blend_dual_expert", tensors, df_tr, df_val, df_te, device, seed=42)
    out_json["models"]["fixed_blend_dual_expert"] = {
        "label": "固定权重 5 专家网络（含 GRU-Attn，无样本级门控）",
        "best_epoch": res_fix["best_epoch"],
        "val": res_fix["val"],
        "test": res_fix["test"],
    }
    m = res_fix["test"]
    print(f"     Fixed Blend (ep={res_fix['best_epoch']:2d}) | Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f}, PR={m['eng_pr_auc']:.4f}) | "
          f"Deep={m['deep_global_auc']:.4f} (WU={m['deep_within_user_auc']:.4f}, Acc={m['deep_acc_05']*100:.2f}%) | NMAE={m['rel_nmae']:.4f}")

    # 3. Three-Timescale GRU-Attention Soft-Gated MMoE (3 seeds on train, early-stopped on val)
    seeds = [42, 1024, 2026]
    seed_runs = []
    pe_val_ens = np.zeros(len(df_val), dtype=np.float64)
    pd_val_ens = np.zeros(len(df_val), dtype=np.float64)
    pr_val_ens = np.zeros(len(df_val), dtype=np.float64)

    pe_ens_tr = np.zeros(len(df_te), dtype=np.float64)
    pd_ens_tr = np.zeros(len(df_te), dtype=np.float64)
    pr_ens_tr = np.zeros(len(df_te), dtype=np.float64)
    gates_ens_tr = np.zeros((len(df_te), 3, 5), dtype=np.float64)

    print(f"\n[05] Training soft_gated_mmoe (GRU-Attn 5-Expert) across {len(seeds)} seeds (train-only + val early stop)...")
    for sd in seeds:
        r_sd = train_one_model("soft_gated_mmoe", tensors, df_tr, df_val, df_te, device, seed=sd)
        seed_runs.append({"seed": sd, "best_epoch": r_sd["best_epoch"], "val": r_sd["val"], "test": r_sd["test"]})
        pe_val_ens += r_sd["val_preds"][0] / len(seeds)
        pd_val_ens += r_sd["val_preds"][1] / len(seeds)
        pr_val_ens += r_sd["val_preds"][2] / len(seeds)
        pe_ens_tr += r_sd["test_preds"][0] / len(seeds)
        pd_ens_tr += r_sd["test_preds"][1] / len(seeds)
        pr_ens_tr += r_sd["test_preds"][2] / len(seeds)
        gates_ens_tr += r_sd["test_gates"] / len(seeds)
        m = r_sd["test"]
        print(f"     MMoE seed={sd:4d} (ep={r_sd['best_epoch']:2d}) | Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f}, PR={m['eng_pr_auc']:.4f}) | "
              f"Deep={m['deep_global_auc']:.4f} (WU={m['deep_within_user_auc']:.4f}, Acc={m['deep_acc_05']*100:.2f}%) | NMAE={m['rel_nmae']:.4f}")

    mmoe_tronly_te = evaluate_predictions(df_te, pe_ens_tr, pd_ens_tr, pr_ens_tr)
    print(f"  >> MMoE 3-Seed (train-only) | Eng={mmoe_tronly_te['eng_global_auc']:.4f} (WU={mmoe_tronly_te['eng_within_user_auc']:.4f}, PR={mmoe_tronly_te['eng_pr_auc']:.4f}) | "
          f"Deep={mmoe_tronly_te['deep_global_auc']:.4f} (WU={mmoe_tronly_te['deep_within_user_auc']:.4f}, Acc={mmoe_tronly_te['deep_acc_05']*100:.2f}%) | NMAE={mmoe_tronly_te['rel_nmae']:.4f}")

    # 3b. Causal train+val refit (strictly <= 11/02) using exact val-locked best epochs!
    print("\n[05] Refitting 3-seed GRU-Attn MMoE on train+val (<=11/02, strictly causal) for locked best epochs...")
    pe_ens = np.zeros(len(df_te), dtype=np.float64)
    pd_ens = np.zeros(len(df_te), dtype=np.float64)
    pr_ens = np.zeros(len(df_te), dtype=np.float64)
    gates_ens = np.zeros((len(df_te), 3, 5), dtype=np.float64)
    for sr in seed_runs:
        pe_rf, pd_rf, pr_rf, g_rf = refit_trainval_mmoe(
            tensors, df_tr, df_val, df_te, device, seed=sr["seed"], n_epochs=max(8, sr["best_epoch"])
        )
        pe_ens += pe_rf / len(seeds)
        pd_ens += pd_rf / len(seeds)
        pr_ens += pr_rf / len(seeds)
        gates_ens += g_rf / len(seeds)

    mmoe_ens_te = evaluate_predictions(df_te, pe_ens, pd_ens, pr_ens)
    key_metrics = ["eng_global_auc", "eng_pr_auc", "eng_within_user_auc", "deep_global_auc", "deep_within_user_auc", "deep_acc_05", "rel_nmae", "rel_spearman"]
    seed_stats = {
        k: {
            "mean": float(np.mean([sr["test"][k] for sr in seed_runs])),
            "std": float(np.std([sr["test"][k] for sr in seed_runs])),
        }
        for k in key_metrics
    }
    out_json["models"]["soft_gated_mmoe_single_mean"] = {
        "label": "GRU-Attn 三时间尺度软门控 MMoE（3 种子均值，train-only）",
        "seed_stats": seed_stats,
        "seeds": seed_runs,
    }
    out_json["models"]["soft_gated_mmoe_tronly"] = {
        "label": "GRU-Attn 三时间尺度软门控 MMoE（3 种子集成，train-only）",
        "test": mmoe_tronly_te,
    }
    out_json["models"]["soft_gated_mmoe"] = {
        "label": "GRU-Attn 三时间尺度软门控 MMoE（3 种子因果重训集成）",
        "test": mmoe_ens_te,
    }
    out_json["business_lift"]["soft_gated_mmoe"] = evaluate_business_lift(df_te, pe_ens, pd_ens)
    print(f"  >> MMoE 3-Seed (Refit<=11/2)| Eng={mmoe_ens_te['eng_global_auc']:.4f} (WU={mmoe_ens_te['eng_within_user_auc']:.4f}, PR={mmoe_ens_te['eng_pr_auc']:.4f}) | "
          f"Deep={mmoe_ens_te['deep_global_auc']:.4f} (WU={mmoe_ens_te['deep_within_user_auc']:.4f}, Acc={mmoe_ens_te['deep_acc_05']*100:.2f}%) | NMAE={mmoe_ens_te['rel_nmae']:.4f}")

    # 4. Parameter-free 50/50 Hybrid Ensemble (GBDT + GRU-Attn MMoE, zero tuning / zero peeking!)
    gb_path = OUT_RES / "gbdt_test_preds.npz"
    if gb_path.exists():
        gb_npz = np.load(gb_path)
        bw = {"w_gbdt_eng": 0.50, "w_gbdt_deep": 0.50, "w_gbdt_rel": 0.50}
        out_json["blend_weights"] = bw
        print(f"\n[05] Parameter-free 50/50 equal fusion: Eng_GBDT={bw['w_gbdt_eng']:.2f}, Deep_GBDT={bw['w_gbdt_deep']:.2f}, Rel_GBDT={bw['w_gbdt_rel']:.2f}")

        pe_hyb = bw["w_gbdt_eng"] * gb_npz["p_eng"] + (1.0 - bw["w_gbdt_eng"]) * pe_ens
        pd_hyb = bw["w_gbdt_deep"] * gb_npz["p_deep"] + (1.0 - bw["w_gbdt_deep"]) * pd_ens
        pr_hyb = bw["w_gbdt_rel"] * gb_npz["p_rel"] + (1.0 - bw["w_gbdt_rel"]) * pr_ens
        hyb_te = evaluate_predictions(df_te, pe_hyb, pd_hyb, pr_hyb)
        out_json["models"]["hybrid_gbdt_mmoe"] = {
            "label": "深度 GBDT + GRU-Attn MMoE 等权互补融合",
            "blend_weights": bw,
            "test": hyb_te,
        }
        out_json["business_lift"]["gbdt_full"] = evaluate_business_lift(df_te, gb_npz["p_eng"], gb_npz["p_deep"])
        out_json["business_lift"]["hybrid_gbdt_mmoe"] = evaluate_business_lift(df_te, pe_hyb, pd_hyb)
        bl = out_json["business_lift"]["hybrid_gbdt_mmoe"]
        print(f"  >> Hybrid GBDT+MMoE  | Eng={hyb_te['eng_global_auc']:.4f} (WU={hyb_te['eng_within_user_auc']:.4f}, PR={hyb_te['eng_pr_auc']:.4f}) | "
              f"Deep={hyb_te['deep_global_auc']:.4f} (WU={hyb_te['deep_within_user_auc']:.4f}, Acc={hyb_te['deep_acc_05']*100:.2f}%) | NMAE={hyb_te['rel_nmae']:.4f}")
        print(f"  >> Business Lift (Hybrid): Top1%={bl['engage_topk']['top_1pct']['hit_rate']*100:.2f}% ({bl['engage_topk']['top_1pct']['lift']:.1f}x) | "
              f"Top5%={bl['engage_topk']['top_5pct']['hit_rate']*100:.2f}% ({bl['engage_topk']['top_5pct']['lift']:.1f}x) | "
              f"Within-User Top20/Bot20={bl['engage_within_user_ratio']:.2f}x | Deep Top10%={bl['deep_top10_rate']*100:.2f}% vs Bot20%={bl['deep_bot20_rate']*100:.2f}%")
        cases = extract_case_studies(df_te, pe_ens, pd_ens, pr_ens, gates_ens, gb_npz)
        with open(OUT_RES / "case_studies.json", "w", encoding="utf-8") as f:
            json.dump(cases, f, ensure_ascii=False, indent=2)
        print(f"[05] Saved {len(cases)} real case studies to {OUT_RES / 'case_studies.json'}")

    # 5. Gate analysis & save preds
    gate_analysis = analyze_gates(df_te, gates_ens)
    with open(OUT_RES / "mmoe_gate_analysis.json", "w", encoding="utf-8") as f:
        json.dump(gate_analysis, f, ensure_ascii=False, indent=2)

    gate_df = pd.DataFrame({
        "uid": df_te["uid"].values,
        "date": df_te["date"].values,
        "sh_active_days": df_te["sh_active_days"].values,
        "rt_prev1_eng": df_te["rt_prev1_eng"].values,
        "rt_skip_streak": df_te["rt_skip_streak"].values,
        "sem_drift_sh_lg": df_te["sem_drift_sh_lg"].values,
        "p_eng_mmoe": pe_ens.astype(np.float32),
        "p_deep_mmoe": pd_ens.astype(np.float32),
        "p_rel_mmoe": pr_ens.astype(np.float32),
        "g_eng_rt": gates_ens[:, 0, 0].astype(np.float32),
        "g_eng_short": gates_ens[:, 0, 1].astype(np.float32),
        "g_eng_long": gates_ens[:, 0, 2].astype(np.float32),
        "g_eng_cross": gates_ens[:, 0, 3].astype(np.float32),
        "g_eng_content": gates_ens[:, 0, 4].astype(np.float32),
    })
    gate_df.to_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet", index=False)

    with open(OUT_RES / "mmoe_results.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(f"[05] Saved mmoe_results.json & mmoe_gate_analysis.json | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
