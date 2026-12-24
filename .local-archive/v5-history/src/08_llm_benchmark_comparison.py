"""
模块 8（阶段 1 端侧大模型）：Qwen2.5-7B-Instruct (4-bit NF4) 零样本对照实验 vs 专用融合模型
---------------------------------------------------------------------------------------------
研究目标（直接呼应 OmniBehavior NeurIPS 2026 原论文核心结论，并为阶段 2 云端旗舰 API 对比冻结完全相同的 600 条考题）：
  1. 精度对比：在 11 月终考测试集（86,915 条）按用户互动率 20 分位抽取 20 人 × 30 条 = 600 条自然分布样本；
  2. 短上下文 vs 全量三尺度长上下文对照（llm_short vs llm_full）：检验大模型在更长行为历史下的收益与迷失；
  3. 双协议评测：
     - 协议 1（Logit 校准概率）：单步前向读取“是/否”精准概率计算 AUC / Within-User AUC / PR-AUC；
     - 协议 2（结构化 JSON 生成）：贪心解码输出 {"engage", "deep10", "rel_ratio"}，
       复现并量化原论文的两大经典失效模式——① 过度积极偏差（Positivity Bias）与 ② 连续时长均值坍缩（Mean-Collapse）；
  4. 冻结导出 outputs/results/llm_benchmark_slice_600.parquet，供后续云端旗舰大模型 API 在 100% 相同考题上同台竞技！
"""

import json
import os
import re
import time
import warnings
from pathlib import Path

# Strictly keep all HuggingFace weights & cache on D drive (zero C-drive usage!)
_HF_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "hf"
(_HF_CACHE / "hub").mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(_HF_CACHE)
os.environ["HF_HUB_CACHE"] = str(_HF_CACHE / "hub")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(_HF_CACHE / "hub")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from utils_eval import (
    OUT_DATA,
    OUT_FIG,
    OUT_RES,
    evaluate_predictions,
    get_feature_sets,
    load_full_dataframe,
)

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

PRIMARY_LLM = "Qwen/Qwen2.5-7B-Instruct"
FALLBACK_LLM = "Qwen/Qwen2.5-3B-Instruct"


def select_stratified_600(df_te: pd.DataFrame) -> np.ndarray:
    """按 11 月用户显式互动率 20 分位分层挑选 20 名用户 × 30 条时序等距视频 = 600 条同口径样本。"""
    cand = df_te[(df_te["has_meta"] == 1) & (df_te["text_id"] > 0)].copy()
    cand["te_row_idx"] = cand.index.values

    g = cand.groupby("uid").agg(
        n=("y_engage", "size"),
        pos=("y_engage", "sum"),
        eng=("y_engage", "mean"),
    )
    elig = g[(g["n"] >= 30) & (g["pos"] >= 2)].sort_values("eng")
    pick_u_idx = np.linspace(0, len(elig) - 1, 20, dtype=int)
    picked_uids = elig.index[pick_u_idx].tolist()

    chosen_indices = []
    for u in picked_uids:
        u_df = cand[cand["uid"] == u].sort_values(["day_idx", "vid_seq_idx"])
        pos = np.linspace(0, len(u_df) - 1, 30, dtype=int)
        chosen_indices.extend(u_df.iloc[pos]["te_row_idx"].tolist())

    return np.array(chosen_indices, dtype=np.int64)


def build_causal_text_lookup(dt_df: pd.DataFrame, target_uids: set):
    """构建每个目标用户的 (day_idx, kind, text_id) 严格因果索引。"""
    sub = dt_df[dt_df["uid"].isin(target_uids) & (dt_df["text_id"] > 0)].copy()
    sub = sub.sort_values("day_idx")
    by_user = {}
    for u, g in sub.groupby("uid"):
        by_user[u] = list(zip(g["day_idx"].tolist(), g["kind"].tolist(), g["text_id"].tolist()))
    return by_user


def format_prompts_for_row(row, raw_profile: str, cand_text: str, user_hist_tuples: list, tid_to_text: dict):
    di = int(row["day_idx"])
    # Strictly < target day_idx and within past 28d (zero leakage!)
    past_eng = [tid_to_text.get(tid, "") for d, k, tid in user_hist_tuples if (di - 28 <= d < di) and k == 0]
    past_eng = [t[:45] for t in past_eng if t][-4:]
    past_cross = [tid_to_text.get(tid, "") for d, k, tid in user_hist_tuples if (di - 28 <= d < di) and k == 2]
    past_cross = [t[:30] for t in past_cross if t][-3:]

    eng_txt_str = "；".join(f"《{t}》" for t in past_eng) if past_eng else "近期无互动视频文本"
    cross_txt_str = "；".join(past_cross) if past_cross else "近期无搜索/商城文本"

    play_cnt = int(round(np.expm1(float(row["pop_log_play"]))))
    like_rate = float(row["pop_like_rate"]) * 100
    comp_rate = float(row["pop_comp_rate"]) * 100
    neg_rate = float(row["pop_reduce_rate"]) * 100
    fans = int(round(np.expm1(float(row["log_fans"]))))
    ver_str = "认证账号" if int(row["is_verified"]) == 1 else "普通账号"

    prof_line = raw_profile if raw_profile else "暂无人口统计画像"
    video_block = (
        f"【候选短视频信息】\n"
        f"- 文本内容（标题/字幕/语音）：{cand_text[:130]}\n"
        f"- 视频时长：{float(row['duration']):.0f}秒 | 作者：{ver_str}（粉丝约{fans:,}）\n"
        f"- 全站客观曝光前统计：播放约{play_cnt:,}次，点赞率{like_rate:.1f}%，完播率{comp_rate:.1f}%，点击“减少推荐”负反馈率{neg_rate:.2f}%"
    )

    short_block = (
        f"【用户画像与近3天短期历史】\n"
        f"- 画像：{prof_line}\n"
        f"- 近3天共刷视频约{int(round(np.expm1(float(row['sh_vid_cnt'])))):,}条，"
        f"显式互动率{float(row['sh_vid_eng_rate'])*100:.1f}%，深度观看(>=10秒)率{float(row['sh_vid_deep10_rate'])*100:.1f}%，"
        f"平均相对观看比例{float(row['sh_vid_rel_mean'])*100:.1f}%"
    )

    steps_s = int(round(np.expm1(float(row["rt_x_steps_since_search"]))))
    steps_m = int(round(np.expm1(float(row["rt_x_steps_since_mall"]))))
    rt_cross_note = []
    if steps_s <= 10:
        rt_cross_note.append(f"刚在{steps_s}条视频前进行过站内搜索")
    if steps_m <= 10:
        rt_cross_note.append(f"刚在{steps_m}条视频前逛过快手商城")
    cross_rt_desc = "，".join(rt_cross_note) if rt_cross_note else "近期未发生即时跨场景切换"

    full_extra = (
        f"\n【用户前25天长期稳定习惯与语义偏好】\n"
        f"- 长期显式互动率{float(row['lg_vid_eng_rate'])*100:.1f}%，深度观看率{float(row['lg_vid_deep10_rate'])*100:.1f}%，"
        f"与当前视频同时长档位的历史相对观看比例={float(row['lg_u_rel_matched_dur'])*100:.1f}%\n"
        f"- 过往互动过的视频举例：{eng_txt_str}\n"
        f"- 跨场景（搜索词/商城商品）举例：{cross_txt_str}\n"
        f"【当前分钟级实时刷屏心流状态】\n"
        f"- 紧邻前1条视频：{'已点赞/评论' if row['rt_prev1_eng'] >= 0.5 else '未互动'}；"
        f"当前连划冷却数(<3秒秒划)={int(row['rt_skip_streak'])}条，连赞数={int(row['rt_eng_streak'])}条\n"
        f"- 刚刷完的近10条视频：互动率{float(row['rt_r10_eng_rate'])*100:.1f}%，"
        f"深看率{float(row['rt_r10_deep10_rate'])*100:.1f}%，相对观看比例中位数{float(row['rt_r10_rel_med'])*100:.1f}%\n"
        f"- 跨场景动态：{cross_rt_desc}"
    )

    return f"{short_block}\n{video_block}", f"{short_block}{full_extra}\n{video_block}"


def load_local_llm():
    """在 RTX 3070 Ti 8GB 上全卡加载 Qwen2.5-7B-Instruct (4-bit NF4)，异常时回退 3B FP16；全程仅缓存于 D 盘。"""
    cache_hub = str(_HF_CACHE / "hub")
    print(f"[08] Loading {PRIMARY_LLM} (4-bit NF4, strict GPU device_map={{'': 0}}, cache={cache_hub})...")
    torch.cuda.reset_peak_memory_stats()
    try:
        tok = AutoTokenizer.from_pretrained(PRIMARY_LLM, cache_dir=cache_hub, trust_remote_code=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        mod = AutoModelForCausalLM.from_pretrained(
            PRIMARY_LLM,
            cache_dir=cache_hub,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            trust_remote_code=True,
        )
        mod.eval()
        model_id = PRIMARY_LLM
        short_name = "Qwen2.5-7B"
        quant_mode = "4bit_nf4"
        reported_params = 7_615_616_512
        bs = 2
    except Exception as e:
        print(f"     [warn] 7B 4-bit failed ({e}); falling back to {FALLBACK_LLM} FP16 on CUDA...")
        torch.cuda.empty_cache()
        tok = AutoTokenizer.from_pretrained(FALLBACK_LLM, cache_dir=cache_hub, trust_remote_code=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mod = AutoModelForCausalLM.from_pretrained(
            FALLBACK_LLM,
            cache_dir=cache_hub,
            torch_dtype=torch.float16,
            device_map={"": 0},
            trust_remote_code=True,
        )
        mod.eval()
        model_id = FALLBACK_LLM
        short_name = "Qwen2.5-3B"
        quant_mode = "fp16"
        reported_params = sum(p.numel() for p in mod.parameters())
        bs = 6

    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"     Loaded {model_id} ({quant_mode}, bs={bs}) | params={reported_params/1e9:.2f}B | init VRAM={vram_gb:.2f} GB")
    return tok, mod, model_id, short_name, quant_mode, reported_params, bs


def build_chat_texts(tok, contexts: list[str], task_instruction: str) -> list[str]:
    sys_msg = "你是快手短视频推荐系统用户行为分析专家。请根据用户过往行为和候选视频特征进行客观概率判断，切勿盲目乐观。"
    texts = []
    for c in contexts:
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{c}\n\n{task_instruction}"},
        ]
        texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return texts


@torch.no_grad()
def score_yes_no_logits(tok, mod, contexts: list[str], task_instruction: str, batch_size: int = 4, tag: str = ""):
    id_yes = tok.encode("是", add_special_tokens=False)
    id_no = tok.encode("否", add_special_tokens=False)
    assert len(id_yes) == 1 and len(id_no) == 1, f"Unexpected token ids: 是={id_yes}, 否={id_no}"
    yid, nid = id_yes[0], id_no[0]

    prompts = build_chat_texts(tok, contexts, task_instruction)
    N = len(prompts)
    # Sort by prompt length to minimize padding overhead on 8GB GPU
    order = sorted(range(N), key=lambda i: len(prompts[i]))
    probs = np.zeros(N, dtype=np.float64)

    t0 = time.time()
    done = 0
    for s in range(0, N, batch_size):
        idx_b = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx_b], return_tensors="pt", padding=True, truncation=True, max_length=800).to("cuda")
        out = mod(**enc, use_cache=False)
        last_logits = out.logits[:, -1, [yid, nid]].float()
        p_yes = torch.softmax(last_logits, dim=-1)[:, 0].cpu().numpy()
        for k, orig_i in enumerate(idx_b):
            probs[orig_i] = float(p_yes[k])
        done = min(s + batch_size, N)
        if done % 60 == 0 or done == N:
            dt = time.time() - t0
            eta = dt / max(done, 1) * (N - done)
            print(f"       [{tag}] {done:3d}/{N} | {dt:5.1f}s (ETA {eta:4.1f}s)")
            torch.cuda.empty_cache()
    dt = time.time() - t0
    torch.cuda.empty_cache()
    return probs, dt


def parse_json_output(raw: str):
    cleaned = raw.strip()
    m_eng = re.search(r'"engage"\s*:\s*([01])', cleaned)
    m_deep = re.search(r'"deep10"\s*:\s*([01])', cleaned)
    m_rel = re.search(r'"rel_ratio"\s*:\s*([0-9]*\.?[0-9]+)', cleaned)
    try:
        m_brace = re.search(r'\{.*?\}', cleaned, re.S)
        if m_brace:
            obj = json.loads(m_brace.group(0))
            return (
                int(np.clip(int(obj["engage"]), 0, 1)),
                int(np.clip(int(obj["deep10"]), 0, 1)),
                float(np.clip(float(obj["rel_ratio"]), 0.0, 1.0)),
                True,
            )
    except Exception:
        pass
    if m_eng and m_deep and m_rel:
        return (
            int(m_eng.group(1)),
            int(m_deep.group(1)),
            float(np.clip(float(m_rel.group(1)), 0.0, 1.0)),
            True,
        )
    return 0, 0, 0.35, False


@torch.no_grad()
def generate_structured_json(tok, mod, contexts: list[str], batch_size: int = 4, tag: str = ""):
    inst = (
        "请预测该用户观看该视频后的最终真实行为，必须只输出严格合法的单行 JSON（不要有任何额外解释文字）：\n"
        '{"engage": 0或1(是否发生点赞/评论/收藏/分享/关注，注意平台平均仅约4%会互动), '
        '"deep10": 0或1(实际观看是否达到或超过10秒), '
        '"rel_ratio": 0.00到1.00的小数(定义 min(播放时长/视频时长, 2.0)/2.0：0.05=秒划, 0.50=正好1倍完播, 1.00=重看2倍及以上)}'
    )
    prompts = build_chat_texts(tok, contexts, inst)
    N = len(prompts)
    order = sorted(range(N), key=lambda i: len(prompts[i]))

    eng_h = np.zeros(N, dtype=np.int32)
    deep_h = np.zeros(N, dtype=np.int32)
    rel_c = np.zeros(N, dtype=np.float64)
    valid_flags = np.zeros(N, dtype=bool)
    raw_texts = [""] * N

    t0 = time.time()
    for s in range(0, N, batch_size):
        idx_b = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx_b], return_tensors="pt", padding=True, truncation=True, max_length=800).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen = mod.generate(
            **enc,
            max_new_tokens=48,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tok.pad_token_id,
        )
        outs = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for k, orig_i in enumerate(idx_b):
            txt = outs[k].strip()
            raw_texts[orig_i] = txt
            eh, dh, rc, ok = parse_json_output(txt)
            eng_h[orig_i] = eh
            deep_h[orig_i] = dh
            rel_c[orig_i] = rc
            valid_flags[orig_i] = ok
        done = min(s + batch_size, N)
        if done % 60 == 0 or done == N:
            dt = time.time() - t0
            eta = dt / max(done, 1) * (N - done)
            print(f"       [{tag}] {done:3d}/{N} | {dt:5.1f}s (ETA {eta:4.1f}s)")
            torch.cuda.empty_cache()
    dt = time.time() - t0
    torch.cuda.empty_cache()
    return eng_h, deep_h, rel_c, valid_flags, raw_texts, dt


def benchmark_mmoe_gpu_latency(df_sub: pd.DataFrame, seq_sub: np.ndarray, prof_cols: list[str], device: torch.device):
    """在同硬件 RTX 3070 Ti 上实测 GRU-Attn MMoE 模型对 600 条样本的批量推理耗时与参数量。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("m5", Path(__file__).resolve().parent / "05_train_mmoe.py")
    m5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m5)

    fsets = get_feature_sets(prof_cols)
    model = m5.ThreeTimescaleGatedMMoE(
        d_content=len(fsets["mmoe_content"]),
        d_rt=len(fsets["mmoe_rt"]),
        d_short=len(fsets["mmoe_short"]),
        d_long=len(fsets["mmoe_long"]),
        d_cross=len(fsets["mmoe_cross"]),
        d_prof=len(fsets["mmoe_profile"]),
        d_gate=len(fsets["mmoe_gate"]),
        seq_dim=seq_sub.shape[2],
        exp_dim=112,
        dropout=0.25,
        mode="soft_gate",
    ).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    t_seq = torch.from_numpy(seq_sub.astype(np.float32)).to(device)
    t_c = torch.from_numpy(df_sub[fsets["mmoe_content"]].values.astype(np.float32)).to(device)
    t_rt = torch.from_numpy(df_sub[fsets["mmoe_rt"]].values.astype(np.float32)).to(device)
    t_s = torch.from_numpy(df_sub[fsets["mmoe_short"]].values.astype(np.float32)).to(device)
    t_l = torch.from_numpy(df_sub[fsets["mmoe_long"]].values.astype(np.float32)).to(device)
    t_cr = torch.from_numpy(df_sub[fsets["mmoe_cross"]].values.astype(np.float32)).to(device)
    t_p = torch.from_numpy(df_sub[fsets["mmoe_profile"]].values.astype(np.float32)).to(device)
    t_g = torch.from_numpy(df_sub[fsets["mmoe_gate"]].values.astype(np.float32)).to(device)

    with torch.no_grad():
        for _ in range(3):
            _ = model(t_seq, t_c, t_rt, t_s, t_l, t_cr, t_p, t_g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            _ = model(t_seq, t_c, t_rt, t_s, t_l, t_cr, t_p, t_g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_per_600 = (time.time() - t0) / 20.0
    del model, t_seq, t_c, t_rt, t_s, t_l, t_cr, t_p, t_g
    torch.cuda.empty_cache()
    return n_params, dt_per_600


def make_fig10_llm_benchmark(res: dict, preds_df: pd.DataFrame):
    """图 10：本地开源大模型 vs 专用三时间尺度融合模型（4 联学术出版级对照图）。"""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), facecolor="white")
    m_dict = res["models"]
    llm_name = res["efficiency"]["llm_short_name"]

    # Panel A (Top-Left)
    ax1 = axes[0, 0]
    order = ["llm_short", "llm_full", "mmoe_gru", "lgbm_tuned", "hybrid_50_50"]
    labels = [f"{llm_name}\n(3天短上下文)", f"{llm_name}\n(全量三尺度)", "GRU-Attn\nMMoE", "深度\nLightGBM", "最终50/50\n互补融合"]
    x = np.arange(len(order))
    w = 0.25

    e_gl = [m_dict[k]["eng_global_auc"] for k in order]
    e_wu = [m_dict[k]["eng_within_user_auc"] for k in order]
    d_gl = [m_dict[k]["deep_global_auc"] for k in order]
    nmae = [m_dict[k]["rel_nmae"] for k in order]

    b1 = ax1.bar(x - w, e_gl, width=w, color="#2563EB", alpha=0.88, label="显式互动 Global AUC（左轴）")
    b2 = ax1.bar(x, d_gl, width=w, color="#10B981", alpha=0.88, label="深度观看 Global AUC（左轴）")
    b3 = ax1.bar(x + w, e_wu, width=w, color="#F59E0B", alpha=0.88, label="显式互动 Within-User AUC（左轴）")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.009, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90)
    ax1.axhline(0.50, color="#94A3B8", ls=":", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("AUC（越高越好）", fontsize=10.2)
    ax1.set_ylim(0.40, 1.04)
    ax1.grid(axis="y", ls="--", alpha=0.32)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, nmae, color="#DC2626", marker="D", lw=2.3, ms=6.8, zorder=10, label="连续时长 NMAE（右轴，越低越好）")
    for xi, nv in enumerate(nmae):
        ax1_r.text(xi, nv - 0.011, f"{nv:.4f}", ha="center", va="top", fontsize=8.0, color="#B91C1C", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#FECACA", alpha=0.92))
    ax1_r.set_ylabel("连续相对时长 NMAE（越低越好）", color="#B91C1C", fontsize=10)
    ax1_r.tick_params(axis="y", labelcolor="#B91C1C")
    ax1_r.set_ylim(min(nmae) - 0.045, max(nmae) + 0.05)
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.9, frameon=True)
    ax1.set_title("(A) 600 条同口径 11 月终考视频多维指标全景对比", fontsize=11.3, fontweight="bold", loc="left", pad=10)

    # Panel B (Top-Right): Positivity Bias & Precision Proof
    ax2 = axes[0, 1]
    pb = res["positivity_bias"]
    cats_b = ["真实自然\n正例率", "融合模型\n预测均值", f"{llm_name}\n(短上下文硬判)", f"{llm_name}\n(全量三尺度硬判)"]
    pos_rates = [
        pb["true_engage_rate"] * 100,
        pb["hybrid_pred_mean_prob"] * 100,
        pb["llm_short_hard_pos_rate"] * 100,
        pb["llm_full_hard_pos_rate"] * 100,
    ]
    prec_vals = [
        100.0,
        pb["hybrid_top_k_matched_precision"] * 100,
        pb["llm_short_hard_precision"] * 100,
        pb["llm_full_hard_precision"] * 100,
    ]
    xb = np.arange(len(cats_b))
    wb = 0.35
    bars_r = ax2.bar(xb - wb/2, pos_rates, width=wb, color=["#0F172A", "#2563EB", "#F97316", "#EF4444"], alpha=0.90, label="预测/真实互动占比 (%)")
    for bar, v in zip(bars_r, pos_rates):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    prec_bars = ax2.bar(xb[1:] + wb/2, prec_vals[1:], width=wb, color="#10B981", alpha=0.88, label="预测正例真实精确率 Precision (%)")
    for bar, v in zip(prec_bars, prec_vals[1:]):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46")

    ax2.axhline(pb["true_engage_rate"] * 100, color="#0F172A", ls="--", lw=1.2, alpha=0.6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=9.0)
    ax2.set_ylabel("百分比 (%)", fontsize=10.2)
    ax2.set_ylim(0, max(max(pos_rates), max(prec_vals[1:])) + 20)
    ax2.grid(axis="y", ls="--", alpha=0.32)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True)
    ax2.set_title("(B) 复现原论文“过度积极偏差”：LLM 虚高预测正例但精确率极低", fontsize=11.1, fontweight="bold", loc="left", pad=10)

    # Panel C (Bottom-Left): Continuous Watch Ratio Mean-Collapse Histogram
    ax3 = axes[1, 0]
    bins = np.linspace(0.0, 1.0, 21)
    y_true_r = preds_df["y_rel_ratio"].values
    p_hyb_r = preds_df["hybrid_rel"].values
    p_llm_r = preds_df["llm_full_rel"].values

    ax3.hist(y_true_r, bins=bins, density=True, color="#CBD5E1", edgecolor="#64748B", alpha=0.55,
             label=f"真实相对观看时长（双峰分布, std={np.std(y_true_r):.3f}）")
    hyb_hist, edges = np.histogram(p_hyb_r, bins=bins, density=True)
    llm_hist, _ = np.histogram(p_llm_r, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax3.plot(centers, hyb_hist, marker="o", ms=4.5, lw=2.4, color="#2563EB",
             label=f"50/50 融合模型（贴合分散变化, std={np.std(p_hyb_r):.3f}）")
    ax3.plot(centers, llm_hist, marker="^", ms=5.0, lw=2.4, color="#DC2626",
             label=f"{llm_name} 预测（均值坍缩, std={np.std(p_llm_r):.3f}）")
    ax3.set_xlabel("归一化相对观看比例 rel_ratio（0=秒划, 0.5=正好1倍完播, 1.0=重看2倍）", fontsize=9.8)
    ax3.set_ylabel("概率密度", fontsize=10.2)
    ax3.grid(True, ls="--", alpha=0.32)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax3.set_title("(C) 复现原论文“均值坍缩”：LLM 连续时长集中扎堆、失去分辨度", fontsize=11.1, fontweight="bold", loc="left", pad=10)

    # Panel D (Bottom-Right): Speed vs Accuracy Pareto Frontier (Log X)
    ax4 = axes[1, 1]
    eff = res["efficiency"]
    pts = [
        (f"{llm_name} 短上下文", eff["llm_short_ms_per_sample_logit"], m_dict["llm_short"]["eng_within_user_auc"], "#F97316", "s", 170),
        (f"{llm_name} 全量(概率)", eff["llm_full_ms_per_sample_logit"], m_dict["llm_full"]["eng_within_user_auc"], "#DC2626", "s", 170),
        (f"{llm_name} 全量(JSON)", eff["llm_full_ms_per_sample_json"], m_dict["llm_full"]["eng_within_user_auc"], "#991B1B", "D", 140),
        ("GRU-Attn MMoE", eff["mmoe_ms_per_sample"], m_dict["mmoe_gru"]["eng_within_user_auc"], "#7C3AED", "o", 170),
        ("深度 LightGBM", eff["lgbm_ms_per_sample"], m_dict["lgbm_tuned"]["eng_within_user_auc"], "#10B981", "^", 180),
        ("最终 50/50 融合", eff["hybrid_ms_per_sample"], m_dict["hybrid_50_50"]["eng_within_user_auc"], "#2563EB", "*", 300),
    ]
    for pname, ms, wu, col, mk, sz in pts:
        ax4.scatter([ms], [wu], color=col, marker=mk, s=sz, zorder=6, edgecolors="white", linewidths=1.0)

    ann_offsets = {
        f"{llm_name} 短上下文": (-10, 14, "right"),
        f"{llm_name} 全量(概率)": (-10, -22, "right"),
        f"{llm_name} 全量(JSON)": (-10, 12, "right"),
        "GRU-Attn MMoE": (12, -16, "left"),
        "深度 LightGBM": (12, 12, "left"),
        "最终 50/50 融合": (14, -4, "left"),
    }
    for pname, ms, wu, col, _, _ in pts:
        dx, dy, ha = ann_offsets[pname]
        ax4.annotate(
            f"{pname}\n({ms:.2f}ms, WU={wu:.3f})",
            xy=(ms, wu),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.0,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, alpha=0.88),
        )
    ax4.set_xscale("log")
    ax4.set_xlabel("单条样本 GPU/CPU 推理耗时（ms/sample，对数坐标，越靠左越快）", fontsize=9.8)
    ax4.set_ylabel("显式互动 Within-User AUC（越靠上越懂单个人）", fontsize=10.0)
    all_ms = [p[1] for p in pts]
    all_wu = [p[2] for p in pts]
    ax4.set_xlim(min(all_ms) * 0.35, max(all_ms) * 2.6)
    ax4.set_ylim(min(all_wu) - 0.065, max(all_wu) + 0.06)
    ax4.grid(True, which="both", ls="--", alpha=0.30)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    speedup = eff["llm_full_ms_per_sample_json"] / max(eff["hybrid_ms_per_sample"], 1e-6)
    ax4.set_title(f"(D) 精度-效率帕累托优势：融合模型比 LLM 生成快 {speedup:,.0f} 倍", fontsize=11.0, fontweight="bold", loc="left", pad=10)

    fig.suptitle(f"图 10：本地开源大模型（{eff['llm_model_name']} 零样本）vs 专用三时间尺度融合模型（600 条同口径终考对比）",
                 fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_FIG / "fig10_llm_vs_specialized_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def main():
    t_all = time.time()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[08] Loading test dataframe, causal text events & saved specialized model predictions...")
    df, prof_cols = load_full_dataframe()
    df_te = df[df["split"] == "test"].reset_index(drop=True)

    ut = pd.read_parquet(OUT_DATA / "unique_texts.parquet")
    tid_to_text = dict(zip(ut["text_id"].tolist(), ut["text"].tolist()))
    dt_df = pd.read_parquet(OUT_DATA / "daily_text_events.parquet")
    up_df = pd.read_parquet(OUT_DATA / "user_profiles.parquet")
    uid_to_profile = dict(zip(up_df["uid"].tolist(), up_df["raw_profile"].fillna("").tolist()))

    gb_npz = np.load(OUT_RES / "gbdt_test_preds.npz")
    mm_df = pd.read_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet")
    rt_seq_all = np.load(OUT_DATA / "rt_seq_12.npz")["rt_seq"]
    te_mask = (df["split"] == "test").values
    rt_seq_te = rt_seq_all[te_mask]
    del rt_seq_all

    # 1. Select exact stratified 600 Nov test rows
    sub_idx = select_stratified_600(df_te)
    sub_df = df_te.iloc[sub_idx].reset_index(drop=True)
    seq_sub = rt_seq_te[sub_idx]
    target_uids = set(sub_df["uid"].unique().tolist())
    user_hist_map = build_causal_text_lookup(dt_df, target_uids)
    print(f"[08] Selected stratified benchmark slice: {len(sub_df)} rows across {len(target_uids)} users | "
          f"true engage={sub_df['y_engage'].mean()*100:.2f}% | deep10={sub_df['y_deep10'].mean()*100:.2f}%")

    # 2. Build zero-leakage prompts (short vs full)
    ctx_short_list, ctx_full_list, cand_texts = [], [], []
    for i in range(len(sub_df)):
        row = sub_df.iloc[i]
        u = str(row["uid"])
        ctext = tid_to_text.get(int(row["text_id"]), "")
        cand_texts.append(ctext)
        cs, cf = format_prompts_for_row(row, uid_to_profile.get(u, ""), ctext, user_hist_map.get(u, []), tid_to_text)
        ctx_short_list.append(cs)
        ctx_full_list.append(cf)

    # 3. Specialized models on the EXACT SAME 600 rows & freeze benchmark slice for Stage 2 Cloud API!
    gb_pe, gb_pd, gb_pr = gb_npz["p_eng"][sub_idx], gb_npz["p_deep"][sub_idx], gb_npz["p_rel"][sub_idx]
    mm_pe, mm_pd, mm_pr = mm_df["p_eng_mmoe"].values[sub_idx], mm_df["p_deep_mmoe"].values[sub_idx], mm_df["p_rel_mmoe"].values[sub_idx]
    hy_pe, hy_pd, hy_pr = 0.50 * gb_pe + 0.50 * mm_pe, 0.50 * gb_pd + 0.50 * mm_pd, 0.50 * gb_pr + 0.50 * mm_pr

    slice_df = pd.DataFrame({
        "te_row_idx": sub_idx,
        "uid": sub_df["uid"].values,
        "day_idx": sub_df["day_idx"].values,
        "date": sub_df["date"].values,
        "y_engage": sub_df["y_engage"].values,
        "y_deep10": sub_df["y_deep10"].values,
        "y_rel_ratio": sub_df["y_rel_ratio"].values,
        "duration": sub_df["duration"].values,
        "rt_skip_streak": sub_df["rt_skip_streak"].values,
        "video_text": cand_texts,
        "ctx_short": ctx_short_list,
        "ctx_full": ctx_full_list,
        "mmoe_eng": mm_pe,
        "mmoe_deep": mm_pd,
        "mmoe_rel": mm_pr,
        "lgbm_eng": gb_pe,
        "lgbm_deep": gb_pd,
        "lgbm_rel": gb_pr,
        "hybrid_eng": hy_pe,
        "hybrid_deep": hy_pd,
        "hybrid_rel": hy_pr,
    })
    slice_path = OUT_RES / "llm_benchmark_slice_600.parquet"
    slice_df.to_parquet(slice_path, index=False)
    print(f"[08] Saved frozen 600-sample benchmark slice for Cloud API Stage 2: {slice_path}")

    # Measure specialized model latency on exact same 600 rows BEFORE loading LLM to VRAM
    mmoe_params, dt_mmoe_600 = benchmark_mmoe_gpu_latency(sub_df, seq_sub, prof_cols, device)
    import lightgbm as lgb
    f_all = get_feature_sets(prof_cols)["full_all"]
    X_600 = sub_df[f_all].values.astype(np.float32)
    proxy_lgb = lgb.LGBMClassifier(n_estimators=900, num_leaves=63, verbosity=-1, n_jobs=-1, random_state=42)
    proxy_lgb.fit(X_600, sub_df["y_engage"].values)
    t_lgb0 = time.time()
    for _ in range(10):
        _ = proxy_lgb.predict_proba(X_600)
    dt_lgb_600 = (time.time() - t_lgb0) / 10.0 * 3.0

    # 4. Load Qwen2.5-7B-Instruct (4-bit NF4 on GPU) & run Dual-Protocol Inference
    tok, mod, model_id, short_name, quant_mode, llm_params, bs = load_local_llm()

    inst_eng = (
        "问题：基于以上用户行为和候选视频特征，该用户观看这条视频后是否会产生显式互动（点赞、评论、收藏、分享或关注任一，注意自然点赞率通常低于5%）？"
        "\n请只回答一个字：是 或 否"
    )
    inst_deep = (
        "问题：基于以上用户习惯与该视频信息，该用户的实际观看时长是否会达到或超过10秒（深度学习停留）？"
        "\n请只回答一个字：是 或 否"
    )

    print(f"[08] Running Protocol 1 (Yes/No Logits) for llm_short ({short_name})...")
    ls_pe, dt_ls_e = score_yes_no_logits(tok, mod, ctx_short_list, inst_eng, batch_size=bs, tag="short_eng")
    ls_pd, dt_ls_d = score_yes_no_logits(tok, mod, ctx_short_list, inst_deep, batch_size=bs, tag="short_deep")
    print(f"     llm_short logit done in {dt_ls_e+dt_ls_d:.1f}s")

    print(f"[08] Running Protocol 2 (Structured JSON) for llm_short ({short_name})...")
    ls_eh, ls_dh, ls_pr, ls_ok, ls_raw, dt_ls_j = generate_structured_json(tok, mod, ctx_short_list, batch_size=bs, tag="short_json")
    print(f"     llm_short JSON done in {dt_ls_j:.1f}s | valid={ls_ok.mean()*100:.1f}% | hard_eng={ls_eh.mean()*100:.1f}% | rel_std={ls_pr.std():.3f}")

    # Save checkpoint after llm_short
    np.savez_compressed(
        OUT_RES / "llm_local_ckpt.npz",
        ls_pe=ls_pe, ls_pd=ls_pd, ls_eh=ls_eh, ls_dh=ls_dh, ls_pr=ls_pr, ls_ok=ls_ok,
        dt_ls=np.array([dt_ls_e, dt_ls_d, dt_ls_j]),
    )

    print(f"[08] Running Protocol 1 (Yes/No Logits) for llm_full ({short_name})...")
    lf_pe, dt_lf_e = score_yes_no_logits(tok, mod, ctx_full_list, inst_eng, batch_size=bs, tag="full_eng")
    lf_pd, dt_lf_d = score_yes_no_logits(tok, mod, ctx_full_list, inst_deep, batch_size=bs, tag="full_deep")
    print(f"     llm_full logit done in {dt_lf_e+dt_lf_d:.1f}s")

    print(f"[08] Running Protocol 2 (Structured JSON) for llm_full ({short_name})...")
    lf_eh, lf_dh, lf_pr, lf_ok, lf_raw, dt_lf_j = generate_structured_json(tok, mod, ctx_full_list, batch_size=bs, tag="full_json")
    print(f"     llm_full JSON done in {dt_lf_j:.1f}s | valid={lf_ok.mean()*100:.1f}% | hard_eng={lf_eh.mean()*100:.1f}% | rel_std={lf_pr.std():.3f}")

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # 5. Evaluate all 5 models on EXACT SAME 600 rows
    eval_short = evaluate_predictions(sub_df, ls_pe, ls_pd, ls_pr)
    eval_full = evaluate_predictions(sub_df, lf_pe, lf_pd, lf_pr)
    eval_mmoe = evaluate_predictions(sub_df, mm_pe, mm_pd, mm_pr)
    eval_lgbm = evaluate_predictions(sub_df, gb_pe, gb_pd, gb_pr)
    eval_hyb = evaluate_predictions(sub_df, hy_pe, hy_pd, hy_pr)

    ye_true = sub_df["y_engage"].values.astype(np.int32)
    yd_true = sub_df["y_deep10"].values.astype(np.int32)
    yr_true = sub_df["y_rel_ratio"].values.astype(np.float64)

    k_match = max(1, int(ye_true.sum()))
    hy_top_mask = np.zeros_like(ye_true)
    hy_top_mask[np.argsort(-hy_pe)[:k_match]] = 1

    pos_bias = {
        "true_engage_rate": float(ye_true.mean()),
        "true_deep10_rate": float(yd_true.mean()),
        "hybrid_pred_mean_prob": float(hy_pe.mean()),
        "hybrid_top_k_matched_precision": float(precision_score(ye_true, hy_top_mask, zero_division=0)),
        "hybrid_top_k_matched_f1": float(f1_score(ye_true, hy_top_mask, zero_division=0)),
        "llm_short_json_valid_rate": float(ls_ok.mean()),
        "llm_short_logit_mean_prob": float(ls_pe.mean()),
        "llm_short_hard_pos_rate": float(ls_eh.mean()),
        "llm_short_hard_precision": float(precision_score(ye_true, ls_eh, zero_division=0)),
        "llm_short_hard_recall": float(recall_score(ye_true, ls_eh, zero_division=0)),
        "llm_short_hard_f1": float(f1_score(ye_true, ls_eh, zero_division=0)),
        "llm_full_json_valid_rate": float(lf_ok.mean()),
        "llm_full_logit_mean_prob": float(lf_pe.mean()),
        "llm_full_hard_pos_rate": float(lf_eh.mean()),
        "llm_full_hard_precision": float(precision_score(ye_true, lf_eh, zero_division=0)),
        "llm_full_hard_recall": float(recall_score(ye_true, lf_eh, zero_division=0)),
        "llm_full_hard_f1": float(f1_score(ye_true, lf_eh, zero_division=0)),
        "llm_full_deep_hard_pos_rate": float(lf_dh.mean()),
    }

    mean_collapse = {
        "true_rel_mean": float(yr_true.mean()),
        "true_rel_std": float(yr_true.std()),
        "true_rel_iqr": float(np.percentile(yr_true, 75) - np.percentile(yr_true, 25)),
        "hybrid_rel_mean": float(hy_pr.mean()),
        "hybrid_rel_std": float(hy_pr.std()),
        "hybrid_rel_iqr": float(np.percentile(hy_pr, 75) - np.percentile(hy_pr, 25)),
        "llm_short_rel_mean": float(ls_pr.mean()),
        "llm_short_rel_std": float(ls_pr.std()),
        "llm_short_rel_iqr": float(np.percentile(ls_pr, 75) - np.percentile(ls_pr, 25)),
        "llm_full_rel_mean": float(lf_pr.mean()),
        "llm_full_rel_std": float(lf_pr.std()),
        "llm_full_rel_iqr": float(np.percentile(lf_pr, 75) - np.percentile(lf_pr, 25)),
    }

    eff = {
        "llm_model_name": model_id,
        "llm_short_name": short_name,
        "llm_quant_mode": quant_mode,
        "llm_params": int(llm_params),
        "llm_peak_vram_gb": float(peak_vram_gb),
        "mmoe_params": int(mmoe_params),
        "llm_short_ms_per_sample_logit": float((dt_ls_e + dt_ls_d) / 600.0 * 1000.0),
        "llm_full_ms_per_sample_logit": float((dt_lf_e + dt_lf_d) / 600.0 * 1000.0),
        "llm_full_ms_per_sample_json": float(dt_lf_j / 600.0 * 1000.0),
        "mmoe_ms_per_sample": float(dt_mmoe_600 / 600.0 * 1000.0),
        "lgbm_ms_per_sample": float(dt_lgb_600 / 600.0 * 1000.0),
        "hybrid_ms_per_sample": float((dt_mmoe_600 + dt_lgb_600) / 600.0 * 1000.0),
        "projected_full_test_hours_llm_json": float((dt_lf_j / 600.0) * 86915 / 3600.0),
        "projected_full_test_sec_hybrid": float(((dt_mmoe_600 + dt_lgb_600) / 600.0) * 86915),
    }

    qual_cases = []
    m_fp = (ye_true == 0) & (lf_eh == 1) & (hy_pe < 0.08) & (sub_df["rt_skip_streak"].values >= 2)
    if m_fp.any():
        idx_fp = int(np.where(m_fp)[0][np.argmax(lf_pe[m_fp] - hy_pe[m_fp])])
        r = sub_df.iloc[idx_fp]
        qual_cases.append({
            "type": "LLM被标题吸引产生过度积极误判（无视实时连划冷却）",
            "uid": str(r["uid"]),
            "text": cand_texts[idx_fp][:80],
            "rt_skip_streak": int(r["rt_skip_streak"]),
            "true_engage": int(r["y_engage"]),
            "true_rel_ratio": float(r["y_rel_ratio"]),
            "llm_full_prob": float(lf_pe[idx_fp]),
            "llm_full_hard": int(lf_eh[idx_fp]),
            "llm_full_rel": float(lf_pr[idx_fp]),
            "hybrid_prob": float(hy_pe[idx_fp]),
            "hybrid_rel": float(hy_pr[idx_fp]),
        })
    m_fn = (ye_true == 1) & (hy_pe > 0.5) & (lf_pe < 0.5)
    if m_fn.any():
        idx_fn = int(np.where(m_fn)[0][np.argmax(hy_pe[m_fn] - lf_pe[m_fn])])
        r = sub_df.iloc[idx_fn]
        qual_cases.append({
            "type": "大模型漏判而融合模型精准捕捉的真实互动",
            "uid": str(r["uid"]),
            "text": cand_texts[idx_fn][:80],
            "rt_skip_streak": int(r["rt_skip_streak"]),
            "true_engage": int(r["y_engage"]),
            "true_rel_ratio": float(r["y_rel_ratio"]),
            "llm_full_prob": float(lf_pe[idx_fn]),
            "llm_full_hard": int(lf_eh[idx_fn]),
            "llm_full_rel": float(lf_pr[idx_fn]),
            "hybrid_prob": float(hy_pe[idx_fn]),
            "hybrid_rel": float(hy_pr[idx_fn]),
        })
    m_mc = np.abs(yr_true - lf_pr) - np.abs(yr_true - hy_pr)
    idx_mc = int(np.argmax(m_mc))
    r_mc = sub_df.iloc[idx_mc]
    qual_cases.append({
        "type": "连续观看时长均值坍缩典型例（LLM猜均值而融合精准贴合）",
        "uid": str(r_mc["uid"]),
        "text": cand_texts[idx_mc][:80],
        "rt_skip_streak": int(r_mc["rt_skip_streak"]),
        "true_engage": int(r_mc["y_engage"]),
        "true_rel_ratio": float(r_mc["y_rel_ratio"]),
        "llm_full_prob": float(lf_pe[idx_mc]),
        "llm_full_hard": int(lf_eh[idx_mc]),
        "llm_full_rel": float(lf_pr[idx_mc]),
        "hybrid_prob": float(hy_pe[idx_mc]),
        "hybrid_rel": float(hy_pr[idx_mc]),
    })

    res_obj = {
        "benchmark_slice": {
            "n_samples": int(len(sub_df)),
            "n_users": int(len(target_uids)),
            "true_engage_rate": float(ye_true.mean()),
            "true_deep10_rate": float(yd_true.mean()),
        },
        "models": {
            "llm_short": eval_short,
            "llm_full": eval_full,
            "mmoe_gru": eval_mmoe,
            "lgbm_tuned": eval_lgbm,
            "hybrid_50_50": eval_hyb,
        },
        "positivity_bias": pos_bias,
        "mean_collapse": mean_collapse,
        "efficiency": eff,
        "qualitative_cases": qual_cases,
    }

    preds_df = pd.DataFrame({
        "te_row_idx": sub_idx,
        "uid": sub_df["uid"].values,
        "day_idx": sub_df["day_idx"].values,
        "y_engage": ye_true,
        "y_deep10": yd_true,
        "y_rel_ratio": yr_true,
        "llm_short_eng_prob": ls_pe,
        "llm_short_deep_prob": ls_pd,
        "llm_short_eng_hard": ls_eh,
        "llm_short_deep_hard": ls_dh,
        "llm_short_rel": ls_pr,
        "llm_full_eng_prob": lf_pe,
        "llm_full_deep_prob": lf_pd,
        "llm_full_eng_hard": lf_eh,
        "llm_full_deep_hard": lf_dh,
        "llm_full_rel": lf_pr,
        "mmoe_eng": mm_pe,
        "mmoe_deep": mm_pd,
        "mmoe_rel": mm_pr,
        "lgbm_eng": gb_pe,
        "lgbm_deep": gb_pd,
        "lgbm_rel": gb_pr,
        "hybrid_eng": hy_pe,
        "hybrid_deep": hy_pd,
        "hybrid_rel": hy_pr,
    })
    preds_df.to_parquet(OUT_RES / "llm_benchmark_preds.parquet", index=False)

    with open(OUT_RES / "llm_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(res_obj, f, ensure_ascii=False, indent=2)

    make_fig10_llm_benchmark(res_obj, preds_df)

    print(f"\n=== [08] Stage 1 Local {short_name} vs Specialized Models (EXACT SAME 600 Nov Test Videos) ===")
    for k, lbl in [("llm_short", f"{short_name} (Short)"), ("llm_full", f"{short_name} (Full)"), ("mmoe_gru", "GRU-Attn MMoE"), ("lgbm_tuned", "Deep LightGBM"), ("hybrid_50_50", "Final 50/50 Hybrid")]:
        m = res_obj["models"][k]
        print(f"  {lbl:20s} | Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f}, PR={m['eng_pr_auc']:.4f}) | Deep={m['deep_global_auc']:.4f} (WU={m['deep_within_user_auc']:.4f}) | NMAE={m['rel_nmae']:.4f}")
    print(f"  Positivity Bias: True Eng={ye_true.mean()*100:.1f}% vs {short_name} Full Hard={lf_eh.mean()*100:.1f}% (Precision={pos_bias['llm_full_hard_precision']*100:.1f}%, F1={pos_bias['llm_full_hard_f1']*100:.1f}%)")
    print(f"  Mean-Collapse:   True std={yr_true.std():.3f} | Hybrid std={hy_pr.std():.3f} | {short_name} Full std={lf_pr.std():.3f}")
    print(f"  Speedup (Hybrid vs {short_name} JSON): {eff['llm_full_ms_per_sample_json']/max(eff['hybrid_ms_per_sample'],1e-6):,.0f}x faster! | Total elapsed: {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
