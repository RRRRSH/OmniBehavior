"""
模块 3：GPU 中文多模态文本语义表征与严格因果兴趣匹配（RTX 3070 Ti CUDA）
----------------------------------------------------------------------
核心功能：
  1. 使用 BAAI/bge-small-zh-v1.5（FP16 + 长度排序分批）在 GPU 上高效编码去重后的视频文本
     （Caption + OCR + ASR）以及搜索词/商城商品标题。
  2. 基于前缀和构造严格因果（strictly < target_date）的逐日用户兴趣中心：
     - 短期兴趣中心（近 3 天高互动 / 深看 / 综合）
     - 长期兴趣中心（前 25 天，与短期互不重叠）
     - 跨场景兴趣中心（过去 28 天搜索词 + 商城商品）
     - 冷启动多窗兴趣中心（近 1 天、近 7 天）
  3. 计算当前视频与上述兴趣中心的余弦相似度、长短期语义漂移（供 MMoE 门控使用）以及
     仅在训练集上拟合的 32 维语义 PCA 压缩向量。
  4. 同步产出“跨场景语义鸿沟”专项审计（outputs/results/semantic_gap_audit.json）。
"""

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DATA = BASE_DIR / "outputs" / "data"
OUT_RES = BASE_DIR / "outputs" / "results"

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
BATCH_SIZE = 512
MAX_LEN = 96
PCA_DIM = 32


def fast_auc(y_true, y_score):
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rs = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        rs += ((i + 1 + j) / 2.0) * sum(pairs[k][1] for k in range(i, j))
        i = j
    return (rs - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_encoder(device):
    print(f"[03] Loading {MODEL_NAME} from HuggingFace ...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mod = AutoModel.from_pretrained(MODEL_NAME).to(device)
    mod.eval()
    return tok, mod


@torch.no_grad()
def encode_unique_texts(texts: list[str], device: torch.device) -> np.ndarray:
    tok, mod = load_encoder(device)
    n = len(texts)
    hidden = mod.config.hidden_size
    embs = np.zeros((n, hidden), dtype=np.float32)

    # Non-empty indices sorted by string length for minimal padding waste
    non_empty = [i for i in range(1, n) if texts[i]]
    non_empty.sort(key=lambda i: len(texts[i]))
    total = len(non_empty)
    print(f"[03] Encoding {total:,} non-empty unique texts on {device} (bs={BATCH_SIZE}, max_len={MAX_LEN})...")

    t0 = time.time()
    use_amp = device.type == "cuda"
    for start in range(0, total, BATCH_SIZE):
        idx_batch = non_empty[start:start + BATCH_SIZE]
        batch_texts = [texts[i] for i in idx_batch]
        enc = tok(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mod(**enc)
                cls = out.last_hidden_state[:, 0]
        else:
            out = mod(**enc)
            cls = out.last_hidden_state[:, 0]
        cls = torch.nn.functional.normalize(cls.float(), p=2, dim=1)
        embs[idx_batch] = cls.cpu().numpy()

        done = min(start + BATCH_SIZE, total)
        if done % (BATCH_SIZE * 50) == 0 or done == total:
            dt = time.time() - t0
            print(f"     Encoded {done:,}/{total:,} ({done/total*100:5.1f}%) | {dt:.1f}s ({done/max(dt,1e-3):.0f} txt/s)")
    return embs


def l2_norm_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    has_vec = (norms[:, 0] > 1e-6).astype(np.float32)
    safe = np.where(norms > 1e-6, norms, 1.0)
    return (mat / safe).astype(np.float32), has_vec


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(OUT_DATA / "dataset_tabular.parquet")
    ut_df = pd.read_parquet(OUT_DATA / "unique_texts.parquet")
    dt_df = pd.read_parquet(OUT_DATA / "daily_text_events.parquet")

    # 1. Encode all unique texts on GPU (or reuse cached .npy if matching shape)
    cache_emb_path = OUT_DATA / "unique_text_embs_f16.npy"
    if cache_emb_path.exists():
        cand = np.load(cache_emb_path)
        if cand.shape[0] == len(ut_df):
            print(f"[03] Reusing cached embeddings {cache_emb_path} {cand.shape}")
            embs = cand.astype(np.float32)
        else:
            embs = encode_unique_texts(ut_df["text"].tolist(), device)
            np.save(cache_emb_path, embs.astype(np.float16))
    else:
        embs = encode_unique_texts(ut_df["text"].tolist(), device)
        np.save(cache_emb_path, embs.astype(np.float16))

    dim = embs.shape[1]

    # 2. Build strictly causal daily interest sum tensors per user: shape (U, 91, dim)
    print("[03] Computing strictly causal rolling user semantic centroids (short 3d / long 25d / cross / 1d / 7d)...")
    uniq_uids = sorted(df["uid"].unique().tolist())
    uid_to_idx = {u: i for i, u in enumerate(uniq_uids)}
    n_u = len(uniq_uids)

    # Accumulate sums per (u, day, kind) where kind 0=eng, 1=deep, 2=cross
    day_sum = np.zeros((3, n_u, 91, dim), dtype=np.float32)
    day_cnt = np.zeros((3, n_u, 91), dtype=np.int32)

    dt_valid = dt_df[dt_df["uid"].isin(uid_to_idx) & (dt_df["text_id"] > 0)].copy()
    u_arr = dt_valid["uid"].map(uid_to_idx).values
    d_arr = dt_valid["day_idx"].values
    k_arr = dt_valid["kind"].values
    tid_arr = dt_valid["text_id"].values

    # Vectorized scatter-add by kind
    for kind in (0, 1, 2):
        mask = k_arr == kind
        if not mask.any():
            continue
        uk = u_arr[mask]
        dk = d_arr[mask]
        tk = tid_arr[mask]
        np.add.at(day_cnt[kind], (uk, dk), 1)
        # Process in chunks to keep peak memory tiny
        chunk = 50000
        for s in range(0, len(uk), chunk):
            e = min(s + chunk, len(uk))
            np.add.at(day_sum[kind], (uk[s:e], dk[s:e]), embs[tk[s:e]])

    # Prefix sums along day axis (axis=2): pref[:, :, d] = sum over days [0 .. d-1], strictly < d!
    pref_sum = np.zeros((3, n_u, 92, dim), dtype=np.float32)
    pref_sum[:, :, 1:, :] = np.cumsum(day_sum, axis=2)
    pref_cnt = np.zeros((3, n_u, 92), dtype=np.int32)
    pref_cnt[:, :, 1:] = np.cumsum(day_cnt, axis=2)

    def window_sum(kind, u_idx, d_idx, back_start, back_end):
        # Window [d - back_start, d - back_end), e.g., short 3d: back_start=3, back_end=0 -> [d-3, d)
        lo = np.clip(d_idx - back_start, 0, 91)
        hi = np.clip(d_idx - back_end, 0, 91)
        vec = pref_sum[kind, u_idx, hi] - pref_sum[kind, u_idx, lo]
        cnt = pref_cnt[kind, u_idx, hi] - pref_cnt[kind, u_idx, lo]
        return vec, cnt

    # 3. Compute semantic similarities for every row in dataset_tabular in chunks
    N = len(df)
    row_u = df["uid"].map(uid_to_idx).values
    row_d = df["day_idx"].values
    row_tid = df["text_id"].values
    has_vvec = (row_tid > 0).astype(np.float32)

    sim_cols = {
        "sem_has_video_vec": has_vvec,
        "sem_sim_sh_eng": np.zeros(N, dtype=np.float32),
        "sem_has_sh_eng": np.zeros(N, dtype=np.float32),
        "sem_sim_sh_deep": np.zeros(N, dtype=np.float32),
        "sem_has_sh_deep": np.zeros(N, dtype=np.float32),
        "sem_sim_sh_comb": np.zeros(N, dtype=np.float32),
        "sem_has_sh_comb": np.zeros(N, dtype=np.float32),
        "sem_sim_lg_eng": np.zeros(N, dtype=np.float32),
        "sem_has_lg_eng": np.zeros(N, dtype=np.float32),
        "sem_sim_lg_deep": np.zeros(N, dtype=np.float32),
        "sem_has_lg_deep": np.zeros(N, dtype=np.float32),
        "sem_sim_lg_comb": np.zeros(N, dtype=np.float32),
        "sem_has_lg_comb": np.zeros(N, dtype=np.float32),
        "sem_sim_cross": np.zeros(N, dtype=np.float32),
        "sem_has_cross": np.zeros(N, dtype=np.float32),
        "sem_sim_d1_comb": np.zeros(N, dtype=np.float32),
        "sem_sim_d7_comb": np.zeros(N, dtype=np.float32),
        "sem_drift_sh_lg": np.zeros(N, dtype=np.float32),
        "sem_sim_diff_sh_lg": np.zeros(N, dtype=np.float32),
    }

    chunk = 25000
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        u_c = row_u[s:e]
        d_c = row_d[s:e]
        v_emb = embs[row_tid[s:e]]  # already L2-normalized (0 for tid==0)
        hv = has_vvec[s:e]

        # Short (3d): [d-3, d)
        se_v, _ = window_sum(0, u_c, d_c, 3, 0)
        sd_v, _ = window_sum(1, u_c, d_c, 3, 0)
        sc_v = 2.0 * se_v + sd_v
        se_n, se_h = l2_norm_rows(se_v)
        sd_n, sd_h = l2_norm_rows(sd_v)
        sc_n, sc_h = l2_norm_rows(sc_v)

        # Long (25d non-overlapping): [d-28, d-3)
        le_v, _ = window_sum(0, u_c, d_c, 28, 3)
        ld_v, _ = window_sum(1, u_c, d_c, 28, 3)
        lc_v = 2.0 * le_v + ld_v
        le_n, le_h = l2_norm_rows(le_v)
        ld_n, ld_h = l2_norm_rows(ld_v)
        lc_n, lc_h = l2_norm_rows(lc_v)

        # Cross-scene (28d): [d-28, d)
        cr_v, _ = window_sum(2, u_c, d_c, 28, 0)
        cr_n, cr_h = l2_norm_rows(cr_v)

        # Cold-start 1d & 7d combined
        d1_v = 2.0 * window_sum(0, u_c, d_c, 1, 0)[0] + window_sum(1, u_c, d_c, 1, 0)[0]
        d7_v = 2.0 * window_sum(0, u_c, d_c, 7, 0)[0] + window_sum(1, u_c, d_c, 7, 0)[0]
        d1_n, _ = l2_norm_rows(d1_v)
        d7_n, _ = l2_norm_rows(d7_v)

        def dot(a, b):
            return np.sum(a * b, axis=1).astype(np.float32)

        sim_se = dot(v_emb, se_n) * hv
        sim_sd = dot(v_emb, sd_n) * hv
        sim_sc = dot(v_emb, sc_n) * hv
        sim_le = dot(v_emb, le_n) * hv
        sim_ld = dot(v_emb, ld_n) * hv
        sim_lc = dot(v_emb, lc_n) * hv
        sim_cr = dot(v_emb, cr_n) * hv
        sim_d1 = dot(v_emb, d1_n) * hv
        sim_d7 = dot(v_emb, d7_n) * hv

        both_sh_lg = sc_h * lc_h
        drift = np.where(both_sh_lg > 0.5, 1.0 - dot(sc_n, lc_n), 0.0).astype(np.float32)

        sim_cols["sem_sim_sh_eng"][s:e] = sim_se
        sim_cols["sem_has_sh_eng"][s:e] = se_h
        sim_cols["sem_sim_sh_deep"][s:e] = sim_sd
        sim_cols["sem_has_sh_deep"][s:e] = sd_h
        sim_cols["sem_sim_sh_comb"][s:e] = sim_sc
        sim_cols["sem_has_sh_comb"][s:e] = sc_h
        sim_cols["sem_sim_lg_eng"][s:e] = sim_le
        sim_cols["sem_has_lg_eng"][s:e] = le_h
        sim_cols["sem_sim_lg_deep"][s:e] = sim_ld
        sim_cols["sem_has_lg_deep"][s:e] = ld_h
        sim_cols["sem_sim_lg_comb"][s:e] = sim_lc
        sim_cols["sem_has_lg_comb"][s:e] = lc_h
        sim_cols["sem_sim_cross"][s:e] = sim_cr
        sim_cols["sem_has_cross"][s:e] = cr_h
        sim_cols["sem_sim_d1_comb"][s:e] = sim_d1
        sim_cols["sem_sim_d7_comb"][s:e] = sim_d7
        sim_cols["sem_drift_sh_lg"][s:e] = drift
        sim_cols["sem_sim_diff_sh_lg"][s:e] = (sim_sc - sim_lc) * both_sh_lg * hv

    # 4. Fit PCA(32) strictly on TRAIN split non-empty video embeddings (zero leakage!)
    print(f"[03] Fitting PCA({PCA_DIM}) strictly on train split video embeddings...")
    tr_mask = (df["split"].values == "train") & (row_tid > 0)
    tr_tids = np.unique(row_tid[tr_mask])
    pca = PCA(n_components=PCA_DIM, random_state=42)
    pca.fit(embs[tr_tids])
    print(f"     PCA({PCA_DIM}) explained variance ratio sum: {pca.explained_variance_ratio_.sum()*100:.2f}%")

    # Transform all unique texts once, then index
    unique_pca = np.zeros((len(ut_df), PCA_DIM), dtype=np.float32)
    unique_pca[1:] = pca.transform(embs[1:]).astype(np.float32)
    row_pca = unique_pca[row_tid]

    # Assemble text_features.parquet aligned 1-to-1 with dataset_tabular.parquet
    out_dict = dict(sim_cols)
    for i in range(PCA_DIM):
        out_dict[f"sem_pca_{i:02d}"] = row_pca[:, i]
    tf_df = pd.DataFrame(out_dict)
    tf_df.to_parquet(OUT_DATA / "text_features.parquet", index=False)
    print(f"[03] Saved {OUT_DATA / 'text_features.parquet'} shape={tf_df.shape}")

    # 5. Semantic Gap Audit on Test Split (strictly zero tabular features!)
    te_mask = (df["split"].values == "test") & (row_tid > 0)
    te_uids = df.loc[te_mask, "uid"].values
    te_eng = df.loc[te_mask, "y_engage"].values
    te_deep = df.loc[te_mask, "y_deep10"].values

    gap_audit = {"model": MODEL_NAME, "test_n_with_text": int(te_mask.sum()), "metrics": {}}
    print("\n=== [03] GPU Dense Semantic Audit (Nov Test Set, ZERO tabular features!) ===")
    for col, hcol, label in [
        ("sem_sim_sh_comb", "sem_has_sh_comb", "短期综合视频语义 (近3天)"),
        ("sem_sim_lg_eng", "sem_has_lg_eng", "长期互动视频语义 (前25天)"),
        ("sem_sim_lg_comb", "sem_has_lg_comb", "长期综合视频语义 (前25天)"),
        ("sem_sim_cross", "sem_has_cross", "跨场景文本语义 (搜索+商城)"),
    ]:
        scores = tf_df.loc[te_mask, col].values
        has_c = tf_df.loc[te_mask, hcol].values > 0.5
        by_u_e = defaultdict(list)
        by_u_d = defaultdict(list)
        for u, ye, yd, sc, hc in zip(te_uids, te_eng, te_deep, scores, has_c):
            if hc:
                by_u_e[u].append((int(ye), float(sc)))
                by_u_d[u].append((int(yd), float(sc)))
        wu_e = [a for lst in by_u_e.values() if len(lst) >= 15 and (a := fast_auc([x[0] for x in lst], [x[1] for x in lst])) is not None]
        wu_d = [a for lst in by_u_d.values() if len(lst) >= 15 and (a := fast_auc([x[0] for x in lst], [x[1] for x in lst])) is not None]
        gap_audit["metrics"][col] = {
            "label": label,
            "engage_within_user_auc": float(np.mean(wu_e)) if wu_e else None,
            "engage_users": len(wu_e),
            "deep10_within_user_auc": float(np.mean(wu_d)) if wu_d else None,
            "deep10_users": len(wu_d),
        }
        print(
            f"  {label:24s} | Engage Within-User AUC={np.mean(wu_e):.4f} ({len(wu_e):3d}u) | "
            f"Deep10 Within-User AUC={np.mean(wu_d):.4f} ({len(wu_d):3d}u)"
        )

    with open(OUT_RES / "semantic_gap_audit.json", "w", encoding="utf-8") as f:
        json.dump(gap_audit, f, ensure_ascii=False, indent=2)
    print(f"[03] Saved {OUT_RES / 'semantic_gap_audit.json'} | Total time: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
