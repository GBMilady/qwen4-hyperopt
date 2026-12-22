#!/usr/bin/env python3
"""
DFlash2 LoRA Retuner for Qwen4-35B-A3B-DFlash2:
  - Jointly trains LoRA adapters on DFlash2 transformer + fc + conv_proj + selector_hidden
  - Exponential block-position discount gamma=0.85 across B=12 (11 draft slots)
  - Top-K KL divergence loss against exact teacher top-K logits (unary + selector lattice!)
  - Calibrates decoupled conf_temp on the tau-gate softmax ONLY (preserving exact argmax/q_probs)
  - Exports a standard llama.cpp GGUF v3 LoRA adapter ready for ~5-25 ms hot-swap (Patch 0069)
"""

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Dataset Loader (DF2D v1 written by harvest-dflash2-data)
# ==============================================================================

def load_df2d(path: str):
    with open(path, "rb") as f:
        hdr_bytes = f.read(68)
        magic, ver, n_seqs, seq_len, n_extract, n_embd, top_k, n_vocab, mask_tok = struct.unpack(
            "<4sIIIIIIIi", hdr_bytes[:36]
        )
        assert magic == b"DF2D" and ver == 1, f"Bad DF2D header: {magic} v{ver}"
        target_layers = list(struct.unpack("<8i", hdr_bytes[36:68]))[:n_extract]

        tokens = np.empty((n_seqs, seq_len), dtype=np.int32)
        hc_feats = np.empty((n_seqs, seq_len, n_extract * n_embd), dtype=np.float16)
        tk_ids = np.empty((n_seqs, seq_len, top_k), dtype=np.int32)
        tk_logits = np.empty((n_seqs, seq_len, top_k), dtype=np.float16)

        for s in range(n_seqs):
            tokens[s] = np.frombuffer(f.read(seq_len * 4), dtype=np.int32)
            hc_feats[s] = np.frombuffer(
                f.read(seq_len * n_extract * n_embd * 2), dtype=np.float16
            ).reshape(seq_len, n_extract * n_embd)
            tk_ids[s] = np.frombuffer(
                f.read(seq_len * top_k * 4), dtype=np.int32
            ).reshape(seq_len, top_k)
            tk_logits[s] = np.frombuffer(
                f.read(seq_len * top_k * 2), dtype=np.float16
            ).reshape(seq_len, top_k)

    meta = {
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "n_extract": n_extract,
        "n_embd": n_embd,
        "top_k": top_k,
        "n_vocab": n_vocab,
        "mask_tok": mask_tok,
        "target_layers": target_layers,
    }
    return meta, tokens, hc_feats, tk_ids, tk_logits


# ==============================================================================
# 2. Exact Exported GGUF Tensor Loader
# ==============================================================================

def load_exported_dir(d: str, device: torch.device, dtype: torch.dtype):
    d = Path(d)
    manifest = json.loads((d / "manifest.json").read_text())
    out = {}
    for entry in manifest["tensors"]:
        np_dt = np.float32 if entry["dtype"] == "float32" else np.float16
        arr = np.fromfile(d / entry["file"], dtype=np_dt).reshape(entry["shape"])
        t = torch.from_numpy(arr.copy())
        if entry["dtype"] == "float32":
            out[entry["name"]] = t.to(device=device, dtype=torch.float32)
        else:
            out[entry["name"]] = t.to(device=device, dtype=dtype)
    return out


# ==============================================================================
# 3. Exact DFlash2 PyTorch Model + LoRA Layers
# ==============================================================================

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    v = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (v * w.float()).to(x.dtype)


def apply_rope_neox(x: torch.Tensor, pos: torch.Tensor, freq_base: float = 1e7) -> torch.Tensor:
    """
    x: [B, n_head, T, head_dim] (head_dim=128, n_rot=128)
    pos: [T] or [B, T] integer positions
    NEOX pairing: (i, i + head_dim//2) matching llama.cpp Qwen4/DFlash2 M-RoPE/NEOX.
    """
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (
        freq_base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    )
    if pos.dim() == 1:
        freqs = torch.outer(pos.float(), inv_freq)[None, None, :, :]  # [1, 1, T, half]
    else:
        freqs = pos.float()[:, None, :, None] * inv_freq[None, None, None, :]
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    xf = x.float()
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


class LoRALinear(nn.Module):
    """Frozen base weight [out, in] + trainable LoRA A [r, in], B [out, r]."""
    def __init__(self, name: str, weight: torch.Tensor, rank: int, alpha: float):
        super().__init__()
        self.gguf_name = name
        self.register_buffer("weight", weight)
        out_f, in_f = weight.shape
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / float(rank)
        # Keep LoRA params in FP32 for clean AdamW precision
        self.lora_a = nn.Parameter(torch.empty(rank, in_f, device=weight.device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight)
        h = F.linear(x.float(), self.lora_a)
        delta = F.linear(h, self.lora_b) * self.scale
        return base + delta.to(base.dtype)


def dflash2_conv(hidden: torch.Tensor, dynamic: torch.Tensor, base: torch.Tensor, side: int) -> torch.Tensor:
    """
    Exact match to llama_model_dflash::build_dflash2_conv (src/models/dflash2.cpp):
      hidden:  [B, T, hidden_size=2048]
      dynamic: [B, T, 512] -> reshaped [B, T, side=2, kernel=2, n_groups=128]
      base:    [side=2, kernel=2, hidden_size=2048]
    """
    B, T, H = hidden.shape
    group_size = 16
    n_groups = H // group_size
    dyn = dynamic.view(B, T, 2, 2, n_groups)[:, :, side]  # [B, T, kernel=2, n_groups]
    dyn_exp = dyn.unsqueeze(-1).expand(B, T, 2, n_groups, group_size).reshape(B, T, 2, H)
    w = dyn_exp + base[side].to(hidden.dtype)[None, None, :, :]  # [B, T, 2, H]
    # tap 0: current token; tap 1: previous token within the block (0 at t=0)
    out = w[:, :, 0, :] * hidden
    if T > 1:
        prev = torch.cat([torch.zeros_like(hidden[:, :1, :]), hidden[:, :-1, :]], dim=1)
        out = out + w[:, :, 1, :] * prev
    return out


class DFlash2RetuneModel(nn.Module):
    def __init__(
        self,
        dft_w: dict,
        tok_embd: torch.Tensor,
        lm_head: torch.Tensor,
        rank: int = 16,
        selector_rank_lora: int = 32,
        alpha: float = 32.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.n_layer = 5
        self.n_embd = 2048
        self.n_head = 16
        self.n_head_kv = 2
        self.head_dim = 128
        self.eps = eps
        self.alpha = float(alpha)

        self.register_buffer("tok_embd", tok_embd)
        self.register_buffer("lm_head", lm_head)
        self.register_buffer("enc_output_norm", dft_w["enc.output_norm.weight"])
        self.register_buffer("output_norm", dft_w["output_norm.weight"])
        self.register_buffer("selector_prev", dft_w["selector_predecessor.weight"])
        self.register_buffer("selector_next", dft_w["selector_successor.weight"])

        self.fc = LoRALinear("fc.weight", dft_w["fc.weight"], rank, alpha)
        self.selector_hidden = LoRALinear(
            "selector_hidden.weight", dft_w["selector_hidden.weight"], selector_rank_lora, alpha
        )

        self.layers = nn.ModuleList()
        for il in range(self.n_layer):
            p = f"blk.{il}."
            blk = nn.Module()
            blk.register_buffer("attn_norm", dft_w[p + "attn_norm.weight"])
            blk.register_buffer("attn_q_norm", dft_w[p + "attn_q_norm.weight"])
            blk.register_buffer("attn_k_norm", dft_w[p + "attn_k_norm.weight"])
            blk.register_buffer("ffn_norm", dft_w[p + "ffn_norm.weight"])
            blk.register_buffer("attn_conv_base", dft_w[p + "attn_conv_base"])
            blk.register_buffer("ffn_conv_base", dft_w[p + "ffn_conv_base"])

            blk.attn_conv_proj = LoRALinear(p + "attn_conv_proj.weight", dft_w[p + "attn_conv_proj.weight"], rank, alpha)
            blk.wq = LoRALinear(p + "attn_q.weight", dft_w[p + "attn_q.weight"], rank, alpha)
            blk.wk = LoRALinear(p + "attn_k.weight", dft_w[p + "attn_k.weight"], rank, alpha)
            blk.wv = LoRALinear(p + "attn_v.weight", dft_w[p + "attn_v.weight"], rank, alpha)
            blk.wo = LoRALinear(p + "attn_output.weight", dft_w[p + "attn_output.weight"], rank, alpha)

            blk.ffn_conv_proj = LoRALinear(p + "ffn_conv_proj.weight", dft_w[p + "ffn_conv_proj.weight"], rank, alpha)
            blk.ffn_gate = LoRALinear(p + "ffn_gate.weight", dft_w[p + "ffn_gate.weight"], rank, alpha)
            blk.ffn_up = LoRALinear(p + "ffn_up.weight", dft_w[p + "ffn_up.weight"], rank, alpha)
            blk.ffn_down = LoRALinear(p + "ffn_down.weight", dft_w[p + "ffn_down.weight"], rank, alpha)
            self.layers.append(blk)

    def lora_modules(self):
        mods = [self.fc, self.selector_hidden]
        for blk in self.layers:
            mods.extend([
                blk.attn_conv_proj, blk.wq, blk.wk, blk.wv, blk.wo,
                blk.ffn_conv_proj, blk.ffn_gate, blk.ffn_up, blk.ffn_down,
            ])
        return mods

    def forward_block(
        self,
        ctx_feats: torch.Tensor,   # [B, L_ctx, 10240]
        ctx_pos: torch.Tensor,     # [B, L_ctx]
        blk_tokens: torch.Tensor,  # [B, T_blk] (pos 0 = anchor, pos 1..T_blk-1 = MASK)
        blk_pos: torch.Tensor,     # [B, T_blk]
    ):
        """Returns final hidden states h [B, T_blk-1, 2048] for predicted positions 1..T_blk-1."""
        B, L_ctx, _ = ctx_feats.shape
        T_blk = blk_tokens.shape[1]

        inp_g = rms_norm(self.fc(ctx_feats), self.enc_output_norm, self.eps)  # [B, L_ctx, 2048]
        inpL = self.tok_embd[blk_tokens]  # [B, T_blk, 2048]

        # Causal attention mask: block query j attends to all L_ctx context keys + block keys 0..j
        # Mask shape [T_blk, L_ctx + T_blk] where True = allowed
        ctx_allow = torch.ones((T_blk, L_ctx), device=inpL.device, dtype=torch.bool)
        blk_allow = torch.tril(torch.ones((T_blk, T_blk), device=inpL.device, dtype=torch.bool))
        attn_mask = torch.cat([ctx_allow, blk_allow], dim=1)  # [T_blk, L_ctx + T_blk]

        for blk in self.layers:
            # 1. Context K/V from injected target features
            k_ctx = blk.wk(inp_g).view(B, L_ctx, self.n_head_kv, self.head_dim).transpose(1, 2)
            v_ctx = blk.wv(inp_g).view(B, L_ctx, self.n_head_kv, self.head_dim).transpose(1, 2)
            k_ctx = rms_norm(k_ctx, blk.attn_k_norm, self.eps)
            k_ctx = apply_rope_neox(k_ctx, ctx_pos)

            # 2. Noise block pre-norm + side-0 dynamic conv
            noise_norm = rms_norm(inpL, blk.attn_norm, self.eps)
            attn_dyn = blk.attn_conv_proj(noise_norm)
            noise_norm = dflash2_conv(noise_norm, attn_dyn, blk.attn_conv_base, side=0)

            q = blk.wq(noise_norm).view(B, T_blk, self.n_head, self.head_dim).transpose(1, 2)
            k_blk = blk.wk(noise_norm).view(B, T_blk, self.n_head_kv, self.head_dim).transpose(1, 2)
            v_blk = blk.wv(noise_norm).view(B, T_blk, self.n_head_kv, self.head_dim).transpose(1, 2)

            q = apply_rope_neox(rms_norm(q, blk.attn_q_norm, self.eps), blk_pos)
            k_blk = apply_rope_neox(rms_norm(k_blk, blk.attn_k_norm, self.eps), blk_pos)

            k_all = torch.cat([k_ctx, k_blk], dim=2)  # [B, 2, L_ctx+T_blk, 128]
            v_all = torch.cat([v_ctx, v_blk], dim=2)

            # Repeat KV heads 2 -> 16 for GQA
            k_rep = k_all.repeat_interleave(self.n_head // self.n_head_kv, dim=1)
            v_rep = v_all.repeat_interleave(self.n_head // self.n_head_kv, dim=1)

            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T_blk, self.n_embd)
            cur = blk.wo(attn_out)
            cur = dflash2_conv(cur, attn_dyn, blk.attn_conv_base, side=1)
            ffn_inp = cur + inpL

            # 3. FFN pre-norm + side-0 dynamic conv + SwiGLU + side-1 dynamic conv
            cur = rms_norm(ffn_inp, blk.ffn_norm, self.eps)
            ffn_dyn = blk.ffn_conv_proj(cur)
            cur = dflash2_conv(cur, ffn_dyn, blk.ffn_conv_base, side=0)
            cur = blk.ffn_down(F.silu(blk.ffn_gate(cur)) * blk.ffn_up(cur))
            cur = dflash2_conv(cur, ffn_dyn, blk.ffn_conv_base, side=1)
            inpL = cur + ffn_inp

        h = rms_norm(inpL[:, 1:, :], self.output_norm, self.eps)  # [B, T_blk-1, 2048]
        return h

    def score_candidates_full(
        self,
        h: torch.Tensor,          # [B, M, 2048]
        cand_ids: torch.Tensor,   # [B, M, K] int64
        prev_ids: torch.Tensor,   # [B, M] int64
    ):
        """
        Full-vocab exact logsumexp for unary top-K KL (prevents probability leakage to non-top-K tokens!)
        plus exact pairwise selector_hidden transition scores on the top-K candidates.
        """
        # Full-vocab unary logits [B, M, V] for exact log-partition function
        # Keep lm_head in native bfloat16/fp16 (avoid 2.03 GiB FP32 copy per step on MPS!)
        full_logits = F.linear(h.to(self.lm_head.dtype), self.lm_head).float()  # [B, M, V]
        log_z_full  = torch.logsumexp(full_logits, dim=-1, keepdim=True)  # [B, M, 1]
        unary_cands = torch.gather(full_logits, dim=-1, index=cand_ids)   # [B, M, K]
        log_p_unary = unary_cands - log_z_full                            # [B, M, K] exact full-vocab log-probs!

        # Pairwise selector transition on cand_ids: score = unary + <selector_prev[prev] * selector_hidden(h), selector_next[cand]>
        gate   = self.selector_hidden(h).float()        # [B, M, 256]
        prev_e = self.selector_prev[prev_ids].float()   # [B, M, 256]
        cond   = prev_e * gate                          # [B, M, 256]
        succ_e = self.selector_next[cand_ids].float()   # [B, M, K, 256]
        trans  = (cond.unsqueeze(2) * succ_e).sum(dim=-1)
        sel_scores = unary_cands + trans
        return log_p_unary, sel_scores


# ==============================================================================
# 4. Standard llama.cpp GGUF v3 LoRA Writer (Zero external gguf dep!)
# ==============================================================================

def write_gguf_lora(path: str, model: DFlash2RetuneModel, alpha: float, out_dtype=np.float16):
    """
    Writes a standard llama.cpp GGUF v3 LoRA adapter loadable by llama_adapter_lora_init().
    Each adapted tensor <name> exports:
      - <name>.lora_a: GGML shape [in_f, rank] (row-major [rank, in_f])
      - <name>.lora_b: GGML shape [rank, out_f] (row-major [out_f, rank])
    """
    GGUF_MAGIC = b"GGUF"
    GGUF_VERSION = 3
    GGUF_TYPE_FLOAT32 = 6
    GGUF_TYPE_STRING = 8
    GGML_TYPE_F32 = 0
    GGML_TYPE_F16 = 1
    ALIGNMENT = 32

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "dflash"),
        ("general.type", GGUF_TYPE_STRING, "adapter"),
        ("adapter.type", GGUF_TYPE_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, float(alpha)),
    ]

    tensors = []
    ggml_dt = GGML_TYPE_F16 if out_dtype == np.float16 else GGML_TYPE_F32
    for m in model.lora_modules():
        a_np = m.lora_a.detach().cpu().numpy().astype(out_dtype)  # [rank, in_f]
        b_np = m.lora_b.detach().cpu().numpy().astype(out_dtype)  # [out_f, rank]
        # GGML dims are reversed from PyTorch/NumPy row-major shape!
        tensors.append((m.gguf_name + ".lora_a", [a_np.shape[1], a_np.shape[0]], ggml_dt, a_np.tobytes()))
        tensors.append((m.gguf_name + ".lora_b", [b_np.shape[1], b_np.shape[0]], ggml_dt, b_np.tobytes()))

    buf = bytearray()
    buf += struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs))
    for k, t, v in kvs:
        buf += pack_str(k)
        buf += struct.pack("<I", t)
        if t == GGUF_TYPE_STRING:
            buf += pack_str(v)
        elif t == GGUF_TYPE_FLOAT32:
            buf += struct.pack("<f", v)

    cur_off = 0
    for name, dims, dt, raw in tensors:
        buf += pack_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", dt, cur_off)
        cur_off += len(raw)
        rem = cur_off % ALIGNMENT
        if rem:
            cur_off += ALIGNMENT - rem

    rem = len(buf) % ALIGNMENT
    if rem:
        buf += b"\x00" * (ALIGNMENT - rem)

    with open(path, "wb") as f:
        f.write(buf)
        written = 0
        for _, _, _, raw in tensors:
            f.write(raw)
            written += len(raw)
            rem = written % ALIGNMENT
            if rem:
                f.write(b"\x00" * (ALIGNMENT - rem))
                written += ALIGNMENT - rem
    print(f"Wrote GGUF v3 LoRA adapter: {path} ({os.path.getsize(path) / 1e6:.2f} MB, {len(tensors)} tensors, alpha={alpha})")


# ==============================================================================
# 5. Validation & Decoupled conf_temp Calibration
# ==============================================================================

@torch.no_grad()
def evaluate_and_calibrate(
    model: DFlash2RetuneModel,
    tokens: np.ndarray,
    hc_feats: np.ndarray,
    tk_ids: np.ndarray,
    tk_logits: np.ndarray,
    val_seqs: list,
    mask_tok: int,
    block_size: int,
    ctx_len: int,
    device: torch.device,
    dtype: torch.dtype,
    tau_list=(0.15, 0.20),
    conf_temps=(0.60, 0.75, 0.85, 0.95, 1.00, 1.15, 1.30, 1.50),
):
    model.eval()
    M = block_size - 1
    top_k_sel = 16
    all_acc_len = []
    pos_hits = np.zeros(M, dtype=np.int64)
    pos_tot = 0

    # Store (scores_sel [N, M, 16], chosen_idx [N, M], is_match [N, M]) for exact conf_temp sweep
    cal_scores = []
    cal_chosen = []
    cal_match = []

    seq_len = tokens.shape[1]
    starts = list(range(ctx_len, seq_len - block_size - 1, 24))

    for s in val_seqs:
        for st in starts:
            # Exact llama.cpp inference alignment:
            #   - Context KV has target hc_mixed features for positions [st-ctx_len .. st-1]
            #   - Block slot 0 has newly sampled anchor token[st] at pos = st
            #   - Block slots 1..M have MASK at pos = st+1..st+M, predicting teacher logits at [st .. st+M-1]
            c_feats = torch.from_numpy(hc_feats[s, st - ctx_len : st]).unsqueeze(0).to(device=device, dtype=dtype)
            c_pos = torch.arange(st - ctx_len, st, device=device, dtype=torch.long).unsqueeze(0)
            b_tok = torch.full((1, block_size), mask_tok, device=device, dtype=torch.long)
            b_tok[0, 0] = int(tokens[s, st])  # anchor token at pos = st
            b_pos = torch.arange(st, st + block_size, device=device, dtype=torch.long).unsqueeze(0)

            h = model.forward_block(c_feats, c_pos, b_tok, b_pos)  # [1, M, 2048]
            # Full-vocab unary top-16 candidates matching inference exactly!
            # Keep lm_head in native bfloat16/fp16 (avoid 2.03 GiB FP32 copy x 256 blocks on MPS!)
            full_logits = F.linear(h[0].to(model.lm_head.dtype), model.lm_head).float()  # [M, V]
            top_vals_cpu, top_ids_cpu = torch.topk(full_logits.cpu(), k=top_k_sel, dim=-1)  # [M, 16]
            top_vals = top_vals_cpu.to(device)
            top_ids  = top_ids_cpu.to(device)
            gate = model.selector_hidden(h[0]).float()  # [M, 256]

            # Exact teacher argmax target tokens (greedy target at pos st+i predicts token st+i+1)
            gt_next = [int(tk_ids[s, st + i, 0]) for i in range(M)]

            # Walk selector lattice autoregressively (exact match to common/speculative.cpp!)
            prev_tok = int(tokens[s, st])
            draft_toks = []
            step_scores = []
            step_chosen = []
            step_match = []
            streak = 0
            broken = False
            for i in range(M):
                cands = top_ids[i]  # [16]
                prev_e = model.selector_prev[prev_tok].float()  # [256]
                succ_e = model.selector_next[cands].float()     # [16, 256]
                scores = top_vals[i] + (succ_e * (prev_e * gate[i]).unsqueeze(0)).sum(dim=-1)
                best_k = int(torch.argmax(scores).item())
                pred_tok = int(cands[best_k].item())
                draft_toks.append(pred_tok)
                match = (pred_tok == gt_next[i])
                if not broken and match:
                    streak += 1
                    pos_hits[i] += 1
                else:
                    broken = True
                step_scores.append(scores.cpu().numpy())
                step_chosen.append(best_k)
                step_match.append(match)
                prev_tok = pred_tok

            all_acc_len.append(1 + streak)
            pos_tot += 1
            cal_scores.append(step_scores)
            cal_chosen.append(step_chosen)
            cal_match.append(step_match)

    cal_scores = np.array(cal_scores, dtype=np.float32)  # [N, M, 16]
    cal_chosen = np.array(cal_chosen, dtype=np.int32)    # [N, M]
    cal_match = np.array(cal_match, dtype=bool)          # [N, M]

    mean_len = float(np.mean(all_acc_len))
    pos_rates = [float(pos_hits[i]) / max(1, pos_tot) for i in range(M)]
    print(f"  Val ({pos_tot} blocks, B={block_size}): full-block mean_len={mean_len:.3f} (mean_acc={mean_len-1:.3f}/{M})")
    print("  Per-pos exact survival: " + " ".join(f"p{i+1}={r:.2f}" for i, r in enumerate(pos_rates)))

    best_cal = {}
    for tau in tau_list:
        best_score = -1.0
        best_row = None
        for ct in conf_temps:
            # Simulate p_cum < tau cutoff (min_m = 1) using decoupled conf_temp ONLY!
            s_max = cal_scores.max(axis=-1, keepdims=True)
            ex = np.exp((cal_scores - s_max) / ct)
            probs = ex / ex.sum(axis=-1, keepdims=True)
            p_chosen = np.take_along_axis(probs, cal_chosen[:, :, None], axis=-1)[:, :, 0]  # [N, M]
            p_cum = np.cumprod(p_chosen, axis=1)

            m_lens = []
            acc_lens = []
            for n in range(len(cal_scores)):
                m_eff = M
                for i in range(M):
                    if i >= 1 and p_cum[n, i] < tau:
                        m_eff = i
                        break
                m_lens.append(m_eff)
                streak = 0
                for i in range(m_eff):
                    if cal_match[n, i]:
                        streak += 1
                    else:
                        break
                acc_lens.append(1 + streak)
            avg_m = float(np.mean(m_lens))
            avg_acc = float(np.mean(acc_lens))
            # Throughput proxy: accepted tokens / (t_base + dt * M) with A100/M3 linear verify cost
            tps_proxy = avg_acc / (1.0 + 0.06 * avg_m)
            if tps_proxy > best_score:
                best_score = tps_proxy
                best_row = (ct, avg_m, avg_acc, tps_proxy)
        best_cal[tau] = best_row
        ct, avg_m, avg_acc, prox = best_row
        print(f"  Calibrated tau={tau:.2f}: best LLAMA_DFLASH2_CONF_TEMP={ct:.2f} -> avg_M={avg_m:.2f}, mean_len={avg_acc:.3f} (proxy={prox:.3f})")

    return mean_len, pos_rates, best_cal


# ==============================================================================
# 6. Main Training Loop
# ==============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to DF2D dataset .bin from harvest-dflash2-data")
    ap.add_argument("--dft-dir", required=True, help="Exported DFlash2 tensor dir from export-gguf-tensors")
    ap.add_argument("--tgt-dir", required=True, help="Exported target tok_embd + output tensor dir")
    ap.add_argument("--out-lora", required=True, help="Output GGUF v3 LoRA path")
    ap.add_argument("--block-size", type=int, default=12, help="Target block size B (default 12 -> 11 draft slots)")
    ap.add_argument("--ctx-len", type=int, default=128, help="Context feature window per sample")
    ap.add_argument("--gamma", type=float, default=0.85, help="Exponential position discount gamma")
    ap.add_argument("--kl-temp", type=float, default=1.0, help="Temperature for top-K KL distillation")
    ap.add_argument("--sel-weight", type=float, default=1.0, help="Weight on joint selector_hidden KL loss")
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank for transformer/fc/conv layers")
    ap.add_argument("--selector-rank", type=int, default=32, help="LoRA rank for selector_hidden")
    ap.add_argument("--alpha", type=float, default=32.0, help="LoRA alpha")
    ap.add_argument("--steps", type=int, default=240, help="Optimizer steps")
    ap.add_argument("--batch-size", type=int, default=4, help="Batch size (blocks per step)")
    ap.add_argument("--lr", type=float, default=5e-5, help="Peak learning rate")
    ap.add_argument("--val-every", type=int, default=60, help="Validate & snapshot best LoRA every N steps")
    ap.add_argument("--val-seqs", type=int, default=4, help="Held-out validation sequences")
    ap.add_argument("--mask-tok", type=int, default=248077, help="DFlash2 mask token ID (fallback if dataset has -1)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        dtype = torch.float32
    print(f"Device: {device} (dtype={dtype})")

    meta, tokens, hc_feats, tk_ids, tk_logits = load_df2d(args.dataset)
    if meta["mask_tok"] < 0:
        meta["mask_tok"] = args.mask_tok
    print(f"Loaded dataset: {meta}")

    dft_w = load_exported_dir(args.dft_dir, device, dtype)
    tgt_w = load_exported_dir(args.tgt_dir, device, dtype)
    tok_embd = tgt_w["token_embd.weight"]
    lm_head = tgt_w["output.weight"]

    model = DFlash2RetuneModel(
        dft_w, tok_embd, lm_head,
        rank=args.rank,
        selector_rank_lora=args.selector_rank,
        alpha=args.alpha,
    ).to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable LoRA params: {n_trainable:,} (rank={args.rank}, selector_rank={args.selector_rank}, alpha={args.alpha})")

    n_seqs = meta["n_seqs"]
    stride = max(2, n_seqs // max(1, args.val_seqs))
    val_seqs = [i for i in range(n_seqs) if (i % stride) == (stride - 1)][: args.val_seqs]
    val_set = set(val_seqs)
    train_seqs = [i for i in range(n_seqs) if i not in val_set]
    print(f"Stratified split: {len(train_seqs)} train seqs, {len(val_seqs)} val seqs ({val_seqs})")

    print("\n=== BEFORE RETUNING (Base DFlash2) ===")
    base_len, _, base_cal = evaluate_and_calibrate(
        model, tokens, hc_feats, tk_ids, tk_logits,
        val_seqs, meta["mask_tok"], args.block_size, args.ctx_len, device, dtype
    )

    # Exponential position weights: w_i = gamma^(i), normalized to mean 1.0
    M = args.block_size - 1
    pos_w = torch.tensor([args.gamma ** i for i in range(M)], device=device, dtype=torch.float32)
    pos_w = pos_w / pos_w.mean()
    print(f"\nPosition weights (gamma={args.gamma}): {[round(x, 3) for x in pos_w.tolist()]}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    warmup = max(1, args.steps // 10)
    def lr_lambda(step_idx):
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_len = base_len
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    seq_len = meta["seq_len"]
    max_start = seq_len - args.block_size - 1
    assert max_start > args.ctx_len, f"seq_len={seq_len} too small for ctx_len={args.ctx_len} + B={args.block_size}"

    t0 = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        b_ctx_feats, b_ctx_pos, b_blk_toks, b_blk_pos = [], [], [], []
        b_cand_ids, b_tgt_logits, b_prev_ids = [], [], []

        for _ in range(args.batch_size):
            s = train_seqs[np.random.randint(0, len(train_seqs))]
            st = np.random.randint(args.ctx_len, max_start)
            b_ctx_feats.append(hc_feats[s, st - args.ctx_len : st])
            b_ctx_pos.append(np.arange(st - args.ctx_len, st, dtype=np.int64))
            bt = np.full(args.block_size, meta["mask_tok"], dtype=np.int64)
            bt[0] = tokens[s, st]
            b_blk_toks.append(bt)
            b_blk_pos.append(np.arange(st, st + args.block_size, dtype=np.int64))

            b_cand_ids.append(tk_ids[s, st : st + M])       # [M, K]
            b_tgt_logits.append(tk_logits[s, st : st + M]) # [M, K]
            # Ground-truth predecessor from the actual sequence (consistent with hc_feats!)
            prevs = [int(tokens[s, st + i]) for i in range(M)]
            b_prev_ids.append(prevs)

        ctx_f = torch.from_numpy(np.stack(b_ctx_feats)).to(device=device, dtype=dtype)
        ctx_p = torch.from_numpy(np.stack(b_ctx_pos)).to(device=device)
        blk_t = torch.from_numpy(np.stack(b_blk_toks)).to(device=device)
        blk_p = torch.from_numpy(np.stack(b_blk_pos)).to(device=device)
        c_ids = torch.from_numpy(np.stack(b_cand_ids).astype(np.int64)).to(device=device)
        t_log = torch.from_numpy(np.stack(b_tgt_logits)).to(device=device, dtype=torch.float32)
        p_ids = torch.from_numpy(np.stack(b_prev_ids).astype(np.int64)).to(device=device)

        h = model.forward_block(ctx_f, ctx_p, blk_t, blk_p)  # [B, M, 2048]
        log_p_unary, sel_s = model.score_candidates_full(h, c_ids, p_ids)

        # True full-vocab-partition Top-K KL (unary) + Top-K selector KL (joint selector_hidden) with gamma=0.85!
        T = args.kl_temp
        p_tgt = F.softmax(t_log / T, dim=-1)
        log_p_tgt = F.log_softmax(t_log / T, dim=-1)
        kl_unary = (p_tgt * (log_p_tgt - log_p_unary)).sum(dim=-1)
        kl_sel   = (p_tgt * (log_p_tgt - F.log_softmax(sel_s / T, dim=-1))).sum(dim=-1)

        loss_unary = (kl_unary * pos_w[None, :]).mean()
        loss_sel   = (kl_sel   * pos_w[None, :]).mean() * (T * T)
        loss = loss_unary + args.sel_weight * loss_sel

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()

        if step % 30 == 0 or step == 1 or step == args.steps:
            dt = time.perf_counter() - t0
            print(
                f"  step {step:4d}/{args.steps} | loss={loss.item():.4f} "
                f"(unary={loss_unary.item():.4f}, sel={loss_sel.item():.4f}) | "
                f"lr={sched.get_last_lr()[0]:.2e} | {dt:.1f}s",
                flush=True,
            )
        if step % args.val_every == 0 or step == args.steps:
            cur_len, _, _ = evaluate_and_calibrate(
                model, tokens, hc_feats, tk_ids, tk_logits,
                val_seqs, meta["mask_tok"], args.block_size, args.ctx_len, device, dtype
            )
            if cur_len > best_len:
                best_len = cur_len
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
                print(f"  * New best val mean_len={best_len:.3f} (checkpoint saved)", flush=True)
            model.train()

    # Restore best validation LoRA checkpoint before final eval & export
    cur_sd = model.state_dict()
    for k, v in best_state.items():
        cur_sd[k].copy_(v.to(device))

    print("\n=== AFTER RETUNING (Best Val Checkpoint: DFlash2 + LoRA + selector_hidden) ===")
    new_len, _, new_cal = evaluate_and_calibrate(
        model, tokens, hc_feats, tk_ids, tk_logits,
        val_seqs, meta["mask_tok"], args.block_size, args.ctx_len, device, dtype
    )
    print(f"\nDELTA mean_len (B={args.block_size}): {base_len:.3f} -> {new_len:.3f} ({new_len - base_len:+.3f} tok/step!)")

    write_gguf_lora(args.out_lora, model, alpha=args.alpha, out_dtype=np.float16)


if __name__ == "__main__":
    main()
