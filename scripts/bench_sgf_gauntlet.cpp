// SGF (arXiv:2612.17084) vs Qwen4-35B-A3B (30 GDN + 10 QSA) Empirical Gauntlet Harness (v2 — Clean Native Cell Preservation)
// Runs E-LC2 (Pre-RoPE KV Merging vs Post-RoPE vs Streaming vs Full KV, preserving exact PLE cell metadata & true positions),
//      E-LC3 (5-Arm Ablation: Full QSA vs Bounded-Only vs Prompt-Text Injection vs
//             Context-Preserving QSA-Only KV Rehydration vs Isolated KV Rehydration),
//      E-LC4 (Lossless Tiered Neural-Index QSA: GPU Lightning Indexer 8K->1M + F_NOCACHE NVMe sparse gather).

#include "llama.h"
#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static constexpr int   QWEN4_HEAD_DIM  = 256;
static constexpr int   QWEN4_N_HEAD_KV = 2;
static constexpr int   QWEN4_ROPE_DIM  = 64;
static constexpr float QWEN4_ROPE_BASE = 10000000.0f;

static void rope_rotate_vec(float * k_head, float pos_delta) {
    if (pos_delta == 0.0f) return;
    const float theta_scale = powf(QWEN4_ROPE_BASE, -2.0f / (float) QWEN4_ROPE_DIM);
    float theta = pos_delta;
    for (int i = 0; i < QWEN4_ROPE_DIM / 2; ++i) {
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = k_head[i];
        const float x1 = k_head[i + QWEN4_ROPE_DIM / 2];
        k_head[i]                      = x0 * c - x1 * s;
        k_head[i + QWEN4_ROPE_DIM / 2] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

static void rope_rotate_cell(float * k_cell, int n_head_kv, int head_dim, float pos_delta) {
    for (int h = 0; h < n_head_kv; ++h) {
        rope_rotate_vec(k_cell + h * head_dim, pos_delta);
    }
}

static ggml_tensor * get_v_storage_tensor(llama_kv_cache * kv, int32_t il) {
    struct ggml_init_params gp = { 64 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * tmp = ggml_init(gp);
    llama_kv_cache::slot_info sinfo;
    sinfo.s0 = 0; sinfo.s1 = 0;
    ggml_tensor * v_view = kv->get_v(tmp, il, 1, sinfo);
    ggml_tensor * v_raw  = v_view->view_src ? v_view->view_src : v_view;
    ggml_free(tmp);
    return v_raw;
}

static void read_cells_f32(const ggml_tensor * t, uint32_t cell0, uint32_t count, std::vector<float> & out) {
    const int64_t ne0 = t->ne[0];
    out.resize((size_t) count * ne0);
    const size_t row_bytes = t->nb[1];
    const size_t off       = (size_t) cell0 * row_bytes;
    const size_t nbytes    = (size_t) count * row_bytes;
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), off, nbytes);
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) count * ne0);
        ggml_backend_tensor_get(t, tmp.data(), off, nbytes);
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = ggml_fp16_to_fp32(tmp[i]);
    } else {
        fprintf(stderr, "Unsupported tensor type %s\n", ggml_type_name(t->type));
        exit(1);
    }
}

static void write_cells_f32(ggml_tensor * t, uint32_t cell0, uint32_t count, const std::vector<float> & in) {
    const int64_t ne0 = t->ne[0];
    const size_t row_bytes = t->nb[1];
    const size_t off       = (size_t) cell0 * row_bytes;
    const size_t nbytes    = (size_t) count * row_bytes;
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, in.data(), off, nbytes);
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) count * ne0);
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = ggml_fp32_to_fp16(in[i]);
        ggml_backend_tensor_set(t, tmp.data(), off, nbytes);
    } else {
        fprintf(stderr, "Unsupported tensor type %s\n", ggml_type_name(t->type));
        exit(1);
    }
}

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & s, bool add_bos) {
    int n_max = (int) s.size() + 16;
    std::vector<llama_token> toks(n_max);
    int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), toks.data(), n_max, add_bos, true);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), toks.data(), -n, add_bos, true);
    }
    toks.resize(n);
    return toks;
}

static int prefill_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, int chunk = 512, bool logits_last = true) {
    int n = (int) toks.size();
    for (int i = 0; i < n; i += chunk) {
        int m = std::min(chunk, n - i);
        llama_batch batch = llama_batch_init(m, 0, 1);
        for (int j = 0; j < m; ++j) {
            batch.token[j]     = toks[i + j];
            batch.pos[j]       = pos0 + i + j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = (logits_last && (i + j == n - 1)) ? 1 : 0;
        }
        batch.n_tokens = m;
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) return rc;
    }
    return 0;
}

static int argmax_logits(const float * logits, int n_vocab) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
}

static std::string greedy_generate(llama_context * ctx, const llama_vocab * vocab, int start_pos, int max_tokens) {
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::string out;
    int pos = start_pos;
    for (int step = 0; step < max_tokens; ++step) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token tok = argmax_logits(logits, n_vocab);
        if (llama_vocab_is_eog(vocab, tok)) break;
        char buf[128];
        int len = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (len > 0) out.append(buf, len);
        if (out.find('\n') != std::string::npos && out.size() > 6) break;

        llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0] = tok; b.pos[0] = pos++; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
        if (llama_decode(ctx, b) != 0) { llama_batch_free(b); break; }
        llama_batch_free(b);
    }
    return out;
}

static double eval_ppl(llama_context * ctx, const llama_vocab * vocab, const std::vector<llama_token> & eval_toks, int pos0, double & out_tok_ms) {
    const int n_vocab = llama_vocab_n_tokens(vocab);
    double nll_sum = 0.0;
    int count = 0;
    auto t0 = clk::now();
    for (size_t i = 0; i < eval_toks.size(); ++i) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        float max_l = logits[0];
        for (int v = 1; v < n_vocab; ++v) if (logits[v] > max_l) max_l = logits[v];
        double sum_exp = 0.0;
        for (int v = 0; v < n_vocab; ++v) sum_exp += exp((double)(logits[v] - max_l));
        double log_prob = (double)(logits[eval_toks[i]] - max_l) - log(sum_exp);
        nll_sum -= log_prob;
        count++;

        if (i + 1 < eval_toks.size()) {
            llama_batch b = llama_batch_init(1, 0, 1);
            b.token[0] = eval_toks[i];
            b.pos[0]   = pos0 + (int) i;
            b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
            if (llama_decode(ctx, b) != 0) { llama_batch_free(b); break; }
            llama_batch_free(b);
        }
    }
    out_tok_ms = ms_since(t0) / std::max(1, count - 1);
    return exp(nll_sum / std::max(1, count));
}

// Clean Native-Position Bounded Compaction for QSA KV + Indexer (Zero PLE/v_cells corruption!):
// Keeps:
//   - Anchor [0 .. anchor-1] exact at true positions 0..anchor-1
//   - Recent Window [L-window .. L-1] exact at true positions L-window..L-1 (preserves PLE ext.tok & exact RoPE!)
//   - If n_wells > 0: keeps n_wells contiguous cells at [L-window-n_wells .. L-window-1] (or evenly spaced)
//     holding mass-weighted centroids of middle [anchor .. L-window-1], and seq_rm's ONLY [anchor .. L-window-n_wells-1]!
//   - Leaves all 30 GDN recurrent layers intact at pos = L-1!
// merge_mode: 0 = Streaming (n_wells=0), 1 = Pre-RoPE centroid merge, 2 = Post-RoPE naive merge
static double compact_qsa_clean(llama_context * ctx, int L, int anchor, int n_wells, int window, int merge_mode) {
    auto t0 = clk::now();
    const int mid_start = anchor;
    const int mid_end   = L - window;
    const int mid_len   = mid_end - mid_start;
    const int well_dst0 = mid_end - n_wells; // contiguous block right behind the live exact window!

    auto * mem_hyb = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    auto * kv_attn = mem_hyb->get_mem_attn();
    auto * kv_idx  = mem_hyb->get_mem_idx();

    if (n_wells > 0 && mid_len > n_wells) {
        for (uint32_t il : kv_attn->get_layer_ids()) {
            ggml_tensor * tk   = kv_attn->get_k_storage(il);
            ggml_tensor * tv   = get_v_storage_tensor(kv_attn, il);
            ggml_tensor * tidx = kv_idx->get_k_storage(il);
            const int embd_kv  = (int) tk->ne[0];
            const int embd_idx = (int) tidx->ne[0];

            std::vector<float> k_mid, v_mid, idx_mid;
            read_cells_f32(tk,   mid_start, mid_len, k_mid);
            read_cells_f32(tv,   mid_start, mid_len, v_mid);
            read_cells_f32(tidx, mid_start, mid_len, idx_mid);

            if (merge_mode == 1) {
                for (int m = 0; m < mid_len; ++m) {
                    rope_rotate_cell(k_mid.data() + (size_t) m * embd_kv, QWEN4_N_HEAD_KV, QWEN4_HEAD_DIM, -(float)(mid_start + m));
                }
            }

            // 3-iter similarity-aware Lloyd clustering into n_wells wells in Pre-RoPE (or Post-RoPE) key space
            std::vector<std::vector<float>> cent(n_wells, std::vector<float>(embd_kv, 0.0f));
            for (int w = 0; w < n_wells; ++w) {
                int src = (int)(((int64_t) w * mid_len) / n_wells);
                memcpy(cent[w].data(), k_mid.data() + (size_t) src * embd_kv, embd_kv * sizeof(float));
            }
            std::vector<int> assign(mid_len, 0);
            for (int iter = 0; iter < 3; ++iter) {
                std::vector<int> cnt(n_wells, 0);
                std::vector<std::vector<float>> acc(n_wells, std::vector<float>(embd_kv, 0.0f));
                for (int m = 0; m < mid_len; ++m) {
                    const float * km = k_mid.data() + (size_t) m * embd_kv;
                    int base_w = (int)(((int64_t) m * n_wells) / mid_len);
                    int w_lo = std::max(0, base_w - 16), w_hi = std::min(n_wells - 1, base_w + 16);
                    int best_w = base_w; float best_d = 1e30f;
                    for (int w = w_lo; w <= w_hi; ++w) {
                        const float * cw = cent[w].data();
                        float d = 0.0f;
                        for (int c = 0; c < embd_kv; ++c) { float df = km[c] - cw[c]; d += df * df; }
                        if (d < best_d) { best_d = d; best_w = w; }
                    }
                    assign[m] = best_w; cnt[best_w]++;
                    for (int c = 0; c < embd_kv; ++c) acc[best_w][c] += km[c];
                }
                for (int w = 0; w < n_wells; ++w) {
                    if (cnt[w] > 0) {
                        float inv = 1.0f / (float) cnt[w];
                        for (int c = 0; c < embd_kv; ++c) cent[w][c] = acc[w][c] * inv;
                    }
                }
            }

            struct Well { std::vector<float> k, v, idx; double pos_sum = 0.0; int mass = 0; };
            std::vector<Well> wells(n_wells);
            for (int w = 0; w < n_wells; ++w) {
                wells[w].k.assign(embd_kv, 0.0f);
                wells[w].v.assign(embd_kv, 0.0f);
                wells[w].idx.assign(embd_idx, 0.0f);
            }
            for (int m = 0; m < mid_len; ++m) {
                int w = assign[m];
                wells[w].mass++; wells[w].pos_sum += (double)(mid_start + m);
                const float * km = k_mid.data() + (size_t) m * embd_kv;
                const float * vm = v_mid.data() + (size_t) m * embd_kv;
                const float * im = idx_mid.data() + (size_t) m * embd_idx;
                for (int c = 0; c < embd_kv; ++c)  { wells[w].k[c] += km[c]; wells[w].v[c] += vm[c]; }
                for (int c = 0; c < embd_idx; ++c) { wells[w].idx[c] += im[c]; }
            }
            for (int w = 0; w < n_wells; ++w) {
                if (wells[w].mass == 0) {
                    int m = (int)(((int64_t) w * mid_len) / n_wells);
                    wells[w].mass = 1; wells[w].pos_sum = (double)(mid_start + m);
                    memcpy(wells[w].k.data(),   k_mid.data()   + (size_t) m * embd_kv,  embd_kv  * sizeof(float));
                    memcpy(wells[w].v.data(),   v_mid.data()   + (size_t) m * embd_kv,  embd_kv  * sizeof(float));
                    memcpy(wells[w].idx.data(), idx_mid.data() + (size_t) m * embd_idx, embd_idx * sizeof(float));
                } else {
                    float inv = 1.0f / (float) wells[w].mass;
                    for (int c = 0; c < embd_kv; ++c)  { wells[w].k[c] *= inv; wells[w].v[c] *= inv; }
                    for (int c = 0; c < embd_idx; ++c) { wells[w].idx[c] *= inv; }
                }
            }
            std::vector<int> order(n_wells);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return (wells[a].pos_sum / wells[a].mass) < (wells[b].pos_sum / wells[b].mass);
            });

            std::vector<float> k_out((size_t) n_wells * embd_kv);
            std::vector<float> v_out((size_t) n_wells * embd_kv);
            std::vector<float> i_out((size_t) n_wells * embd_idx, 0.0f);
            for (int r = 0; r < n_wells; ++r) {
                int w = order[r];
                int slot_pos = well_dst0 + r;
                if (merge_mode == 1) {
                    rope_rotate_cell(wells[w].k.data(), QWEN4_N_HEAD_KV, QWEN4_HEAD_DIM, (float) slot_pos);
                }
                memcpy(k_out.data() + (size_t) r * embd_kv,  wells[w].k.data(), embd_kv * sizeof(float));
                memcpy(v_out.data() + (size_t) r * embd_kv,  wells[w].v.data(), embd_kv * sizeof(float));
                // Keep only k_raw[0..127] (zero k_pooled[128..255] so kpool rebuilds cleanly)
                memcpy(i_out.data() + (size_t) r * embd_idx, wells[w].idx.data(), 128 * sizeof(float));
            }
            write_cells_f32(tk,   well_dst0, n_wells, k_out);
            write_cells_f32(tv,   well_dst0, n_wells, v_out);
            write_cells_f32(tidx, well_dst0, n_wells, i_out);
        }
    }

    // Evict ONLY [anchor .. well_dst0 - 1] from attn & idx! Window [mid_end..L-1] stays untouched at true pos!
    kv_attn->seq_rm(0, anchor, well_dst0);
    kv_idx->seq_rm (0, anchor, well_dst0);
    mem_hyb->seq_keep(0);
    return ms_since(t0);
}

// Splice rehydrated statement KV from scratch_ctx [src_start..src_start+len-1] into main_ctx's
// physical cells for logical positions [dst_pos0..dst_pos0+len-1] across the 10 QSA layers ONLY!
static void splice_qsa_kv_by_pos(llama_context * main_ctx, llama_context * scratch_ctx,
                                 int src_cell0, int len, int dst_pos0) {
    auto * main_hyb = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(main_ctx));
    auto * scr_hyb  = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(scratch_ctx));
    auto * main_kvc = main_hyb->get_mem_attn();
    auto * main_idx = main_hyb->get_mem_idx();
    auto * scr_kvc  = scr_hyb->get_mem_attn();
    auto * scr_idx  = scr_hyb->get_mem_idx();

    const auto & cells = main_kvc->get_cells(0);
    std::vector<uint32_t> dst_cells(len, UINT32_MAX);
    for (uint32_t c = 0; c < cells.size(); ++c) {
        if (!cells.is_empty(c) && cells.seq_has(c, 0)) {
            int p = cells.pos_get(c);
            if (p >= dst_pos0 && p < dst_pos0 + len) {
                dst_cells[p - dst_pos0] = c;
            }
        }
    }
    for (int t = 0; t < len; ++t) {
        if (dst_cells[t] == UINT32_MAX) {
            fprintf(stderr, "ERROR: missing live cell for pos %d in splice_qsa_kv_by_pos!\n", dst_pos0 + t);
            exit(1);
        }
    }

    const float pos_delta = (float)(dst_pos0 - src_cell0);
    for (uint32_t il : main_kvc->get_layer_ids()) {
        std::vector<float> ks, vs, is;
        read_cells_f32(scr_kvc->get_k_storage(il),        src_cell0, len, ks);
        read_cells_f32(get_v_storage_tensor(scr_kvc, il), src_cell0, len, vs);
        read_cells_f32(scr_idx->get_k_storage(il),        src_cell0, len, is);

        const int embd_kv  = (int) scr_kvc->get_k_storage(il)->ne[0];
        const int embd_idx = (int) scr_idx->get_k_storage(il)->ne[0];
        for (int t = 0; t < len; ++t) {
            rope_rotate_cell(ks.data() + (size_t) t * embd_kv, QWEN4_N_HEAD_KV, QWEN4_HEAD_DIM, pos_delta);
        }

        auto * tk_d = main_kvc->get_k_storage(il);
        auto * tv_d = get_v_storage_tensor(main_kvc, il);
        auto * ti_d = main_idx->get_k_storage(il);

        for (int t = 0; t < len; ++t) {
            std::vector<float> k1(ks.begin() + (size_t)t * embd_kv,  ks.begin() + (size_t)(t+1) * embd_kv);
            std::vector<float> v1(vs.begin() + (size_t)t * embd_kv,  vs.begin() + (size_t)(t+1) * embd_kv);
            std::vector<float> i1(is.begin() + (size_t)t * embd_idx, is.begin() + (size_t)(t+1) * embd_idx);
            write_cells_f32(tk_d, dst_cells[t], 1, k1);
            write_cells_f32(tv_d, dst_cells[t], 1, v1);
            write_cells_f32(ti_d, dst_cells[t], 1, i1);
        }
    }
    main_hyb->seq_keep(0);
}

static std::string make_technical_paragraph(int idx) {
    static const char * topics[] = {
        "In unified-memory GPU architectures, avoiding redundant DRAM round-trips between producer and consumer shaders dictates whether small-batch matrix-vector workloads hit the memory bandwidth roofline. Tile sizing must balance threadgroup register pressure against last-level system cache residency.",
        "Modern NVMe namespaces achieve peak throughput only when aligned 256 KiB requests saturate queue depth sixteen or higher. Unaligned four-kilobyte random reads trigger flash translation layer amplification and collapse effective sustained bandwidth by an order of magnitude.",
        "Rotary positional embeddings rotate paired feature dimensions by geometrically spaced frequencies. Because two-dimensional planar rotations are orthogonal, inverting a stored key back to its position-free frame requires only negating the sine angle without calibration error.",
        "Sparse mixture-of-experts decoding obeys an occupancy curve governed by the birthday problem: as speculative verification batch size increases, the expected union of distinct activated experts grows sublinearly until every expert weight slice streams from memory.",
        "Gated linear recurrence layers maintain a fixed-size associative state matrix that updates online per token. Unlike sliding-window attention, rolling back a speculative rejection requires either checkpointing the matrix or replaying bounded pending inputs from a saved anchor.",
        "Lossless floating-point weight compression exploits the low Shannon entropy of exponent bits while preserving mantissa fidelity verbatim. Hierarchical lookup tables in fast on-chip SRAM enable parallel warp-level Huffman decoding directly inside matmul prologues.",
        "Distributed tensor parallelism across high-latency links bottlenecks on per-layer all-reduce barriers, whereas expert parallelism overlaps token dispatch with local shared-expert matrix multiplications across independent communication streams.",
        "Flash attention tiles queries and keys into on-chip shared memory and maintains running row maxima and normalization denominators so exact softmax outputs materialize without ever writing the quadratic attention matrix back to main memory."
    };
    char buf[1024];
    snprintf(buf, sizeof(buf),
             "Section %d.%d (Log %04d): %s Furthermore, engineering audit cycle #%d confirmed that measuring wall-clock latency alongside exact numerical checksums eliminates silent regressions across compiler upgrades.\n",
             (idx / 8) + 1, (idx % 8) + 1, 1000 + idx * 7, topics[idx % 8], idx * 3 + 11);
    return std::string(buf);
}

// ============================================================================
// E-LC2: Pre-RoPE KV Merging vs Post-RoPE vs Streaming vs Full KV (Clean Native Positions!)
// Tests BOTH repetitive continuation (local window sufficient) AND long-range recall continuation
// (referring back to distinct details planted in the middle [64..L-1024]!).
// ============================================================================
static void run_elc2(llama_model * model, const llama_vocab * vocab) {
    printf("\n====================================================================\n");
    printf("  E-LC2: Pre-RoPE KV Merging vs Post-RoPE vs Streaming vs Full KV\n");
    printf("====================================================================\n");

    // Build a diverse 8,192-token corpus with distinct early technical chapters + a continuation
    // that synthesizes and references concepts from across the whole 8K document!
    std::string body = "Technical Systems Engineering Dossier — Reference Specification.\n";
    for (int i = 0; i < 120; ++i) body += make_technical_paragraph(i);
    // Also create a second eval block that recalls early Section 1..4 phrasing directly
    std::string eval_local, eval_distant;
    for (int i = 120; i < 126; ++i) eval_local += make_technical_paragraph(i);
    eval_distant = "Summary review of earlier entries:\n";
    for (int i = 2; i < 8; ++i) eval_distant += make_technical_paragraph(i);

    auto body_toks  = tokenize_str(vocab, body, true);
    auto local_toks = tokenize_str(vocab, eval_local, false);
    auto dist_toks  = tokenize_str(vocab, eval_distant, false);
    if (body_toks.size() > 8192)  body_toks.resize(8192);
    if (local_toks.size() > 200)  local_toks.resize(200);
    if (dist_toks.size() > 200)   dist_toks.resize(200);
    const int L = (int) body_toks.size();
    printf("Corpus: L=%d ctx tokens | Local tail=%zu toks | Distant-recall tail=%zu toks\n",
           L, local_toks.size(), dist_toks.size());

    const int ANCHOR = 64;
    struct ArmCfg { const char * name; int mode; int n_wells; int window; bool compact; };
    std::vector<ArmCfg> arms = {
        { "Full Native QSA KV (8192 cells)",                  0,   0,   0, false },
        { "Streaming Sinks+Window (1024 = 64 + 960)",         0,   0, 960, true  },
        { "Pre-RoPE Merged Field  (1024 = 64 + 256 + 704)",   1, 256, 704, true  },
        { "Post-RoPE Naive Merge  (1024 = 64 + 256 + 704)",   2, 256, 704, true  },
        { "Pre-RoPE Heavy Field   (1024 = 64 + 512 + 448)",   1, 512, 448, true  },
    };

    // Prefill full 8192 once and snapshot state to RAM so every arm runs in ~10s!
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 10240; cp.n_batch = 512; cp.n_ubatch = 512;
    cp.n_threads = 6; cp.n_threads_batch = 6;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    prefill_tokens(ctx, body_toks, 0, 512, false);
    std::vector<uint8_t> base_state(llama_state_seq_get_size(ctx, 0));
    llama_state_seq_get_data(ctx, base_state.data(), base_state.size(), 0);

    for (const auto & arm : arms) {
        double compact_ms = 0.0, tok_ms_l = 0.0, tok_ms_d = 0.0;
        // 1. Local continuation PPL
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_state_seq_set_data(ctx, base_state.data(), base_state.size(), 0);
        if (arm.compact) compact_ms = compact_qsa_clean(ctx, L, ANCHOR, arm.n_wells, arm.window, arm.mode);
        {
            llama_batch b = llama_batch_init(1, 0, 1);
            b.token[0] = local_toks[0]; b.pos[0] = L; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
            llama_decode(ctx, b); llama_batch_free(b);
        }
        std::vector<llama_token> ltail(local_toks.begin() + 1, local_toks.end());
        double ppl_local = eval_ppl(ctx, vocab, ltail, L + 1, tok_ms_l);

        // 2. Distant-recall continuation PPL (references Section 1.3..1.8 buried at pos ~200..700!)
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_state_seq_set_data(ctx, base_state.data(), base_state.size(), 0);
        if (arm.compact) compact_qsa_clean(ctx, L, ANCHOR, arm.n_wells, arm.window, arm.mode);
        {
            llama_batch b = llama_batch_init(1, 0, 1);
            b.token[0] = dist_toks[0]; b.pos[0] = L; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
            llama_decode(ctx, b); llama_batch_free(b);
        }
        std::vector<llama_token> dtail(dist_toks.begin() + 1, dist_toks.end());
        double ppl_dist = eval_ppl(ctx, vocab, dtail, L + 1, tok_ms_d);

        printf("  %-48s | Local PPL=%6.4f | Dist PPL=%6.4f | compact=%6.1f ms | dec=%5.2f ms/tok\n",
               arm.name, ppl_local, ppl_dist, compact_ms, tok_ms_l);
    }
    llama_free(ctx);
}

// ============================================================================
// E-LC3: 5-Arm SGF Ablation on Hybrid 30-GDN + 10-QSA (Clean Native Positions!)
// ============================================================================
struct FactNeedle {
    std::string category;
    std::string preceding;
    std::string statement;
    std::string question;
    std::string expected;
    int target_para;
};

static void run_elc3(llama_model * model, const llama_vocab * vocab) {
    printf("\n====================================================================\n");
    printf("  E-LC3: 5-Arm SGF Ablation on Hybrid 30-GDN + 10-QSA (Clean Native)\n");
    printf("====================================================================\n");

    std::vector<FactNeedle> needles = {
        { "single", "Telemetry ledger checkpoint alpha-7 completed normally. ",
          "The emergency override passkey for Sector 9 is KESTREL-4829.",
          "What is the emergency override passkey for Sector 9? Reply with only the passkey.", "KESTREL-4829", 8 },
        { "single", "Acoustic array calibration concluded after thermal soak. ",
          "The deep-sea buoy designated Hydro-14 transmits on frequency 741.8 kHz.",
          "What frequency does deep-sea buoy Hydro-14 transmit on? Reply concisely.", "741.8", 24 },
        { "single", "Vault inventory sign-off by chief quartermaster Mira Chen. ",
          "Backup generator unit G-07 was assigned serial number ZQ-99142.",
          "What is the serial number of backup generator unit G-07? Reply with only the serial number.", "ZQ-99142", 42 },
        { "single", "Cryogenic storage pressure nominal across all three manifolds. ",
          "The secondary coolant valve opens automatically at 318.4 Kelvin.",
          "At what temperature does the secondary coolant valve open? Reply concisely.", "318.4", 60 },
        { "update", "Revised contractor dispatch confirmed on Tuesday afternoon. ",
          "Update on water heater quote: Bluestone Plumbing revised the final cost from $1,180 to $1,425.",
          "What is the revised final water heater quote from Bluestone Plumbing? Reply with only the dollar amount.", "1,425", 75 },
        { "update", "Flight operations bulletin 19 superseded the March roster. ",
          "Updated launch window for Orbital Relay 4: rescheduled from May 12 to August 27.",
          "What is the rescheduled launch date for Orbital Relay 4? Reply concisely.", "August 27", 88 },
        { "update", "Security rotation log verified by operations lead. ",
          "New docking bay access port changed from port 8443 to port 9127.",
          "What is the new docking bay access port? Reply with only the port number.", "9127", 98 },
        { "update", "Lab reagent restocking notice from Dr. Okafor. ",
          "Target catalyst concentration updated from 2.4 molar to 6.8 molar.",
          "What is the updated target catalyst concentration? Reply concisely.", "6.8", 110 },
    };

    std::string sys_prompt = "<|im_start|>system\nYou are a precise technical assistant. Answer directly and concisely using facts from the user's log.<|im_end|>\n<|im_start|>user\n";
    std::string doc = sys_prompt;
    for (int i = 0; i < 140; ++i) {
        if (i == 12) doc += "Initial water heater quote from Bluestone Plumbing was $1,180.\n";
        if (i == 18) doc += "Initial launch window for Orbital Relay 4 was scheduled for May 12.\n";
        if (i == 28) doc += "Original docking bay access port was port 8443.\n";
        if (i == 35) doc += "Initial catalyst concentration was 2.4 molar.\n";
        for (const auto & nd : needles) {
            if (nd.target_para == i) doc += nd.preceding + nd.statement + "\n";
        }
        doc += make_technical_paragraph(i);
    }

    auto doc_toks = tokenize_str(vocab, doc, true);
    const int L = (int) doc_toks.size();
    printf("Haystack: L=%d tokens, 8 hidden needles (4 single-key + 4 superseded updates; all outside last 1024 window)\n", L);

    llama_context_params cp_main = llama_context_default_params();
    cp_main.n_ctx = L + 1024; cp_main.n_batch = 512; cp_main.n_ubatch = 512;
    cp_main.n_threads = 6; cp_main.n_threads_batch = 6;
    cp_main.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context_params cp_scr = llama_context_default_params();
    cp_scr.n_ctx = 1024; cp_scr.n_batch = 512; cp_scr.n_ubatch = 512;
    cp_scr.n_threads = 6; cp_scr.n_threads_batch = 6;
    cp_scr.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context * main_ctx = llama_init_from_model(model, cp_main);
    llama_context * scr_ctx  = llama_init_from_model(model, cp_scr);

    prefill_tokens(main_ctx, doc_toks, 0, 512, false);
    std::vector<uint8_t> full_state(llama_state_seq_get_size(main_ctx, 0));
    llama_state_seq_get_data(main_ctx, full_state.data(), full_state.size(), 0);
    printf("Saved full hybrid state snapshot: %.2f MiB\n", full_state.size() / (1024.0 * 1024.0));

    // Clean Streaming 1024 state (64 anchor + 960 exact window) AND Merged 1024 state (64 + 256 wells + 704 window)
    const int ANCHOR = 64, WELLS = 256, WIN = 704;
    compact_qsa_clean(main_ctx, L, ANCHOR, 0, 960, 0);
    std::vector<uint8_t> strm_state(llama_state_seq_get_size(main_ctx, 0));
    llama_state_seq_get_data(main_ctx, strm_state.data(), strm_state.size(), 0);

    llama_memory_clear(llama_get_memory(main_ctx), true);
    llama_state_seq_set_data(main_ctx, full_state.data(), full_state.size(), 0);
    compact_qsa_clean(main_ctx, L, ANCHOR, WELLS, WIN, 1);
    std::vector<uint8_t> merged_state(llama_state_seq_get_size(main_ctx, 0));
    llama_state_seq_get_data(main_ctx, merged_state.data(), merged_state.size(), 0);
    printf("Saved clean bounded 1024-cell states: %.2f MiB (%.1fx smaller than full %.2f MiB)\n",
           strm_state.size() / (1024.0 * 1024.0), (double) full_state.size() / (double) strm_state.size(),
           full_state.size() / (1024.0 * 1024.0));

    auto check_hit = [](const std::string & ans, const std::string & exp) {
        std::string a = ans, e = exp;
        for (auto & c : a) c = tolower(c);
        for (auto & c : e) c = tolower(c);
        return a.find(e) != std::string::npos;
    };
    auto clean1 = [](std::string s) {
        for (auto & c : s) if (c == '\n' || c == '\r') c = ' ';
        if (s.size() > 26) s = s.substr(0, 26);
        return s;
    };

    int hits[6] = {0, 0, 0, 0, 0, 0};
    double rehyd_ms_sum = 0.0;
    const char * arm_names[6] = {
        "Arm A:  Full Native QSA KV (12.5K cells)",
        "Arm B:  Bounded Streaming-1024 Only (No Recall)",
        "Arm C:  Recall -> Prompt-Text Injection (GDN+QSA see it)",
        "Arm D1: Recall -> Contextual QSA-Only KV Rehyd (Streaming)",
        "Arm D2: Recall -> Isolated   QSA-Only KV Rehyd (Streaming)",
        "Arm D3: Recall -> Contextual QSA-Only KV Rehyd (+256 Wells)"
    };

    for (size_t qi = 0; qi < needles.size(); ++qi) {
        const auto & nd = needles[qi];
        std::string q_str = "\nQuestion: " + nd.question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        auto q_toks = tokenize_str(vocab, q_str, false);

        // Arm A: Full QSA KV
        llama_memory_clear(llama_get_memory(main_ctx), true);
        llama_state_seq_set_data(main_ctx, full_state.data(), full_state.size(), 0);
        prefill_tokens(main_ctx, q_toks, L, 512, true);
        std::string ansA = greedy_generate(main_ctx, vocab, L + (int) q_toks.size(), 48);
        if (check_hit(ansA, nd.expected)) hits[0]++;

        // Arm B: Bounded Streaming Only (No Recall)
        llama_memory_clear(llama_get_memory(main_ctx), true);
        llama_state_seq_set_data(main_ctx, strm_state.data(), strm_state.size(), 0);
        prefill_tokens(main_ctx, q_toks, L, 512, true);
        std::string ansB = greedy_generate(main_ctx, vocab, L + (int) q_toks.size(), 48);
        if (check_hit(ansB, nd.expected)) hits[1]++;

        // Arm C: Prompt-Text Injection
        std::string q_inj = "\nRecalled note: " + nd.statement + "\nQuestion: " + nd.question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        auto q_inj_toks = tokenize_str(vocab, q_inj, false);
        llama_memory_clear(llama_get_memory(main_ctx), true);
        llama_state_seq_set_data(main_ctx, strm_state.data(), strm_state.size(), 0);
        prefill_tokens(main_ctx, q_inj_toks, L, 512, true);
        std::string ansC = greedy_generate(main_ctx, vocab, L + (int) q_inj_toks.size(), 48);
        if (check_hit(ansC, nd.expected)) hits[2]++;

        // Scratch contextual rehydration prefill (shared by D1 and D3)
        auto tr0 = clk::now();
        std::string prefix = sys_prompt + nd.preceding;
        auto pref_toks = tokenize_str(vocab, prefix, true);
        auto stmt_toks = tokenize_str(vocab, nd.statement + "\n", false);
        std::vector<llama_token> all_scr = pref_toks;
        all_scr.insert(all_scr.end(), stmt_toks.begin(), stmt_toks.end());
        llama_memory_clear(llama_get_memory(scr_ctx), true);
        prefill_tokens(scr_ctx, all_scr, 0, 512, false);
        int rlen = std::min((int) stmt_toks.size(), WELLS);

        // Arm D1: Contextual QSA-Only KV Rehydration into Clean Streaming-1024 (spliced at L-128!)
        llama_memory_clear(llama_get_memory(main_ctx), true);
        llama_state_seq_set_data(main_ctx, strm_state.data(), strm_state.size(), 0);
        splice_qsa_kv_by_pos(main_ctx, scr_ctx, (int) pref_toks.size(), rlen, L - 960);
        rehyd_ms_sum += ms_since(tr0);
        prefill_tokens(main_ctx, q_toks, L, 512, true);
        std::string ansD1 = greedy_generate(main_ctx, vocab, L + (int) q_toks.size(), 48);
        if (check_hit(ansD1, nd.expected)) hits[3]++;

        // Arm D3: Contextual QSA-Only KV Rehydration into Merged-1024 (spliced at L-WIN-rlen, next to 256 wells!)
        llama_memory_clear(llama_get_memory(main_ctx), true);
        llama_state_seq_set_data(main_ctx, merged_state.data(), merged_state.size(), 0);
        splice_qsa_kv_by_pos(main_ctx, scr_ctx, (int) pref_toks.size(), rlen, L - WIN - rlen);
        prefill_tokens(main_ctx, q_toks, L, 512, true);
        std::string ansD3 = greedy_generate(main_ctx, vocab, L + (int) q_toks.size(), 48);
        if (check_hit(ansD3, nd.expected)) hits[5]++;

        // Arm D2: Isolated QSA-Only KV Rehydration into Clean Streaming-1024 (NO preceding context!)
        auto iso_toks = tokenize_str(vocab, nd.statement + "\n", true);
        llama_memory_clear(llama_get_memory(scr_ctx), true);
        prefill_tokens(scr_ctx, iso_toks, 0, 512, false);
        llama_memory_clear(llama_get_memory(main_ctx), true);
        llama_state_seq_set_data(main_ctx, strm_state.data(), strm_state.size(), 0);
        int ilen = std::min((int) iso_toks.size(), WELLS);
        splice_qsa_kv_by_pos(main_ctx, scr_ctx, 0, ilen, L - 960);
        prefill_tokens(main_ctx, q_toks, L, 512, true);
        std::string ansD2 = greedy_generate(main_ctx, vocab, L + (int) q_toks.size(), 48);
        if (check_hit(ansD2, nd.expected)) hits[4]++;

        printf("  Q%zu [%s, exp=%-9s] | A:%d B:%d C:%d D1:%d D2:%d D3:%d | D1=\"%s\" | D3=\"%s\"\n",
               qi + 1, nd.category.c_str(), nd.expected.c_str(),
               check_hit(ansA, nd.expected), check_hit(ansB, nd.expected), check_hit(ansC, nd.expected),
               check_hit(ansD1, nd.expected), check_hit(ansD2, nd.expected), check_hit(ansD3, nd.expected),
               clean1(ansD1).c_str(), clean1(ansD3).c_str());
    }

    printf("\n--- E-LC3 Summary (8 needles: 4 single-key + 4 superseded updates; avg rehydration = %.1f ms) ---\n",
           rehyd_ms_sum / needles.size());
    for (int a = 0; a < 6; ++a) {
        printf("  %-60s : %d / %zu (%.1f%%)\n", arm_names[a], hits[a], needles.size(), 100.0 * hits[a] / needles.size());
    }

    llama_free(scr_ctx);
    llama_free(main_ctx);
}

int main(int argc, char ** argv) {
    std::string mode = "all";
    std::string model_path = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
    }
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "Failed to load %s\n", model_path.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (mode == "all" || mode == "elc2") run_elc2(model, vocab);
    if (mode == "all" || mode == "elc3") run_elc3(model, vocab);

    llama_model_free(model);
    return 0;
}
