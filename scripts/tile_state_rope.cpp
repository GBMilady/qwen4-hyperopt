// tile_state_rope.cpp — Multithreaded, streaming, exact-YaRN-RoPE .state tiler for Qwen4 (qwen4exp).
//
// Fixes the frozen seed-position RoPE artifact in byte-copy tiling (tile_state.py) at 0.000 ms/step
// inference overhead by mathematically re-rotating every tiled key to its true global position:
//   - mem_idx pooled K (dim=128, n_rot=64, no Hadamard):
//       k_pool(pos_new) = R_yarn(pos_new) * R_seed(-pos_old) * k_pool(pos_old)   [dims 0..63 only]
//     while leaving unrotated raw indexer keys (and dims 64..127) byte-for-byte untouched.
//   - mem_attn K (2 KV heads x dim=256, n_rot=64, optional Hadamard H_256 when n_rot_k > 0):
//       k_attn(pos_new) = Q( H_n * R_yarn(pos_new) * R_seed(-pos_old) * H_n * dequant(k_attn(pos_old)) )
//     where H_n is the exact self-inverse normalized Sylvester Hadamard from llama-kv-cache.cpp.
//   - mem_attn V: never RoPE'd, streamed byte-for-byte verbatim.
//
// Pre-computes dequant + H_n + R_seed(-pos_old) ONCE on the tiny 4K seed tile per layer, then streams
// 64K-row chunks across all CPU threads (<128 MiB RAM even for a 192 GiB 33.55M state!).

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static constexpr int COMPACT_RAW_RING = 4096;

struct rope_cfg {
    int    n_rot           = 64;
    int    head_dim        = 256;
    int    idx_dim         = 128;
    int    n_ctx_orig      = 1048576;
    float  freq_base       = 10000000.0f;
    float  rope_scale      = 1.0f;
    float  seed_rope_scale = -1.0f; // defaults to rope_scale
    float  ext_factor      = -1.0f; // auto: 1.0 if scale > 1 else 0.0
    float  beta_fast       = 32.0f;
    float  beta_slow       = 1.0f;
    bool   no_rope         = false;
};

static inline float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return (float) n_dims * std::log((float) n_ctx_orig / (n_rot * 2.0f * (float) M_PI)) / (2.0f * std::log(base));
}

static void yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, float dims[2]) {
    float start = std::floor(yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base));
    float end   = std::ceil (yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base));
    dims[0] = std::max(0.0f, start);
    dims[1] = std::min((float) (n_dims - 1), end);
}

static inline float yarn_ramp(float low, float high, int i0) {
    const float y = ((float) (i0 / 2) - low) / std::max(0.001f, high - low);
    return 1.0f - std::min(1.0f, std::max(0.0f, y));
}

struct yarn_freqs {
    int                n_pairs    = 0;
    float              freq_scale = 1.0f;
    float              ext_factor = 0.0f;
    float              mscale     = 1.0f;
    std::vector<float> inv_freq;
    std::vector<float> ramp_mix;
};

static yarn_freqs build_yarn_freqs(int n_rot, int n_ctx_orig, float freq_base, float rope_scale, float ext_factor_in, float beta_fast, float beta_slow) {
    yarn_freqs yf;
    yf.n_pairs    = n_rot / 2;
    yf.freq_scale = 1.0f / rope_scale;
    yf.ext_factor = (ext_factor_in >= 0.0f) ? ext_factor_in : (rope_scale > 1.0f ? 1.0f : 0.0f);
    yf.inv_freq.resize(yf.n_pairs);
    yf.ramp_mix.resize(yf.n_pairs);

    float corr_dims[2] = { 0.0f, 0.0f };
    yarn_corr_dims(n_rot, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims);

    // Match ggml-metal/ggml-cuda exact FP32 powf(freq_base, (-1.0f / n_rot) * (2*k)) so phases align even at 33.55M!
    const float inv_ndims = -1.0f / (float) n_rot;
    for (int k = 0; k < yf.n_pairs; ++k) {
        yf.inv_freq[k] = std::pow(freq_base, inv_ndims * (float) (2 * k));
        yf.ramp_mix[k] = (yf.ext_factor != 0.0f) ? (yarn_ramp(corr_dims[0], corr_dims[1], 2 * k) * yf.ext_factor) : 0.0f;
    }

    yf.mscale = (yf.ext_factor != 0.0f) ? (1.0f + 0.1f * std::log(1.0f / yf.freq_scale)) : 1.0f;
    return yf;
}

static inline float yarn_theta_f32(const yarn_freqs & yf, int64_t pos, int k) {
    const float theta_extrap = (float) pos * yf.inv_freq[k];
    const float theta_interp = yf.freq_scale * theta_extrap;
    if (yf.ext_factor != 0.0f) {
        const float r = yf.ramp_mix[k];
        return theta_interp * (1.0f - r) + theta_extrap * r;
    }
    return theta_interp;
}

// Exact normalized Sylvester Walsh-Hadamard transform matching ggml_gen_hadamard in llama-kv-cache.cpp (self-inverse).
static inline void fwht_norm(float * x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float) n);
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

// Apply IMRoPE / NEOX rotation on pairs (k, k + n_rot/2) for k in [0..n_rot/2-1].
// sign = +1.0f for forward rotation (+pos), -1.0f for inverse (-pos).
static inline void apply_neox_rope(float * x, int n_rot, const yarn_freqs & yf, int64_t pos, float sign, float scale) {
    const int half = n_rot / 2;
    for (int k = 0; k < half; ++k) {
        const float ang = yarn_theta_f32(yf, pos, k) * sign;
        const float c   = std::cos(ang) * scale;
        const float s   = std::sin(ang) * scale;
        const float x0  = x[k];
        const float x1  = x[k + half];
        x[k]        = x0 * c - x1 * s;
        x[k + half] = x0 * s + x1 * c;
    }
}

static void read_exact(FILE * f, void * dst, size_t n) {
    if (n == 0) return;
    if (std::fread(dst, 1, n, f) != n) {
        std::fprintf(stderr, "EOF while reading %zu bytes\n", n);
        std::exit(1);
    }
}

static void write_exact(FILE * f, const void * src, size_t n) {
    if (n == 0) return;
    if (std::fwrite(src, 1, n, f) != n) {
        std::fprintf(stderr, "Write error for %zu bytes\n", n);
        std::exit(1);
    }
}

static void write_tiled_raw(FILE * fout, const uint8_t * keep_buf, size_t keep_rows,
                            const uint8_t * tile_buf, size_t tile_rows, size_t row_bytes, size_t target_rows) {
    write_exact(fout, keep_buf, keep_rows * row_bytes);
    size_t rem = target_rows - keep_rows;
    const size_t tile_bytes = tile_rows * row_bytes;
    const size_t reps = std::max<size_t>(1, (8 * 1024 * 1024) / std::max<size_t>(1, tile_bytes));
    std::vector<uint8_t> chunk(reps * tile_bytes);
    for (size_t r = 0; r < reps; ++r) {
        std::memcpy(chunk.data() + r * tile_bytes, tile_buf, tile_bytes);
    }
    const size_t chunk_rows = reps * tile_rows;
    while (rem >= chunk_rows) {
        write_exact(fout, chunk.data(), chunk.size());
        rem -= chunk_rows;
    }
    while (rem >= tile_rows) {
        write_exact(fout, tile_buf, tile_bytes);
        rem -= tile_rows;
    }
    if (rem > 0) {
        write_exact(fout, tile_buf, rem * row_bytes);
    }
}

struct kv_meta {
    int32_t pos;
    int32_t ex, ey, etok;
};

struct kv_layer_data {
    int32_t              type;
    uint64_t             row_bytes;
    std::vector<uint8_t> data;
};

struct kv_section {
    uint32_t                   n_stream;
    uint32_t                   cell_count;
    std::vector<kv_meta>       meta;
    uint32_t                   v_trans, n_layer, n_rot_k, n_rot_v;
    std::vector<kv_layer_data> k_layers;
    std::vector<kv_layer_data> v_layers;
};

static kv_section parse_kv_section(FILE * fin, bool has_v) {
    kv_section sec{};
    read_exact(fin, &sec.n_stream, 4);
    read_exact(fin, &sec.cell_count, 4);
    assert(sec.n_stream == 1);
    sec.meta.resize(sec.cell_count);
    for (uint32_t i = 0; i < sec.cell_count; ++i) {
        int32_t  pos;
        uint32_t n_seq;
        int32_t  ex, ey, etok;
        read_exact(fin, &pos, 4);
        read_exact(fin, &n_seq, 4);
        read_exact(fin, &ex, 4);
        read_exact(fin, &ey, 4);
        read_exact(fin, &etok, 4);
        std::vector<int32_t> sids(n_seq);
        read_exact(fin, sids.data(), 4 * n_seq);
        sec.meta[i] = { pos, ex, ey, etok };
    }
    read_exact(fin, &sec.v_trans, 4);
    read_exact(fin, &sec.n_layer, 4);
    read_exact(fin, &sec.n_rot_k, 4);
    read_exact(fin, &sec.n_rot_v, 4);
    assert(sec.v_trans == 0);

    sec.k_layers.resize(sec.n_layer);
    for (uint32_t il = 0; il < sec.n_layer; ++il) {
        read_exact(fin, &sec.k_layers[il].type, 4);
        read_exact(fin, &sec.k_layers[il].row_bytes, 8);
        sec.k_layers[il].data.resize((size_t) sec.cell_count * sec.k_layers[il].row_bytes);
        read_exact(fin, sec.k_layers[il].data.data(), sec.k_layers[il].data.size());
    }
    if (has_v) {
        sec.v_layers.resize(sec.n_layer);
        for (uint32_t il = 0; il < sec.n_layer; ++il) {
            read_exact(fin, &sec.v_layers[il].type, 4);
            read_exact(fin, &sec.v_layers[il].row_bytes, 8);
            sec.v_layers[il].data.resize((size_t) sec.cell_count * sec.v_layers[il].row_bytes);
            read_exact(fin, sec.v_layers[il].data.data(), sec.v_layers[il].data.size());
        }
    }
    return sec;
}

static void dequant_vec(enum ggml_type t, const void * src, float * dst, int64_t n) {
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
        return;
    }
    const auto * traits = ggml_get_type_traits(t);
    assert(traits && traits->to_float);
    traits->to_float(src, dst, n);
}

static void quant_vec(enum ggml_type t, const float * src, void * dst, int64_t n) {
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
        return;
    }
    const auto * traits_cpu = ggml_get_type_traits_cpu(t);
    if (traits_cpu && traits_cpu->from_float) {
        traits_cpu->from_float(src, dst, n);
        return;
    }
    const auto * traits = ggml_get_type_traits(t);
    assert(traits && traits->from_float_ref);
    traits->from_float_ref(src, dst, n);
}

static void write_kv_meta(FILE * fout, const kv_section & sec, uint32_t keep_cells, uint32_t target_cells) {
    write_exact(fout, &sec.n_stream, 4);
    write_exact(fout, &target_cells, 4);
    const uint32_t tile_len = sec.cell_count - keep_cells;
    constexpr uint32_t BATCH = 65536;
    std::vector<int32_t> buf(BATCH * 6);
    uint32_t p = 0;
    while (p < target_cells) {
        const uint32_t n = std::min(BATCH, target_cells - p);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t idx = p + i;
            const kv_meta & m  = (idx < keep_cells) ? sec.meta[idx] : sec.meta[keep_cells + ((idx - keep_cells) % tile_len)];
            buf[i * 6 + 0] = (int32_t) idx;
            buf[i * 6 + 1] = 1; // n_seq
            buf[i * 6 + 2] = m.ex;
            buf[i * 6 + 3] = m.ey;
            buf[i * 6 + 4] = m.etok;
            buf[i * 6 + 5] = 0; // seq_id = 0
        }
        write_exact(fout, buf.data(), (size_t) n * 24);
        p += n;
    }
    write_exact(fout, &sec.v_trans, 4);
    write_exact(fout, &sec.n_layer, 4);
    write_exact(fout, &sec.n_rot_k, 4);
    write_exact(fout, &sec.n_rot_v, 4);
}

static void write_attn_section(
        FILE * fout, const kv_section & sec,
        uint32_t keep_cells, uint32_t target_cells,
        const rope_cfg & rcfg, const yarn_freqs & yf_src, const yarn_freqs & yf_dst,
        int n_threads) {
    write_kv_meta(fout, sec, keep_cells, target_cells);

    const uint32_t tile_len = sec.cell_count - keep_cells;
    const float mscale_ratio = yf_dst.mscale / yf_src.mscale;
    const int n_rot_k = (int) sec.n_rot_k;

    for (uint32_t il = 0; il < sec.n_layer; ++il) {
        const auto & kl = sec.k_layers[il];
        const enum ggml_type kt = (enum ggml_type) kl.type;
        const size_t rb = kl.row_bytes;

        write_exact(fout, &kl.type, 4);
        write_exact(fout, &kl.row_bytes, 8);

        if (rcfg.no_rope) {
            write_tiled_raw(fout,
                    kl.data.data(), keep_cells,
                    kl.data.data() + (size_t) keep_cells * rb, tile_len, rb, target_cells);
            continue;
        }

        // Compute number of elements per K row from row_bytes and ggml type
        const int64_t blck   = ggml_blck_size(kt);
        const size_t  tsize  = ggml_type_size(kt);
        assert((rb % tsize) == 0);
        const int n_embd_k = (int) ((rb / tsize) * blck);
        assert((n_embd_k % rcfg.head_dim) == 0);
        const int n_head_kv = n_embd_k / rcfg.head_dim;
        assert(n_rot_k == 0 || (rcfg.head_dim % n_rot_k) == 0);

        // Write keep prefix verbatim (note: assumes seed_rope_scale == rope_scale on keep prefix; if different, also rotate keep!)
        if (std::fabs(rcfg.seed_rope_scale - rcfg.rope_scale) < 1e-6f) {
            write_exact(fout, kl.data.data(), (size_t) keep_cells * rb);
        } else {
            std::vector<uint8_t> keep_out((size_t) keep_cells * rb);
            std::vector<float> tmp(n_embd_k);
            for (uint32_t c = 0; c < keep_cells; ++c) {
                dequant_vec(kt, kl.data.data() + (size_t) c * rb, tmp.data(), n_embd_k);
                for (int h = 0; h < n_head_kv; ++h) {
                    float * hp = tmp.data() + h * rcfg.head_dim;
                    if (n_rot_k > 0) {
                        for (int off = 0; off < rcfg.head_dim; off += n_rot_k) fwht_norm(hp + off, n_rot_k);
                    }
                    apply_neox_rope(hp, rcfg.n_rot, yf_src, sec.meta[c].pos, -1.0, 1.0f);
                    apply_neox_rope(hp, rcfg.n_rot, yf_dst, (int64_t) c,     +1.0, mscale_ratio);
                    if (n_rot_k > 0) {
                        for (int off = 0; off < rcfg.head_dim; off += n_rot_k) fwht_norm(hp + off, n_rot_k);
                    }
                }
                quant_vec(kt, tmp.data(), keep_out.data() + (size_t) c * rb, n_embd_k);
            }
            write_exact(fout, keep_out.data(), keep_out.size());
        }

        // Pre-prepare seed tile in pre-RoPE, pre-Hadamard float32 ONCE!
        std::vector<float> seed_base((size_t) tile_len * n_embd_k);
        for (uint32_t i = 0; i < tile_len; ++i) {
            const uint32_t src_c = keep_cells + i;
            float * dst_f = seed_base.data() + (size_t) i * n_embd_k;
            dequant_vec(kt, kl.data.data() + (size_t) src_c * rb, dst_f, n_embd_k);
            for (int h = 0; h < n_head_kv; ++h) {
                float * hp = dst_f + h * rcfg.head_dim;
                if (n_rot_k > 0) {
                    for (int off = 0; off < rcfg.head_dim; off += n_rot_k) fwht_norm(hp + off, n_rot_k);
                }
                apply_neox_rope(hp, rcfg.n_rot, yf_src, sec.meta[src_c].pos, -1.0, 1.0f);
            }
        }

        // Stream remaining rows in 65536-row parallel chunks
        constexpr uint32_t CHUNK_ROWS = 65536;
        std::vector<uint8_t> out_chunk((size_t) CHUNK_ROWS * rb);

        uint32_t c_start = keep_cells;
        while (c_start < target_cells) {
            const uint32_t c_count = std::min(CHUNK_ROWS, target_cells - c_start);

            auto worker = [&](int tid) {
                const uint32_t per = (c_count + (uint32_t) n_threads - 1) / (uint32_t) n_threads;
                const uint32_t lo  = std::min(c_count, (uint32_t) tid * per);
                const uint32_t hi  = std::min(c_count, lo + per);
                std::vector<float> tmp(n_embd_k);
                for (uint32_t off = lo; off < hi; ++off) {
                    const uint32_t c = c_start + off;
                    const uint32_t src_i = (c - keep_cells) % tile_len;
                    std::memcpy(tmp.data(), seed_base.data() + (size_t) src_i * n_embd_k, (size_t) n_embd_k * sizeof(float));
                    for (int h = 0; h < n_head_kv; ++h) {
                        float * hp = tmp.data() + h * rcfg.head_dim;
                        apply_neox_rope(hp, rcfg.n_rot, yf_dst, (int64_t) c, +1.0, mscale_ratio);
                        if (n_rot_k > 0) {
                            for (int b = 0; b < rcfg.head_dim; b += n_rot_k) fwht_norm(hp + b, n_rot_k);
                        }
                    }
                    quant_vec(kt, tmp.data(), out_chunk.data() + (size_t) off * rb, n_embd_k);
                }
            };

            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
            for (auto & th : pool) th.join();

            write_exact(fout, out_chunk.data(), (size_t) c_count * rb);
            c_start += c_count;
        }
    }

    // V layers are never RoPE'd -> verbatim streaming copy
    for (uint32_t il = 0; il < sec.n_layer; ++il) {
        const auto & vl = sec.v_layers[il];
        write_exact(fout, &vl.type, 4);
        write_exact(fout, &vl.row_bytes, 8);
        write_tiled_raw(fout,
                vl.data.data(), keep_cells,
                vl.data.data() + (size_t) keep_cells * vl.row_bytes, tile_len, vl.row_bytes, target_cells);
    }
}

static void write_idx_section(
        FILE * fout, const kv_section & sec,
        uint32_t keep_cells, uint32_t target_cells, bool compact_idx,
        const rope_cfg & rcfg, const yarn_freqs & yf_src, const yarn_freqs & yf_dst,
        int n_threads) {
    write_kv_meta(fout, sec, keep_cells, target_cells);

    const uint32_t n_src     = sec.cell_count;
    const uint32_t tile_len  = n_src - keep_cells;
    assert((keep_cells % 4) == 0 && (target_cells % 4) == 0 && (tile_len % 4) == 0);
    const uint32_t keep_pools   = keep_cells / 4;
    const uint32_t target_pools = target_cells / 4;
    const uint32_t tile_pools   = tile_len / 4;
    const float mscale_ratio = yf_dst.mscale / yf_src.mscale;

    for (uint32_t il = 0; il < sec.n_layer; ++il) {
        const auto & kl = sec.k_layers[il];
        const enum ggml_type kt = (enum ggml_type) kl.type;
        const size_t k_row    = kl.row_bytes;
        assert((k_row % 2) == 0);
        const size_t half_row = k_row / 2;

        const int64_t blck  = ggml_blck_size(kt);
        const size_t  tsize = ggml_type_size(kt);
        assert((half_row % tsize) == 0);
        const int idx_dim = (int) ((half_row / tsize) * blck);
        assert(idx_dim == rcfg.idx_dim && (rcfg.n_rot % blck) == 0);
        const size_t rot_bytes = (size_t) (rcfg.n_rot / blck) * tsize;
        const size_t tail_bytes = half_row - rot_bytes;

        if (compact_idx) {
            write_exact(fout, &kl.type, 4);
            const uint64_t hr64 = (uint64_t) half_row;
            write_exact(fout, &hr64, 8);

            // Extract seed pooled rows (second half of every c % 4 == 3)
            std::vector<uint8_t> keep_buf((size_t) keep_pools * half_row);
            for (uint32_t b = 0; b < keep_pools; ++b) {
                const size_t off = (size_t) (b * 4 + 3) * k_row + half_row;
                std::memcpy(keep_buf.data() + (size_t) b * half_row, kl.data.data() + off, half_row);
            }
            std::vector<uint8_t> tile_buf((size_t) tile_pools * half_row);
            for (uint32_t i = 0; i < tile_pools; ++i) {
                const uint32_t b = keep_pools + i;
                const size_t off = (size_t) (b * 4 + 3) * k_row + half_row;
                std::memcpy(tile_buf.data() + (size_t) i * half_row, kl.data.data() + off, half_row);
            }

            if (rcfg.no_rope) {
                write_tiled_raw(fout, keep_buf.data(), keep_pools, tile_buf.data(), tile_pools, half_row, target_pools);
            } else {
                // Keep pools: verbatim if same rope_scale, else re-rotate
                if (std::fabs(rcfg.seed_rope_scale - rcfg.rope_scale) < 1e-6f) {
                    write_exact(fout, keep_buf.data(), keep_buf.size());
                } else {
                    std::vector<float> tmp(rcfg.n_rot);
                    for (uint32_t b = 0; b < keep_pools; ++b) {
                        uint8_t * row_p = keep_buf.data() + (size_t) b * half_row;
                        dequant_vec(kt, row_p, tmp.data(), rcfg.n_rot);
                        apply_neox_rope(tmp.data(), rcfg.n_rot, yf_src, sec.meta[b * 4].pos, -1.0, 1.0f);
                        apply_neox_rope(tmp.data(), rcfg.n_rot, yf_dst, (int64_t) (b * 4),   +1.0, mscale_ratio);
                        quant_vec(kt, tmp.data(), row_p, rcfg.n_rot);
                    }
                    write_exact(fout, keep_buf.data(), keep_buf.size());
                }

                // Pre-prepare seed tile pooled keys (dims 0..n_rot-1 ONLY! dims n_rot..idx_dim-1 stay raw bytes!)
                std::vector<float> seed_rot_base((size_t) tile_pools * rcfg.n_rot);
                for (uint32_t i = 0; i < tile_pools; ++i) {
                    const uint32_t src_b = keep_pools + i;
                    float * dst_f = seed_rot_base.data() + (size_t) i * rcfg.n_rot;
                    dequant_vec(kt, tile_buf.data() + (size_t) i * half_row, dst_f, rcfg.n_rot);
                    // Pooled key was rotated to its FIRST member's position (src_b * 4)
                    apply_neox_rope(dst_f, rcfg.n_rot, yf_src, sec.meta[src_b * 4].pos, -1.0, 1.0f);
                }

                constexpr uint32_t CHUNK_POOLS = 65536;
                std::vector<uint8_t> out_chunk((size_t) CHUNK_POOLS * half_row);

                uint32_t b_start = keep_pools;
                while (b_start < target_pools) {
                    const uint32_t b_count = std::min(CHUNK_POOLS, target_pools - b_start);

                    auto worker = [&](int tid) {
                        const uint32_t per = (b_count + (uint32_t) n_threads - 1) / (uint32_t) n_threads;
                        const uint32_t lo  = std::min(b_count, (uint32_t) tid * per);
                        const uint32_t hi  = std::min(b_count, lo + per);
                        std::vector<float> tmp(rcfg.n_rot);
                        for (uint32_t off = lo; off < hi; ++off) {
                            const uint32_t b     = b_start + off;
                            const uint32_t src_i = (b - keep_pools) % tile_pools;
                            uint8_t * dst_row = out_chunk.data() + (size_t) off * half_row;
                            std::memcpy(tmp.data(), seed_rot_base.data() + (size_t) src_i * rcfg.n_rot, (size_t) rcfg.n_rot * sizeof(float));
                            apply_neox_rope(tmp.data(), rcfg.n_rot, yf_dst, (int64_t) b * 4, +1.0, mscale_ratio);
                            quant_vec(kt, tmp.data(), dst_row, rcfg.n_rot);
                            if (tail_bytes > 0) {
                                std::memcpy(dst_row + rot_bytes, tile_buf.data() + (size_t) src_i * half_row + rot_bytes, tail_bytes);
                            }
                        }
                    };

                    std::vector<std::thread> pool;
                    pool.reserve(n_threads);
                    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
                    for (auto & th : pool) th.join();

                    write_exact(fout, out_chunk.data(), (size_t) b_count * half_row);
                    b_start += b_count;
                }
            }

            // Trailing COMPACT_RAW_RING raw rows are PRE-ROPE -> copy byte-for-byte verbatim!
            std::vector<uint8_t> raw_ring((size_t) COMPACT_RAW_RING * half_row, 0);
            const uint32_t start_c = (target_cells > COMPACT_RAW_RING) ? (target_cells - COMPACT_RAW_RING) : 0;
            for (uint32_t c = start_c; c < target_cells; ++c) {
                const uint32_t src_c = (c < keep_cells) ? c : (keep_cells + ((c - keep_cells) % tile_len));
                std::memcpy(
                    raw_ring.data() + (size_t) (c & (COMPACT_RAW_RING - 1)) * half_row,
                    kl.data.data()  + (size_t) src_c * k_row,
                    half_row);
            }
            write_exact(fout, raw_ring.data(), raw_ring.size());
        } else {
            write_exact(fout, &kl.type, 4);
            write_exact(fout, &kl.row_bytes, 8);
            if (rcfg.no_rope) {
                write_tiled_raw(fout,
                        kl.data.data(), keep_cells,
                        kl.data.data() + (size_t) keep_cells * k_row, tile_len, k_row, target_cells);
            } else {
                // Keep prefix
                if (std::fabs(rcfg.seed_rope_scale - rcfg.rope_scale) < 1e-6f) {
                    write_exact(fout, kl.data.data(), (size_t) keep_cells * k_row);
                } else {
                    std::vector<uint8_t> keep_out(kl.data.begin(), kl.data.begin() + (size_t) keep_cells * k_row);
                    std::vector<float> tmp(rcfg.n_rot);
                    for (uint32_t b = 0; b < keep_pools; ++b) {
                        uint8_t * p_ptr = keep_out.data() + (size_t) (b * 4 + 3) * k_row + half_row;
                        dequant_vec(kt, p_ptr, tmp.data(), rcfg.n_rot);
                        apply_neox_rope(tmp.data(), rcfg.n_rot, yf_src, sec.meta[b * 4].pos, -1.0, 1.0f);
                        apply_neox_rope(tmp.data(), rcfg.n_rot, yf_dst, (int64_t) (b * 4),   +1.0, mscale_ratio);
                        quant_vec(kt, tmp.data(), p_ptr, rcfg.n_rot);
                    }
                    write_exact(fout, keep_out.data(), keep_out.size());
                }

                // Pre-prepare seed tile pooled keys (c % 4 == 3 second half)
                std::vector<float> seed_rot_base((size_t) tile_pools * rcfg.n_rot);
                for (uint32_t i = 0; i < tile_pools; ++i) {
                    const uint32_t src_b = keep_pools + i;
                    const uint8_t * p_ptr = kl.data.data() + (size_t) (src_b * 4 + 3) * k_row + half_row;
                    float * dst_f = seed_rot_base.data() + (size_t) i * rcfg.n_rot;
                    dequant_vec(kt, p_ptr, dst_f, rcfg.n_rot);
                    apply_neox_rope(dst_f, rcfg.n_rot, yf_src, sec.meta[src_b * 4].pos, -1.0, 1.0f);
                }

                constexpr uint32_t CHUNK_ROWS = 65536; // multiple of 4
                std::vector<uint8_t> out_chunk((size_t) CHUNK_ROWS * k_row);

                uint32_t c_start = keep_cells;
                while (c_start < target_cells) {
                    const uint32_t c_count = std::min(CHUNK_ROWS, target_cells - c_start);

                    auto worker = [&](int tid) {
                        const uint32_t per = (c_count + (uint32_t) n_threads - 1) / (uint32_t) n_threads;
                        const uint32_t lo  = std::min(c_count, (uint32_t) tid * per);
                        const uint32_t hi  = std::min(c_count, lo + per);
                        std::vector<float> tmp(rcfg.n_rot);
                        for (uint32_t off = lo; off < hi; ++off) {
                            const uint32_t c     = c_start + off;
                            const uint32_t src_c = keep_cells + ((c - keep_cells) % tile_len);
                            uint8_t * dst_row = out_chunk.data() + (size_t) off * k_row;
                            std::memcpy(dst_row, kl.data.data() + (size_t) src_c * k_row, k_row);
                            if ((c & 3u) == 3u) {
                                const uint32_t b     = c / 4;
                                const uint32_t src_i = (b - keep_pools) % tile_pools;
                                std::memcpy(tmp.data(), seed_rot_base.data() + (size_t) src_i * rcfg.n_rot, (size_t) rcfg.n_rot * sizeof(float));
                                apply_neox_rope(tmp.data(), rcfg.n_rot, yf_dst, (int64_t) b * 4, +1.0, mscale_ratio);
                                quant_vec(kt, tmp.data(), dst_row + half_row, rcfg.n_rot);
                            }
                        }
                    };

                    std::vector<std::thread> pool;
                    pool.reserve(n_threads);
                    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
                    for (auto & th : pool) th.join();

                    write_exact(fout, out_chunk.data(), (size_t) c_count * k_row);
                    c_start += c_count;
                }
            }
        }
    }
}

int main(int argc, char ** argv) {
    std::string inp_path, out_path;
    uint32_t target = 0;
    uint32_t keep   = 512;
    bool compact_idx = false;
    rope_cfg rcfg{};
    int n_threads = (int) std::max(1u, std::thread::hardware_concurrency());

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_arg = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(1); }
            return argv[++i];
        };
        if      (a == "--in")              inp_path = need_arg("--in");
        else if (a == "--out")             out_path = need_arg("--out");
        else if (a == "--target")          target = (uint32_t) std::stoul(need_arg("--target"));
        else if (a == "--keep")            keep   = (uint32_t) std::stoul(need_arg("--keep"));
        else if (a == "--compact-idx")     compact_idx = true;
        else if (a == "--rope-scale")      rcfg.rope_scale = std::stof(need_arg("--rope-scale"));
        else if (a == "--seed-rope-scale") rcfg.seed_rope_scale = std::stof(need_arg("--seed-rope-scale"));
        else if (a == "--yarn-orig-ctx")   rcfg.n_ctx_orig = std::stoi(need_arg("--yarn-orig-ctx"));
        else if (a == "--freq-base")       rcfg.freq_base = std::stof(need_arg("--freq-base"));
        else if (a == "--n-rot")           rcfg.n_rot = std::stoi(need_arg("--n-rot"));
        else if (a == "--head-dim")        rcfg.head_dim = std::stoi(need_arg("--head-dim"));
        else if (a == "--no-rope")         rcfg.no_rope = true;
        else if (a == "--threads")         n_threads = std::max(1, std::stoi(need_arg("--threads")));
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (inp_path.empty() || out_path.empty() || target == 0 || (target % 4) != 0 || (keep % 4) != 0) {
        std::fprintf(stderr,
            "Usage: %s --in <seed.state> --out <out.state> --target <N> [--keep 512] [--compact-idx]\n"
            "          [--rope-scale 1.0] [--seed-rope-scale <same>] [--yarn-orig-ctx 1048576]\n"
            "          [--freq-base 10000000] [--n-rot 64] [--no-rope] [--threads N]\n", argv[0]);
        return 1;
    }
    if (rcfg.seed_rope_scale <= 0.0f) {
        rcfg.seed_rope_scale = rcfg.rope_scale;
    }

    FILE * fin = std::fopen(inp_path.c_str(), "rb");
    if (!fin) { std::perror("fopen input"); return 1; }
    std::fseek(fin, 0, SEEK_END);
    const size_t file_size = (size_t) std::ftell(fin);
    std::fseek(fin, 0, SEEK_SET);

    uint32_t magic, version, n_tokens;
    read_exact(fin, &magic, 4);
    read_exact(fin, &version, 4);
    read_exact(fin, &n_tokens, 4);

    std::vector<uint8_t> tokens((size_t) n_tokens * 4);
    read_exact(fin, tokens.data(), tokens.size());

    kv_section attn = parse_kv_section(fin, true);

    // Parse mem_recr up to mem_idx marker (n_stream=1, n_tokens, pos=0, n_seq=1)
    const size_t recr_start = (size_t) std::ftell(fin);
    uint32_t recr_cells = 0;
    read_exact(fin, &recr_cells, 4);
    assert(recr_cells == 1);
    std::vector<uint8_t> rest(file_size - recr_start - 4);
    read_exact(fin, rest.data(), rest.size());

    uint32_t marker[4] = { 1u, n_tokens, 0u, 1u };
    const uint8_t * mptr = (const uint8_t *) marker;
    size_t idx_rel = std::string::npos;
    for (size_t i = 0; i + 16 <= rest.size(); ++i) {
        if (std::memcmp(rest.data() + i, mptr, 16) == 0) {
            idx_rel = i;
            break;
        }
    }
    if (idx_rel == std::string::npos) {
        std::fprintf(stderr, "Could not locate mem_idx marker after mem_recr\n");
        return 1;
    }
    const size_t recr_len = 4 + idx_rel;
    std::vector<uint8_t> recr_raw(recr_len);
    std::fseek(fin, (long) recr_start, SEEK_SET);
    read_exact(fin, recr_raw.data(), recr_len);

    kv_section idx = parse_kv_section(fin, false);
    const size_t pos_end = (size_t) std::ftell(fin);
    std::fclose(fin);
    assert(pos_end == file_size);
    assert(attn.cell_count == n_tokens && idx.cell_count == n_tokens);
    assert(keep < n_tokens && target > keep);

    const int32_t new_recr_pos = (int32_t) (target - 1);
    std::memcpy(recr_raw.data() + 4, &new_recr_pos, 4);

    const yarn_freqs yf_src = build_yarn_freqs(rcfg.n_rot, rcfg.n_ctx_orig, rcfg.freq_base, rcfg.seed_rope_scale, rcfg.ext_factor, rcfg.beta_fast, rcfg.beta_slow);
    const yarn_freqs yf_dst = build_yarn_freqs(rcfg.n_rot, rcfg.n_ctx_orig, rcfg.freq_base, rcfg.rope_scale,      rcfg.ext_factor, rcfg.beta_fast, rcfg.beta_slow);

    std::printf("tile_state_rope: seed=%u -> target=%u (keep=%u, compact_idx=%d, rope=%s, scale=%.2f->%.2f, n_rot_k=%u, threads=%d)\n",
            n_tokens, target, keep, (int) compact_idx, rcfg.no_rope ? "OFF(byte-copy)" : "EXACT-YARN",
            rcfg.seed_rope_scale, rcfg.rope_scale, attn.n_rot_k, n_threads);

    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) { std::perror("fopen output"); return 1; }

    write_exact(fout, &magic, 4);
    write_exact(fout, &version, 4);
    write_exact(fout, &target, 4);
    write_tiled_raw(fout, tokens.data(), keep, tokens.data() + (size_t) keep * 4, n_tokens - keep, 4, target);

    write_attn_section(fout, attn, keep, target, rcfg, yf_src, yf_dst, n_threads);
    write_exact(fout, recr_raw.data(), recr_raw.size());
    write_idx_section(fout, idx, keep, target, compact_idx, rcfg, yf_src, yf_dst, n_threads);

    std::fflush(fout);
    const size_t out_bytes = (size_t) std::ftell(fout);
    std::fclose(fout);

    std::printf("Wrote %s: target=%u tokens (%.2f GiB)\n", out_path.c_str(), target, (double) out_bytes / (1024.0 * 1024.0 * 1024.0));
    return 0;
}
