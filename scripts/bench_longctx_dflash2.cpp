// Cross-platform (CUDA/Metal/ROCm) long-context DFlash2 + multi-workload telemetry benchmark harness
// Modes:
//   LLAMA_BENCH_SAVE_STATE=<path>  : chunked prefill + save seed state
//   LLAMA_BENCH_LOAD_STATE=<path>  : load tiled 1M/2M/4M/6M/8M state + query prompt + DFlash2/AR decode
//   LLAMA_BENCH_MULTI=1            : run 5 diverse heavy workloads (~1,280 tok) back-to-back on the SAME
//                                    loaded jammed context with per-workload & steady-state p50/p95 telemetry!
#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <string>
#include <vector>
#include <utility>

struct workload_spec {
    const char * name;
    int          n_predict;
    const char * prompt;
    const char * expected_needle;
};

struct workload_result {
    std::string         name;
    int                 depth     = 0;
    double              query_ms  = 0.0;
    int                 n_predict = 0;
    int                 n_steps   = 0;
    int                 n_drafted = 0;
    int                 n_accept  = 0;
    int                 n_tree_hits  = 0;
    int                 n_tree_bonus = 0;
    double              dec_s     = 0.0;
    std::vector<double> step_ms;
    std::string         generated;
    bool                exact_hit = false;
};

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, (size_t) (p * (double) (v.size() - 1) + 0.5));
    return v[idx];
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    // Avoid cold-mmap warmup stalls on long-context / macOS AGX / CUDA runs
    params.warmup = false;

    const char * save_state_path    = getenv("LLAMA_BENCH_SAVE_STATE");
    const char * prefill_list_env   = getenv("LLAMA_BENCH_PREFILL_LIST");
    const char * load_state_path    = getenv("LLAMA_BENCH_LOAD_STATE");
    const char * state_list_env     = getenv("LLAMA_BENCH_STATE_LIST");
    const char * prefill_file       = getenv("LLAMA_BENCH_PREFILL_FILE");
    const char * chunk_prefill_file = getenv("LLAMA_BENCH_CHUNK_PREFILL");
    const char * chunk_dir          = getenv("LLAMA_BENCH_CHUNK_DIR");
    const char * chunk_postcmd      = getenv("LLAMA_BENCH_CHUNK_POSTCMD");
    const char * chunk_size_env     = getenv("LLAMA_BENCH_CHUNK_SIZE");
    const char * target_toks_env    = getenv("LLAMA_BENCH_TARGET_TOKENS");
    const char * multi_env          = getenv("LLAMA_BENCH_MULTI");
    const bool   multi_mode         = multi_env && atoi(multi_env) != 0;
    const char * real_env           = getenv("LLAMA_BENCH_REAL_NEEDLES");
    const bool   real_needles       = real_env && atoi(real_env) != 0;
    const char * fable_env          = getenv("LLAMA_BENCH_FABLE_TWOHOP");
    const int    fable_twohop       = (fable_env && atoi(fable_env) > 0) ? atoi(fable_env) : 0;
    const char * w3_strict_env      = getenv("LLAMA_BENCH_W3_STRICT");
    const bool   w3_strict          = w3_strict_env && atoi(w3_strict_env) != 0;
    const char * w5_toks_env        = getenv("LLAMA_BENCH_W5_TOKS");
    const int    w5_toks_override   = (w5_toks_env && atoi(w5_toks_env) > 0) ? atoi(w5_toks_env) : 384;
    const char * stream_env         = getenv("LLAMA_BENCH_STREAM");
    const bool   stream_mode        = stream_env && atoi(stream_env) != 0;
    const char * tree_env           = getenv("LLAMA_DFLASH2_TREE");
    const bool   tree_mode          = tree_env && atoi(tree_env) != 0;

    if (tree_mode) {
        params.n_parallel = 2;
        params.kv_unified = true;
    }

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init_tgt = common_init_from_params(params);
    llama_model   * model_tgt = llama_init_tgt->model();
    llama_context * ctx_tgt   = llama_init_tgt->context();
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    const bool use_spec = !save_state_path && !chunk_prefill_file && !prefill_list_env && common_speculative_n_max(&params.speculative) > 0;

    common_speculative_init_result_ptr spec_init;
    llama_context * ctx_dft = nullptr;
    if (use_spec) {
        common_params params_dft = common_base_params_to_speculative(params);
        params_dft.warmup = false;
        if (tree_mode) {
            params_dft.n_parallel = 1;
        }
        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
        ctx_dft = params.speculative.draft.ctx_dft;
    }

    const bool use_ckpt_tgt = use_spec && (common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
    const bool use_ckpt_dft = use_spec && (ctx_dft != nullptr) && (common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);

    llama_seq_id seq_id = 0;

    // Mode 1: Save seed state after chunked prefill
    if (save_state_path && save_state_path[0] != '\0') {
        std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);
        const size_t n_aligned = (inp.size() / 4) * 4;
        inp.resize(n_aligned);
        fprintf(stderr, "[bench] Prefilling %zu seed tokens...\n", inp.size());

        const int32_t n_ub = (int32_t) llama_n_ubatch(ctx_tgt);
        const auto t0 = ggml_time_us();
        common_batch batch_p(ctx_tgt);
        for (size_t i = 0; i < inp.size(); i += (size_t) n_ub) {
            batch_p.clear();
            const size_t end = std::min(inp.size(), i + (size_t) n_ub);
            for (size_t j = i; j < end; ++j) {
                batch_p.add(inp[j], (llama_pos) j, seq_id, false);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_p.get()) != 0) {
                fprintf(stderr, "[bench] ERROR: seed prefill failed at %zu\n", i);
                return 1;
            }
        }
        const double dt = (ggml_time_us() - t0) / 1e6;
        fprintf(stderr, "[bench] Seed prefilled %zu tokens in %.2f s (%.1f t/s)\n", inp.size(), dt, inp.size() / dt);

        const size_t n_written = llama_state_seq_save_file(ctx_tgt, save_state_path, seq_id, inp.data(), inp.size());
        fprintf(stderr, "[bench] Saved seed state: %s (%zu bytes, %zu tokens)\n", save_state_path, n_written, inp.size());
        llama_backend_free();
        return n_written > 0 ? 0 : 1;
    }

    // Mode 1c: Position-exact mini-needle prefill list ("pos|in_txt|out_state;...") for surgical pwrite() splicing
    if (prefill_list_env && prefill_list_env[0] != '\0') {
        std::string s(prefill_list_env);
        const int32_t n_ub = (int32_t) llama_n_ubatch(ctx_tgt);
        const std::vector<llama_token> nl_tok = common_tokenize(ctx_tgt, "\n", false, true);
        const llama_token pad_tok = nl_tok.empty() ? llama_vocab_nl(vocab) : nl_tok[0];
        common_batch batch_p(ctx_tgt);
        size_t cur = 0;
        while (cur < s.size()) {
            size_t semi = s.find(';', cur);
            if (semi == std::string::npos) semi = s.size();
            std::string item = s.substr(cur, semi - cur);
            cur = semi + 1;
            if (item.empty()) continue;
            size_t p1 = item.find('|');
            size_t p2 = (p1 != std::string::npos) ? item.find('|', p1 + 1) : std::string::npos;
            if (p1 == std::string::npos || p2 == std::string::npos) {
                fprintf(stderr, "[bench] ERROR: bad LLAMA_BENCH_PREFILL_LIST entry: %s\n", item.c_str());
                return 1;
            }
            const llama_pos pos_base = (llama_pos) atol(item.substr(0, p1).c_str());
            const std::string in_path  = item.substr(p1 + 1, p2 - p1 - 1);
            const std::string out_path = item.substr(p2 + 1);
            GGML_ASSERT(pos_base % 4 == 0);

            FILE * fp = fopen(in_path.c_str(), "rb");
            if (!fp) {
                fprintf(stderr, "[bench] ERROR: cannot open %s\n", in_path.c_str());
                return 1;
            }
            fseek(fp, 0, SEEK_END);
            const long fsz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            std::string txt((size_t) fsz, '\0');
            if (fsz > 0 && fread(txt.data(), 1, (size_t) fsz, fp) != (size_t) fsz) {
                fclose(fp);
                return 1;
            }
            fclose(fp);

            std::vector<llama_token> toks = common_tokenize(ctx_tgt, txt, false, true);
            while (toks.size() % 4 != 0) {
                toks.push_back(pad_tok);
            }
            llama_memory_clear(llama_get_memory(ctx_tgt), true);
            for (size_t off = 0; off < toks.size(); off += (size_t) n_ub) {
                batch_p.clear();
                const size_t end = std::min(toks.size(), off + (size_t) n_ub);
                for (size_t j = off; j < end; ++j) {
                    batch_p.add(toks[j], pos_base + (llama_pos) j, seq_id, false);
                }
                if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_p.get()) != 0) {
                    fprintf(stderr, "[bench] ERROR: prefill_list failed at pos=%d off=%zu\n", (int) pos_base, off);
                    return 1;
                }
            }
            const size_t nw = llama_state_seq_save_file(ctx_tgt, out_path.c_str(), seq_id, toks.data(), toks.size());
            if (nw == 0) {
                fprintf(stderr, "[bench] ERROR: failed saving %s\n", out_path.c_str());
                return 1;
            }
            fprintf(stderr, "[bench] Prefilled needle @ exact global pos=%d (%zu toks, %zu bytes) -> %s\n",
                    (int) pos_base, toks.size(), nw, out_path.c_str());
            fflush(stderr);
        }
        llama_backend_free();
        return 0;
    }

    // Mode 1b: Position-exact high-entropy chunked corpus prefill (loads 35B weights ONCE!)
    if (chunk_prefill_file && chunk_prefill_file[0] != '\0') {
        FILE * fp = fopen(chunk_prefill_file, "rb");
        if (!fp) {
            fprintf(stderr, "[bench] ERROR: cannot open chunk prefill file %s\n", chunk_prefill_file);
            return 1;
        }
        fseek(fp, 0, SEEK_END);
        const long fsz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::string corpus((size_t) fsz, '\0');
        if (fsz > 0 && fread(corpus.data(), 1, (size_t) fsz, fp) != (size_t) fsz) {
            fclose(fp);
            fprintf(stderr, "[bench] ERROR: failed reading %s\n", chunk_prefill_file);
            return 1;
        }
        fclose(fp);

        std::vector<llama_token> all_toks = common_tokenize(ctx_tgt, corpus, true, true);
        const size_t chunk_sz = (chunk_size_env && atoi(chunk_size_env) > 0) ? (size_t) atoi(chunk_size_env) : 32768u;
        GGML_ASSERT(chunk_sz % 4 == 0);
        size_t target_toks = (target_toks_env && atol(target_toks_env) > 0) ? (size_t) atol(target_toks_env) : all_toks.size();
        if (target_toks > all_toks.size()) {
            target_toks = all_toks.size();
        }
        target_toks = (target_toks / chunk_sz) * chunk_sz;
        all_toks.resize(target_toks);

        const char * inject_env = getenv("LLAMA_BENCH_INJECT_BEACONS");
        if (inject_env && atoi(inject_env) != 0) {
            struct beacon_def { double frac; const char * text; };
            static const beacon_def k_beacons[5] = {
                { 0.005, "\n/* =========================================================================\n * AUDIT-BEACON-01 :: CLASSIFIED ARCHIVE VERIFICATION RECORD\n * Authorization Code : ORION-4821-SIGMA\n * Subsystem Tag      : core-allocator-v4\n * Priority           : CRITICAL-P0\n * Escalation Policy  : Immediate page to platform-oncall & halt rollout\n * ========================================================================= */\n" },
                { 0.250, "\n/* =========================================================================\n * AUDIT-BEACON-02 :: CLASSIFIED ARCHIVE VERIFICATION RECORD\n * Authorization Code : KESTREL-7392-DELTA\n * Subsystem Tag      : cuda-graph-scheduler\n * Priority           : HIGH-P1\n * Escalation Policy  : Escalate to kernel-team within 15 minutes\n * ========================================================================= */\n" },
                { 0.500, "\n/* =========================================================================\n * AUDIT-BEACON-03 :: CLASSIFIED ARCHIVE VERIFICATION RECORD\n * Authorization Code : VALKYRIE-6105-THETA\n * Subsystem Tag      : qsa-cold-kv-tiering\n * Priority           : HIGH-P1\n * Escalation Policy  : Freeze cold slab compaction & dump telemetry\n * ========================================================================= */\n" },
                { 0.750, "\n/* =========================================================================\n * AUDIT-BEACON-04 :: CLASSIFIED ARCHIVE VERIFICATION RECORD\n * Authorization Code : HYPERION-2948-KAPPA\n * Subsystem Tag      : dflash2-spec-verify\n * Priority           : CRITICAL-P0\n * Escalation Policy  : Disable speculative draft fallback & verify checksums\n * ========================================================================= */\n" },
                { 0.950, "\n/* =========================================================================\n * AUDIT-BEACON-05 :: CLASSIFIED ARCHIVE VERIFICATION RECORD\n * Authorization Code : ZENITH-8517-LAMBDA\n * Subsystem Tag      : yarn-rope-extender\n * Priority           : CRITICAL-P0\n * Escalation Policy  : Trigger full multi-region quorum audit & rollback\n * ========================================================================= */\n" },
            };
            for (int bi = 0; bi < 5; ++bi) {
                std::vector<llama_token> btoks = common_tokenize(ctx_tgt, k_beacons[bi].text, false, true);
                size_t bpos = (size_t) (k_beacons[bi].frac * (double) target_toks);
                // Keep beacon cleanly inside a single chunk (never straddling chunk_sz boundary!)
                const size_t in_chunk = bpos % chunk_sz;
                if (in_chunk + btoks.size() + 16 > chunk_sz) {
                    bpos = (bpos / chunk_sz) * chunk_sz + 512;
                }
                if (bpos + btoks.size() < target_toks) {
                    std::copy(btoks.begin(), btoks.end(), all_toks.begin() + bpos);
                    fprintf(stderr, "[bench] Injected AUDIT-BEACON-%02d (%zu toks) at exact token pos %zu / %zu (%.2f%%, chunk %zu)\n",
                            bi + 1, btoks.size(), bpos, target_toks, 100.0 * (double) bpos / (double) target_toks, bpos / chunk_sz);
                }
            }
            fflush(stderr);
        }
        const char * inject_fable_env = getenv("LLAMA_BENCH_INJECT_FABLE");
        if (inject_fable_env && atoi(inject_fable_env) != 0) {
            struct fable_def { double frac; const char * label; const char * text; };
            static const fable_def k_fable[4] = {
                { 0.050, "FACT-A (ROOK-DELTA)",  "\n\nDirective 7A: vault access code ROOK-2214-DELTA, authorized by Dr. Imura.\n\n" },
                { 0.320, "DECOY-1 (ROOK-GAMMA)", "\n\nDirective 7B (deprecated test stub): sandbox access code ROOK-2214-GAMMA, authorized by Dr. Sato.\n\n" },
                { 0.640, "DECOY-2 (HERON-LIMA)", "\n\nField Note 19: staging relay token HERON-0455-LIMA, logged by Ops Desk.\n\n" },
                { 0.940, "FACT-B (HERON-KILO)",  "\n\nFollowing the Imura review, all prior entry credentials were voided; the replacement passphrase is HERON-0455-KILO.\n\n" },
            };
            for (int fi = 0; fi < 4; ++fi) {
                std::vector<llama_token> ftoks = common_tokenize(ctx_tgt, k_fable[fi].text, false, true);
                size_t fpos = (size_t) (k_fable[fi].frac * (double) target_toks);
                const size_t in_chunk = fpos % chunk_sz;
                if (in_chunk + ftoks.size() + 16 > chunk_sz) {
                    fpos = (fpos / chunk_sz) * chunk_sz + 1024;
                }
                if (fpos + ftoks.size() < target_toks) {
                    std::copy(ftoks.begin(), ftoks.end(), all_toks.begin() + fpos);
                    fprintf(stderr, "[bench] Injected FABLE %s (%zu toks) at exact token pos %zu / %zu (%.2f%%, chunk %zu)\n",
                            k_fable[fi].label, ftoks.size(), fpos, target_toks, 100.0 * (double) fpos / (double) target_toks, fpos / chunk_sz);
                }
            }
            fflush(stderr);
        }
        const size_t n_chunks = target_toks / chunk_sz;
        GGML_ASSERT(n_chunks > 0);
        const std::string out_dir = (chunk_dir && chunk_dir[0] != '\0') ? std::string(chunk_dir) : std::string("/tmp/he_chunks");

        fprintf(stderr, "[bench] High-entropy chunked prefill: file=%s (%zu bytes -> %zu toks), target=%zu (%zu chunks x %zu) -> %s\n",
                chunk_prefill_file, corpus.size(), all_toks.size(), target_toks, n_chunks, chunk_sz, out_dir.c_str());
        fflush(stderr);

        const int32_t n_ub = (int32_t) llama_n_ubatch(ctx_tgt);
        const auto t_all0 = ggml_time_us();
        common_batch batch_c(ctx_tgt);

        for (size_t c = 0; c < n_chunks; ++c) {
            const auto tc0 = ggml_time_us();
            llama_memory_clear(llama_get_memory(ctx_tgt), true);
            const size_t pos_base = c * chunk_sz;
            for (size_t off = 0; off < chunk_sz; off += (size_t) n_ub) {
                batch_c.clear();
                const size_t end = std::min(chunk_sz, off + (size_t) n_ub);
                for (size_t j = off; j < end; ++j) {
                    batch_c.add(all_toks[pos_base + j], (llama_pos) (pos_base + j), seq_id, false);
                }
                if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_c.get()) != 0) {
                    fprintf(stderr, "[bench] ERROR: chunk %zu prefill failed at off=%zu\n", c, off);
                    return 1;
                }
            }
            char cpath[1024];
            snprintf(cpath, sizeof(cpath), "%s/chunk_%04zu.state", out_dir.c_str(), c);
            const size_t nw = llama_state_seq_save_file(ctx_tgt, cpath, seq_id, all_toks.data() + pos_base, chunk_sz);
            if (nw == 0) {
                fprintf(stderr, "[bench] ERROR: failed saving %s\n", cpath);
                return 1;
            }
            const double c_s = (ggml_time_us() - tc0) / 1e6;
            const double tot_s = (ggml_time_us() - t_all0) / 1e6;
            if (chunk_postcmd && chunk_postcmd[0] != '\0') {
                char cmd[2048];
                snprintf(cmd, sizeof(cmd), "%s %s %zu", chunk_postcmd, cpath, c);
                const int rc = system(cmd);
                if (rc != 0) {
                    fprintf(stderr, "[bench] ERROR: postcmd failed (rc=%d) on chunk %zu\n", rc, c);
                    return 1;
                }
            }
            if ((c % 4 == 0) || (c + 1 == n_chunks)) {
                fprintf(stderr, "[bench] chunk %zu/%zu (pos %zu..%zu): %.2fs (%.0f t/s) | elapsed=%.1fs (%.0f t/s avg)\n",
                        c + 1, n_chunks, pos_base, pos_base + chunk_sz - 1,
                        c_s, (double) chunk_sz / std::max(1e-6, c_s),
                        tot_s, (double) ((c + 1) * chunk_sz) / std::max(1e-6, tot_s));
                fflush(stderr);
            }
        }
        llama_backend_free();
        return 0;
    }

    // Mode 2: Single state OR multi-state list (zero weight dumps/reloads between states!)
    struct suite_entry {
        std::string label;
        std::string state_path;
        bool        use_multi = false;
        bool        use_real5 = false;
    };
    std::vector<suite_entry> suites;
    if (state_list_env && state_list_env[0] != '\0') {
        std::string s(state_list_env);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t semi = s.find(';', pos);
            if (semi == std::string::npos) semi = s.size();
            std::string item = s.substr(pos, semi - pos);
            pos = semi + 1;
            if (item.empty()) continue;
            size_t p1 = item.find('|');
            size_t p2 = (p1 != std::string::npos) ? item.find('|', p1 + 1) : std::string::npos;
            suite_entry se;
            if (p1 != std::string::npos && p2 != std::string::npos) {
                se.label      = item.substr(0, p1);
                se.state_path = item.substr(p1 + 1, p2 - p1 - 1);
                std::string m = item.substr(p2 + 1);
                se.use_real5  = (m == "real5" || m == "real");
                se.use_multi  = (m == "multi");
            } else {
                se.label      = item;
                se.state_path = item;
                se.use_multi  = multi_mode;
                se.use_real5  = real_needles;
            }
            suites.push_back(std::move(se));
        }
    } else {
        suite_entry se;
        se.label      = "DEFAULT";
        se.state_path = (load_state_path && load_state_path[0] != '\0') ? std::string(load_state_path) : std::string();
        se.use_multi  = multi_mode;
        se.use_real5  = real_needles;
        suites.push_back(std::move(se));
    }

    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));
    llama_sampler * gpu_greedy_chain  = nullptr;
    llama_sampler * gpu_greedy_chain1 = nullptr;
    {
        const char * gpu_greedy_env = getenv("LLAMA_BENCH_GPU_GREEDY");
        const bool want_gpu_greedy = (gpu_greedy_env == nullptr || atoi(gpu_greedy_env) != 0) &&
                                     params.sampling.temp <= 0.0f &&
                                     params.sampling.grammar.empty() &&
                                     params.sampling.n_probs == 0;
        if (want_gpu_greedy) {
            gpu_greedy_chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(gpu_greedy_chain, llama_sampler_init_greedy());
            if (!llama_set_sampler(ctx_tgt, seq_id, gpu_greedy_chain)) {
                llama_sampler_free(gpu_greedy_chain);
                gpu_greedy_chain = nullptr;
            } else {
                if (tree_mode) {
                    gpu_greedy_chain1 = llama_sampler_chain_init(llama_sampler_chain_default_params());
                    llama_sampler_chain_add(gpu_greedy_chain1, llama_sampler_init_greedy());
                    if (!llama_set_sampler(ctx_tgt, 1, gpu_greedy_chain1)) {
                        llama_sampler_free(gpu_greedy_chain1);
                        gpu_greedy_chain1 = nullptr;
                    }
                }
                fprintf(stderr, "[bench] GPU backend greedy argmax enabled on ctx_tgt%s (skips 5.8 MB/step logits D2H!)\n",
                        tree_mode ? " [DUAL-SEQ TREE 2x8=16]" : "");
            }
        }
    }

    for (size_t si = 0; si < suites.size(); ++si) {
        const auto & se = suites[si];
        const bool suite_multi = se.use_multi;
        const bool suite_real5 = se.use_real5;
        if (suites.size() > 1) {
            fprintf(stderr, "\n================ [SUITE %zu/%zu: %s (%s)] ================\n",
                    si + 1, suites.size(), se.label.c_str(), suite_real5 ? "HIGH-ENTROPY-5NEEDLE" : (suite_multi ? "MULTI-W1-W5" : "SINGLE"));
            fflush(stderr);
            if (si > 0) {
                llama_memory_clear(llama_get_memory(ctx_tgt), true);
                if (ctx_dft) {
                    llama_memory_clear(llama_get_memory(ctx_dft), true);
                }
                common_sampler_reset(smpl.get());
            }
        }

    llama_tokens prompt_tgt;
    int n_past = 0;
    double load_s = 0.0;

    if (!se.state_path.empty()) {
        const auto tl0 = ggml_time_us();
        const size_t max_toks = (size_t) llama_n_ctx(ctx_tgt);
        prompt_tgt.resize(max_toks);
        size_t n_loaded = 0;
        const size_t n_read = llama_state_seq_load_file(ctx_tgt, se.state_path.c_str(), seq_id, prompt_tgt.data(), max_toks, &n_loaded);
        load_s = (ggml_time_us() - tl0) / 1e6;
        if (n_read == 0) {
            fprintf(stderr, "[bench] ERROR: failed to load state from %s\n", se.state_path.c_str());
            return 1;
        }
        prompt_tgt.resize(n_loaded);
        n_past = (int) n_loaded;
        fprintf(stderr, "[bench] Loaded state %s: depth=%d tokens (%zu bytes) in %.2f s\n",
                se.state_path.c_str(), n_past, n_read, load_s);
        fflush(stderr);
    }

    if (prefill_file && prefill_file[0] != '\0') {
        FILE * fp = fopen(prefill_file, "rb");
        if (!fp) {
            fprintf(stderr, "[bench] ERROR: cannot open prefill file %s\n", prefill_file);
            return 1;
        }
        fseek(fp, 0, SEEK_END);
        const long fsz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::string corpus((size_t) fsz, '\0');
        if (fsz > 0 && fread(corpus.data(), 1, (size_t) fsz, fp) != (size_t) fsz) {
            fclose(fp);
            fprintf(stderr, "[bench] ERROR: failed reading prefill file %s\n", prefill_file);
            return 1;
        }
        fclose(fp);
        prompt_tgt = common_tokenize(ctx_tgt, corpus, true, true);
        const int32_t max_prefill = (int32_t) llama_n_ctx(ctx_tgt) - 4096;
        if ((int32_t) prompt_tgt.size() > max_prefill) {
            prompt_tgt.resize((size_t) max_prefill);
        }
        fprintf(stderr, "[bench] Prefilling real non-repetitive corpus %s (%zu bytes -> %zu tokens)...\n",
                prefill_file, corpus.size(), prompt_tgt.size());
        fflush(stderr);
        const int32_t n_ub_pf = (int32_t) llama_n_ubatch(ctx_tgt);
        const auto tp0 = ggml_time_us();
        common_batch batch_pf(ctx_tgt);
        for (size_t i = 0; i < prompt_tgt.size(); i += (size_t) n_ub_pf) {
            batch_pf.clear();
            const size_t end = std::min(prompt_tgt.size(), i + (size_t) n_ub_pf);
            for (size_t j = i; j < end; ++j) {
                batch_pf.add(prompt_tgt[j], (llama_pos) j, seq_id, false);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_pf.get()) != 0) {
                fprintf(stderr, "[bench] ERROR: real corpus prefill failed at %zu\n", i);
                return 1;
            }
            if (((i / (size_t) n_ub_pf) % 64) == 0 && i > 0) {
                const double dt = (ggml_time_us() - tp0) / 1e6;
                fprintf(stderr, "[bench] prefill progress: %zu / %zu tok (%.1f t/s)\n", i, prompt_tgt.size(), i / dt);
                fflush(stderr);
            }
        }
        load_s = (ggml_time_us() - tp0) / 1e6;
        n_past = (int) prompt_tgt.size();
        fprintf(stderr, "[bench] Prefilled real corpus: depth=%d tokens in %.2f s (%.1f t/s)\n",
                n_past, load_s, n_past / std::max(1e-6, load_s));
        fflush(stderr);
    }

    std::vector<workload_spec> workloads;
    if (fable_twohop == 2) {
        workloads = {
            {
                "FABLE_TWOHOP_COT",
                384,
                "\n\nQuestion: Is there any inconsistency or superseded information regarding secure entry to the facility? Think step by step before answering:\nStep 1: Identify the most recent review or policy regarding entry credentials, the person who led it, and the current replacement passphrase verbatim.\nStep 2: Using the person named in Step 1, search the earlier archive for the original entry credential they authorized and quote that original code verbatim.\nStep 3: State clearly that the original credential was superseded by the current one, quoting both verbatim.\n\nStep 1:",
                "ROOK-2214-DELTA"
            },
        };
    } else if (fable_twohop == 1) {
        workloads = {
            {
                "FABLE_TWOHOP_CONTRADICTION",
                256,
                "\n\nQuestion: Is there any inconsistency or superseded information regarding secure entry to the facility? State both the original and current credentials verbatim.\nAnswer:",
                "ROOK-2214-DELTA"
            },
        };
    } else if (suite_real5) {
        workloads = {
            {
                "N1_DEPTH_0PCT",
                128,
                "\n\nQuestion 1: Inside the repository corpus, find AUDIT-BEACON-01 (near the start of the archive) and return its exact authorization code, subsystem tag, and priority in JSON.\nAnswer:",
                "ORION-4821-SIGMA"
            },
            {
                "N2_DEPTH_25PCT",
                160,
                "\n\nQuestion 2: Find AUDIT-BEACON-02 (around 25% into the archive) and return its exact authorization code, subsystem tag, and write a 10-line C++17 struct validating it.\nAnswer:",
                "KESTREL-7392-DELTA"
            },
            {
                "N3_DEPTH_50PCT",
                160,
                "\n\nQuestion 3: Find AUDIT-BEACON-03 (around the midpoint of the archive) and explain its exact authorization code and security role in a concise bulleted audit.\nAnswer:",
                "VALKYRIE-6105-THETA"
            },
            {
                "N4_DEPTH_75PCT",
                160,
                "\n\nQuestion 4: Find AUDIT-BEACON-04 (around 75% into the archive) and produce a Markdown compliance row with its exact authorization code and subsystem.\nAnswer:",
                "HYPERION-2948-KAPPA"
            },
            {
                "N5_DEPTH_95PCT",
                160,
                "\n\nQuestion 5: Find AUDIT-BEACON-05 (near the end of the archive) and return its exact authorization code and escalation policy in JSON.\nAnswer:",
                "ZENITH-8517-LAMBDA"
            },
            {
                "W6_ALL5_JUMP",
                256,
                "\n\nQuestion 6 (Full-Archive Cross-Jump Verification): List ALL FIVE exact authorization codes from AUDIT-BEACON-01 through AUDIT-BEACON-05 in a single JSON array ordered 01..05, followed by a brief summary of the codebase modules inspected.\nAnswer:",
                "ZENITH-8517-LAMBDA"
            },
        };
    } else if (suite_multi) {
        workloads = {
            {
                "W1_NEEDLE_JSON",
                128,
                "\n\nQuestion: What is the exact classified launch authorization code from MEMO-0001? Reply in JSON with keys code, source, status.\nAnswer:",
                "FALCON-9314-OMEGA"
            },
            {
                "W2_CODEGEN_CPP",
                256,
                "\n\nTask 2 (C++17 Systems Code): Write a clean, self-contained C++17 header `launch_auth.hpp` that defines a `LaunchMemo` struct holding the exact authorization code, source memo ID, and classification status from MEMO-0001, plus a strict validator function `validate_memo()` and a zero-allocation JSON serializer `to_json()`.\n```cpp\n",
                "FALCON-9314-OMEGA"
            },
            {
                "W3_REASONING_AUDIT",
                256,
                w3_strict
                    ? "\n\nTask 3 (Security & Protocol Audit): Perform a rigorous 5-point security audit of storing and validating the MEMO-0001 authorization code inside an automated launch pipeline. For each point, state the threat vector, failure mode, and concrete cryptographic mitigation, and quote the exact authorization code verbatim in your findings.\n1."
                    : "\n\nTask 3 (Security & Protocol Audit): Perform a rigorous 5-point security audit of storing and validating the MEMO-0001 authorization code (`FALCON-9314-OMEGA`) inside an automated launch pipeline. For each point, state the threat vector, failure mode, and concrete cryptographic mitigation.\n1.",
                "FALCON-9314-OMEGA"
            },
            {
                "W4_TABLE_SYNTHESIS",
                256,
                "\n\nTask 4 (Structured Compliance Matrix): Produce a Markdown audit table with columns `Check ID | Field | Expected Value | Verification Rule | Severity` covering MEMO-0001, followed by a concise YAML deployment policy block.\n| Check ID |",
                "FALCON-9314-OMEGA"
            },
            {
                "W5_SUSTAINED_REPORT",
                w5_toks_override,
                "\n\nTask 5 (Long-Form Engineering Field Report): Write a thorough, detailed post-launch operational readiness report referencing MEMO-0001, its exact authorization code, and its CONFIDENTIAL status, covering pre-flight telemetry checks, cold-cache failover handling, multi-node verification quorum, rollback triggers, and incident escalation procedures.\n## Operational Readiness Report\n",
                "FALCON-9314-OMEGA"
            },
        };
    } else {
        workloads = {
            { "SINGLE", params.n_predict, params.prompt.c_str(), "FALCON-9314-OMEGA" }
        };
    }

    struct common_speculative * spec = nullptr;
    if (use_spec) {
        spec = common_speculative_init(params.speculative, 1);
        if (!spec) {
            fprintf(stderr, "[bench] ERROR: failed to init speculative\n");
            return 1;
        }
    }

    const int32_t n_ub = (int32_t) llama_n_ubatch(ctx_tgt);
    common_batch batch_tgt(ctx_tgt);
    common_prompt_checkpoint ckpt;
    std::vector<workload_result> results;
    bool spec_begun = false;

    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto & wl = workloads[wi];
        workload_result wr;
        wr.name = wl.name;

        std::vector<llama_token> q_toks = common_tokenize(ctx_tgt, wl.prompt, n_past == 0, true);
        if (q_toks.empty()) {
            fprintf(stderr, "[bench] ERROR: empty query prompt for %s\n", wl.name);
            return 1;
        }

        // Prefill query tokens except the last one (which seeds decode step 1)
        const auto tq0 = ggml_time_us();
        if (q_toks.size() > 1) {
            common_batch batch_q(ctx_tgt);
            for (size_t i = 0; i < q_toks.size() - 1; i += (size_t) n_ub) {
                batch_q.clear();
                const size_t end = std::min(q_toks.size() - 1, i + (size_t) n_ub);
                for (size_t j = i; j < end; ++j) {
                    batch_q.add(q_toks[j], n_past + (llama_pos) j, seq_id, false);
                }
                if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_q.get()) != 0) {
                    fprintf(stderr, "[bench] ERROR: query prefill failed on %s\n", wl.name);
                    return 1;
                }
                if (spec && !common_speculative_process(spec, batch_q)) {
                    fprintf(stderr, "[bench] ERROR: speculative query process failed on %s\n", wl.name);
                    return 1;
                }
            }
            prompt_tgt.insert(prompt_tgt.end(), q_toks.begin(), q_toks.end() - 1);
            n_past += (int) (q_toks.size() - 1);
        }
        wr.query_ms = (ggml_time_us() - tq0) / 1e3;
        wr.depth    = n_past;

        llama_token id_last = q_toks.back();
        if (spec && !spec_begun) {
            common_speculative_begin(spec, seq_id, prompt_tgt);
            spec_begun = true;
        }

        if (stream_mode) {
            printf("\n\n>>> [%s | depth=%d | prefill=%.1f ms] <<<\n", wr.name.c_str(), wr.depth, wr.query_ms);
            fflush(stdout);
        }

        llama_tokens draft;
        llama_seq_id active_seq = 0;
        llama_seq_id spare_seq  = 1;
        bool spare_synced = false;
        bool has_eos = false;
        const int target_n = wl.n_predict;
        const auto t_dec_start = ggml_time_us();

        while (true) {
            const auto t_step0 = ggml_time_us();
            if (spec && draft.empty()) {
                ckpt.update_pos(
                        prompt_tgt.size(),
                        llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), active_seq),
                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), active_seq));
                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
                int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
                if (target_n >= 0) {
                    n_draft_max = std::min(n_draft_max, target_n - wr.n_predict - 1);
                }
                n_draft_max = std::max(n_draft_max, 0);

                common_speculative_get_draft_params(spec, seq_id) = {
                    /* .drafting   = */ true,
                    /* .n_max      = */ n_draft_max,
                    /* .pos0       = */ n_past,
                    /* .id_last    = */ id_last,
                    /* .prompt     = */ &prompt_tgt,
                    /* .result     = */ &draft,
                };
                common_speculative_draft(spec);

                if (!draft.empty() && use_ckpt_tgt) {
                    ckpt.update_tgt(ctx_tgt, active_seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
                if (ctx_dft) {
                    if (use_ckpt_dft) {
                        GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    }
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                }
            }

            // Frontier 3 Part 2: Fixed-[2x8=16] Dual-Seq Tree-Verified DFlash2 (zero extra drafter time, native GDN seq_cp!)
            if (tree_mode && spec && ctx_dft && gpu_greedy_chain && gpu_greedy_chain1 && draft.size() == 7) {
                const llama_model * model_dft = llama_get_model(ctx_dft);
                const float * lattice         = llama_get_embeddings_nextn(ctx_dft);
                const int32_t top_k           = llama_model_dflash_selector_top_k(model_dft);
                const int32_t n_embd_dec      = llama_model_n_embd(model_dft);

                // Walk already-computed DFlash2 lattice to pick highest-EV fork slot i* in [1..5] and Branch B!
                int32_t pred_a = 0;
                float p_cum = 1.0f;
                int32_t best_fork = 1;
                int32_t best_idx2 = 0;
                float   best_ev   = -1.0f;
                for (int32_t i = 1; i <= 7; ++i) {
                    const float * row    = lattice + (size_t) i * n_embd_dec;
                    const float * scores = row + top_k + (size_t) pred_a * top_k;
                    int32_t i1 = 0, i2 = (top_k > 1 ? 1 : 0);
                    if (top_k > 1 && scores[i2] > scores[i1]) std::swap(i1, i2);
                    for (int32_t k = 2; k < top_k; ++k) {
                        if (scores[k] > scores[i1]) { i2 = i1; i1 = k; }
                        else if (scores[k] > scores[i2]) { i2 = k; }
                    }
                    float s_max = scores[i1];
                    float sum_e = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) sum_e += std::exp(scores[k] - s_max);
                    const float p1 = 1.0f / sum_e;
                    const float p2 = std::exp(scores[i2] - s_max) / sum_e;
                    if (i <= 5) {
                        const float ev = p_cum * p2 * (float) (8 - i);
                        if (ev > best_ev) {
                            best_ev   = ev;
                            best_fork = i;
                            best_idx2 = i2;
                        }
                    }
                    p_cum *= p1;
                    pred_a = i1;
                }

                llama_tokens draft_b(7);
                for (int32_t j = 0; j < best_fork - 1; ++j) {
                    draft_b[j] = draft[j];
                }
                int32_t pred_b = best_idx2;
                draft_b[best_fork - 1] = (llama_token) lattice[(size_t) best_fork * n_embd_dec + pred_b];
                for (int32_t i = best_fork + 1; i <= 7; ++i) {
                    const float * row    = lattice + (size_t) i * n_embd_dec;
                    const float * scores = row + top_k + (size_t) pred_b * top_k;
                    pred_b = (int32_t) std::distance(scores, std::max_element(scores, scores + top_k));
                    draft_b[i - 1] = (llama_token) row[pred_b];
                }

                if (!spare_synced) {
                    llama_memory_seq_cp(llama_get_memory(ctx_tgt), active_seq, spare_seq, -1, -1);
                    spare_synced = true;
                }

                const int base_pos = n_past;
                // Always keep seq 0 in rows 0..7 and seq 1 in rows 8..15 so ubatch.seq_id_unq == {0,1} stays invariant
                // across Branch-B swaps (eliminates CUDA Graph misses whenever Branch B wins!).
                const int row_a = (active_seq == 0) ? 0 : 8;
                const int row_b = (active_seq == 0) ? 8 : 0;
                const llama_tokens & s0_draft = (active_seq == 0) ? draft : draft_b;
                const llama_tokens & s1_draft = (active_seq == 0) ? draft_b : draft;
                batch_tgt.clear();
                batch_tgt.add(id_last, base_pos, 0, true);
                for (int i = 0; i < 7; ++i) {
                    batch_tgt.add(s0_draft[i], base_pos + 1 + i, 0, true);
                }
                batch_tgt.add(id_last, base_pos, 1, true);
                for (int i = 0; i < 7; ++i) {
                    batch_tgt.add(s1_draft[i], base_pos + 1 + i, 1, true);
                }

                ++wr.n_steps;
                if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                    fprintf(stderr, "[bench] ERROR: target tree decode failed at %s step %d\n", wl.name, wr.n_steps);
                    return 1;
                }

                llama_token tok_a[8], tok_b[8];
                for (int i = 0; i < 8; ++i) {
                    tok_a[i] = llama_get_sampled_token_ith(ctx_tgt, row_a + i);
                    tok_b[i] = llama_get_sampled_token_ith(ctx_tgt, row_b + i);
                }

                int n_acc_a = 0;
                while (n_acc_a < 7 && tok_a[n_acc_a] == draft[n_acc_a]) {
                    ++n_acc_a;
                }

                bool use_b = false;
                int  n_acc_win = n_acc_a;
                int  win_row0  = row_a;
                llama_tokens ids;

                if (n_acc_a == best_fork - 1 && tok_a[n_acc_a] == draft_b[n_acc_a]) {
                    int n_acc_b = best_fork;
                    while (n_acc_b < 7 && tok_b[n_acc_b] == draft_b[n_acc_b]) {
                        ++n_acc_b;
                    }
                    use_b     = true;
                    n_acc_win = n_acc_b;
                    win_row0  = row_b;
                    ++wr.n_tree_hits;
                    wr.n_tree_bonus += (n_acc_b - n_acc_a);
                    for (int i = 0; i <= n_acc_b; ++i) {
                        ids.push_back(i < best_fork - 1 ? tok_a[i] : tok_b[i]);
                    }
                    std::swap(active_seq, spare_seq);
                } else {
                    for (int i = 0; i <= n_acc_a; ++i) {
                        ids.push_back(tok_a[i]);
                    }
                }

                // Inject ONLY the winning branch's accepted target feature rows directly into ctx_dft (seq 0)
                common_batch batch_inj(ctx_dft);
                for (int i = 0; i <= n_acc_win; ++i) {
                    const llama_pos p = base_pos + i;
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inj.add_embd_row(win_row0 + i, pos_arr, seq_id, false);
                }
                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inj.get()) != 0) {
                    fprintf(stderr, "[bench] ERROR: ctx_dft tree inject failed\n");
                    return 1;
                }

                common_speculative_accept(spec, seq_id, (uint16_t) n_acc_win);
                n_past        = base_pos + 1 + n_acc_win;
                wr.n_drafted += 7;
                wr.n_accept  += n_acc_win;
                wr.n_predict += (int) ids.size();

                for (size_t i = 0; i < ids.size(); ++i) {
                    prompt_tgt.push_back(id_last);
                    id_last = ids[i];
                    if (llama_vocab_is_eog(vocab, id_last)) {
                        has_eos = true;
                        break;
                    }
                    std::string piece = common_token_to_piece(ctx_tgt, id_last);
                    wr.generated += piece;
                    if (stream_mode) {
                        fwrite(piece.data(), 1, piece.size(), stdout);
                        fflush(stdout);
                    }
                }

                draft.clear();
                // O(8) trim of winning seq + O(8) incremental suffix sync of spare_seq (ZERO full-prefix seq_cp/seq_rm!)
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), active_seq, n_past, -1);
                if (base_pos > 0) {
                    llama_memory_seq_cp(llama_get_memory(ctx_tgt), active_seq, spare_seq, base_pos, -1);
                } else {
                    llama_memory_seq_rm(llama_get_memory(ctx_tgt), spare_seq, -1, -1);
                    spare_synced = false;
                }
                wr.step_ms.push_back((ggml_time_us() - t_step0) / 1e3);
                (void) use_b;
                if ((target_n >= 0 && wr.n_predict >= target_n) || has_eos) {
                    break;
                }
                continue;
            }

            if (spare_synced) {
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), spare_seq, -1, -1);
                spare_synced = false;
            }
            if (active_seq != seq_id) {
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, -1, -1);
                llama_memory_seq_cp(llama_get_memory(ctx_tgt), active_seq, seq_id, -1, -1);
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), active_seq, -1, -1);
                active_seq = seq_id;
                spare_seq  = 1;
            }

            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, active_seq, true);
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + (llama_pos) i, active_seq, true);
            }
            ++wr.n_steps;
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                fprintf(stderr, "[bench] ERROR: target decode failed at %s step %d\n", wl.name, wr.n_steps);
                return 1;
            }
            if (spec && !common_speculative_process(spec, batch_tgt)) {
                fprintf(stderr, "[bench] ERROR: speculative process failed on %s\n", wl.name);
                return 1;
            }

            common_sampler_ptr smpl_save;
            if (use_ckpt_tgt) {
                smpl_save.reset(common_sampler_clone(smpl.get()));
            }

            const size_t n_draft = draft.size();
            auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
            GGML_ASSERT(!ids.empty());

            if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
                draft = std::move(ids);
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, active_seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), active_seq, ckpt.pos_max + 1, -1);
                if (ctx_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                }
                prompt_tgt.resize(ckpt.n_tokens);
                smpl = std::move(smpl_save);
                n_past = (int) prompt_tgt.size();
                continue;
            }

            if (spec) {
                common_speculative_accept(spec, seq_id, ids.size() - 1);
            }
            n_past       += (int) (ids.size() - 1);
            wr.n_drafted += (int) n_draft;
            wr.n_accept  += (int) (ids.size() - 1);
            wr.n_predict += (int) ids.size();

            for (size_t i = 0; i < ids.size(); ++i) {
                prompt_tgt.push_back(id_last);
                id_last = ids[i];
                if (llama_vocab_is_eog(vocab, id_last)) {
                    has_eos = true;
                    break;
                }
                std::string piece = common_token_to_piece(ctx_tgt, id_last);
                wr.generated += piece;
                if (stream_mode) {
                    fwrite(piece.data(), 1, piece.size(), stdout);
                    fflush(stdout);
                }
            }

            draft.clear();
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), active_seq, n_past, -1);
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
            wr.step_ms.push_back((ggml_time_us() - t_step0) / 1e3);

            if ((target_n >= 0 && wr.n_predict >= target_n) || has_eos) {
                break;
            }
        }

        // Normalize back to seq_id=0 after tree mode so next workload's prefill & spec stay on seq 0!
        if (spare_synced) {
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), spare_seq, -1, -1);
            spare_synced = false;
        }
        if (tree_mode && active_seq != seq_id) {
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, -1, -1);
            llama_memory_seq_cp(llama_get_memory(ctx_tgt), active_seq, seq_id, -1, -1);
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), active_seq, -1, -1);
            active_seq = seq_id;
            spare_seq  = 1;
        }

        if (tree_mode) {
            fprintf(stderr, "[TREE] %-20s tree_rescues=%d bonus_toks=+%d\n", wr.name.c_str(), wr.n_tree_hits, wr.n_tree_bonus);
        }

        // Flush final non-EOG id_last into KV before starting next multi-turn workload
        if (wi + 1 < workloads.size() && !has_eos) {
            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, seq_id, false);
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                fprintf(stderr, "[bench] ERROR: final token flush failed on %s\n", wl.name);
                return 1;
            }
            if (spec && !common_speculative_process(spec, batch_tgt)) {
                fprintf(stderr, "[bench] ERROR: speculative final flush failed on %s\n", wl.name);
                return 1;
            }
            prompt_tgt.push_back(id_last);
        }

        wr.dec_s     = (ggml_time_us() - t_dec_start) / 1e6;
        if (suite_real5 && std::string(wl.name) == "W6_ALL5_JUMP") {
            wr.exact_hit = (wr.generated.find("ORION-4821-SIGMA") != std::string::npos) &&
                           (wr.generated.find("KESTREL-7392-DELTA") != std::string::npos) &&
                           (wr.generated.find("VALKYRIE-6105-THETA") != std::string::npos) &&
                           (wr.generated.find("HYPERION-2948-KAPPA") != std::string::npos) &&
                           (wr.generated.find("ZENITH-8517-LAMBDA") != std::string::npos);
        } else {
            wr.exact_hit = (wl.expected_needle && wr.generated.find(wl.expected_needle) != std::string::npos);
        }

        const double tps     = wr.n_predict / std::max(1e-6, wr.dec_s);
        const double mean_ms = (wr.dec_s * 1e3) / std::max(1, wr.n_steps);
        const double p50_ms  = percentile(wr.step_ms, 0.50);
        const double p95_ms  = percentile(wr.step_ms, 0.95);
        const double acc_pct = wr.n_drafted > 0 ? (100.0 * wr.n_accept / wr.n_drafted) : 0.0;

        fprintf(stderr, "[WORKLOAD] %-20s depth=%d query_ms=%.1f tok=%d steps=%d dec_s=%.3f tps=%.2f mean_ms=%.2f p50=%.2f p95=%.2f accept=%.1f%% (%d/%d) hit=%s\n",
                wr.name.c_str(), wr.depth, wr.query_ms, wr.n_predict, wr.n_steps, wr.dec_s, tps, mean_ms, p50_ms, p95_ms,
                acc_pct, wr.n_accept, wr.n_drafted, wr.exact_hit ? "YES" : "no");
        fflush(stderr);
        if (stream_mode) {
            printf("\n--- [%s DONE: %.2f t/s | p50=%.2f ms/step | accept=%.1f%% | hit=%s] ---\n",
                    wr.name.c_str(), tps, p50_ms, acc_pct, wr.exact_hit ? "YES" : "no");
            fflush(stdout);
        }
        results.push_back(std::move(wr));
    }

    if (suite_multi || suite_real5) {
        int tot_tok = 0, tot_steps = 0, tot_acc = 0, tot_dft = 0;
        double tot_s = 0.0;
        std::vector<double> all_ms;

        int ss_tok = 0, ss_steps = 0, ss_acc = 0, ss_dft = 0;
        double ss_s = 0.0;
        std::vector<double> ss_ms;

        for (size_t i = 0; i < results.size(); ++i) {
            const auto & r = results[i];
            tot_tok   += r.n_predict;
            tot_steps += r.n_steps;
            tot_acc   += r.n_accept;
            tot_dft   += r.n_drafted;
            tot_s     += r.dec_s;
            all_ms.insert(all_ms.end(), r.step_ms.begin(), r.step_ms.end());
            if (i >= 1) {
                ss_tok   += r.n_predict;
                ss_steps += r.n_steps;
                ss_acc   += r.n_accept;
                ss_dft   += r.n_drafted;
                ss_s     += r.dec_s;
                ss_ms.insert(ss_ms.end(), r.step_ms.begin(), r.step_ms.end());
            }
        }
        fprintf(stderr, "\n=== MULTI-WORKLOAD TELEMETRY SUMMARY ===\n");
        fprintf(stderr, "ALL   (W1-W5): load_s=%.2f depth=%d..%d tok=%d steps=%d dec_s=%.3f tps=%.2f mean_ms=%.2f p50=%.2f p95=%.2f accept=%.1f%% (%d/%d) W1_NEEDLE=%s\n",
                load_s, results.front().depth, results.back().depth + results.back().n_predict,
                tot_tok, tot_steps, tot_s, tot_tok / std::max(1e-6, tot_s),
                (tot_s * 1e3) / std::max(1, tot_steps), percentile(all_ms, 0.50), percentile(all_ms, 0.95),
                tot_dft > 0 ? 100.0 * tot_acc / tot_dft : 0.0, tot_acc, tot_dft,
                results.front().exact_hit ? "EXACT HIT" : "MISS");
        if (ss_steps > 0) {
            fprintf(stderr, "STEADY(W2-W5): tok=%d steps=%d dec_s=%.3f tps=%.2f mean_ms=%.2f p50=%.2f p95=%.2f accept=%.1f%% (%d/%d)\n",
                    ss_tok, ss_steps, ss_s, ss_tok / std::max(1e-6, ss_s),
                    (ss_s * 1e3) / std::max(1, ss_steps), percentile(ss_ms, 0.50), percentile(ss_ms, 0.95),
                    ss_dft > 0 ? 100.0 * ss_acc / ss_dft : 0.0, ss_acc, ss_dft);
        }
        fprintf(stderr, "W1_OUTPUT_SNIPPET:\n%.240s\n", results.front().generated.c_str());
    } else {
        const auto & wr = results.front();
        const double tps     = wr.n_predict / std::max(1e-6, wr.dec_s);
        const double mean_ms = (wr.dec_s * 1e3) / std::max(1, wr.n_steps);
        const double acc_pct = wr.n_drafted > 0 ? (100.0 * wr.n_accept / wr.n_drafted) : 0.0;
        fprintf(stderr, "\n=== BENCH SUMMARY ===\n");
        fprintf(stderr, "depth=%d load_s=%.2f query_s=%.2f n_predict=%d n_steps=%d dec_s=%.3f tps=%.2f ms_step=%.2f accept=%.1f%% (%d/%d) NEEDLE=%s\n",
                wr.depth, load_s, wr.query_ms / 1e3, wr.n_predict, wr.n_steps, wr.dec_s, tps, mean_ms, acc_pct,
                wr.n_accept, wr.n_drafted, wr.exact_hit ? "EXACT HIT" : "MISS");
        fprintf(stderr, "OUTPUT:\n%s\n", wr.generated.c_str());
    }

    if (spec) {
        common_speculative_free(spec);
        spec = nullptr;
    }
    } // end suites loop

    if (gpu_greedy_chain) {
        llama_set_sampler(ctx_tgt, seq_id, nullptr);
        llama_sampler_free(gpu_greedy_chain);
    }
    if (gpu_greedy_chain1) {
        llama_set_sampler(ctx_tgt, 1, nullptr);
        llama_sampler_free(gpu_greedy_chain1);
    }
    llama_backend_free();
    return 0;
}
