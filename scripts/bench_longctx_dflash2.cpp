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

    const char * save_state_path = getenv("LLAMA_BENCH_SAVE_STATE");
    const char * load_state_path = getenv("LLAMA_BENCH_LOAD_STATE");
    const char * prefill_file    = getenv("LLAMA_BENCH_PREFILL_FILE");
    const char * multi_env       = getenv("LLAMA_BENCH_MULTI");
    const bool   multi_mode      = multi_env && atoi(multi_env) != 0;
    const char * real_env        = getenv("LLAMA_BENCH_REAL_NEEDLES");
    const bool   real_needles    = real_env && atoi(real_env) != 0;
    const char * stream_env      = getenv("LLAMA_BENCH_STREAM");
    const bool   stream_mode     = stream_env && atoi(stream_env) != 0;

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

    const bool use_spec = !save_state_path && common_speculative_n_max(&params.speculative) > 0;

    common_speculative_init_result_ptr spec_init;
    llama_context * ctx_dft = nullptr;
    if (use_spec) {
        common_params params_dft = common_base_params_to_speculative(params);
        params_dft.warmup = false;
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

    // Mode 2: Load tiled state (if provided) + run single or 5-workload jammed-context gauntlet
    llama_tokens prompt_tgt;
    int n_past = 0;
    double load_s = 0.0;

    if (load_state_path && load_state_path[0] != '\0') {
        const auto tl0 = ggml_time_us();
        const size_t max_toks = (size_t) llama_n_ctx(ctx_tgt);
        prompt_tgt.resize(max_toks);
        size_t n_loaded = 0;
        const size_t n_read = llama_state_seq_load_file(ctx_tgt, load_state_path, seq_id, prompt_tgt.data(), max_toks, &n_loaded);
        load_s = (ggml_time_us() - tl0) / 1e6;
        if (n_read == 0) {
            fprintf(stderr, "[bench] ERROR: failed to load state from %s\n", load_state_path);
            return 1;
        }
        prompt_tgt.resize(n_loaded);
        n_past = (int) n_loaded;
        fprintf(stderr, "[bench] Loaded state %s: depth=%d tokens (%zu bytes) in %.2f s\n",
                load_state_path, n_past, n_read, load_s);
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
    if (real_needles) {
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
    } else if (multi_mode) {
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
                "\n\nTask 3 (Security & Protocol Audit): Perform a rigorous 5-point security audit of storing and validating the MEMO-0001 authorization code (`FALCON-9314-OMEGA`) inside an automated launch pipeline. For each point, state the threat vector, failure mode, and concrete cryptographic mitigation.\n1.",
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
                384,
                "\n\nTask 5 (Long-Form Engineering Field Report): Write a thorough, detailed post-launch operational readiness report referencing MEMO-0001, its exact authorization code, and its CONFIDENTIAL status, covering pre-flight telemetry checks, cold-cache failover handling, multi-node verification quorum, rollback triggers, and incident escalation procedures.\n## Operational Readiness Report\n",
                "FALCON-9314-OMEGA"
            },
        };
    } else {
        workloads = {
            { "SINGLE", params.n_predict, params.prompt.c_str(), "FALCON-9314-OMEGA" }
        };
    }

    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));
    llama_sampler * gpu_greedy_chain = nullptr;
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
                fprintf(stderr, "[bench] GPU backend greedy argmax enabled on ctx_tgt (skips 5.8 MB/step logits D2H!)\n");
            }
        }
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
        bool has_eos = false;
        const int target_n = wl.n_predict;
        const auto t_dec_start = ggml_time_us();

        while (true) {
            const auto t_step0 = ggml_time_us();
            if (spec && draft.empty()) {
                ckpt.update_pos(
                        prompt_tgt.size(),
                        llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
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
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
                if (ctx_dft) {
                    if (use_ckpt_dft) {
                        GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    }
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                }
            }

            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, seq_id, true);
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + (llama_pos) i, seq_id, true);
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
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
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
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
            wr.step_ms.push_back((ggml_time_us() - t_step0) / 1e3);

            if ((target_n >= 0 && wr.n_predict >= target_n) || has_eos) {
                break;
            }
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
        if (real_needles && std::string(wl.name) == "W6_ALL5_JUMP") {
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

    if (multi_mode || real_needles) {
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

    if (gpu_greedy_chain) {
        llama_set_sampler(ctx_tgt, seq_id, nullptr);
        llama_sampler_free(gpu_greedy_chain);
    }
    if (spec) {
        common_speculative_free(spec);
    }
    llama_backend_free();
    return 0;
}
