// Cross-platform (CUDA/Metal/ROCm) long-context DFlash2 + needle benchmark harness
// Supports LLAMA_BENCH_SAVE_STATE=<path> (chunked prefill + save seed state)
// and LLAMA_BENCH_LOAD_STATE=<path> (load tiled 1M/2M/4M state + query prompt + DFlash2 decode)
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
        // Trim to exact multiple of 4 (kpool=4) so tiling aligns cleanly on pool boundaries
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

    // Mode 2: Load tiled state (if provided) + evaluate query prompt + run DFlash2/AR decode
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
    }

    std::vector<llama_token> q_toks = common_tokenize(ctx_tgt, params.prompt, n_past == 0, true);
    if (q_toks.empty()) {
        fprintf(stderr, "[bench] ERROR: empty query prompt\n");
        return 1;
    }

    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));
    struct common_speculative * spec = nullptr;
    if (use_spec) {
        spec = common_speculative_init(params.speculative, 1);
        if (!spec) {
            fprintf(stderr, "[bench] ERROR: failed to init speculative\n");
            return 1;
        }
    }

    // Eval query tokens except last one
    const auto tq0 = ggml_time_us();
    const int32_t n_ub = (int32_t) llama_n_ubatch(ctx_tgt);
    if (q_toks.size() > 1) {
        common_batch batch_q(ctx_tgt);
        for (size_t i = 0; i < q_toks.size() - 1; i += (size_t) n_ub) {
            batch_q.clear();
            const size_t end = std::min(q_toks.size() - 1, i + (size_t) n_ub);
            for (size_t j = i; j < end; ++j) {
                batch_q.add(q_toks[j], n_past + (llama_pos) j, seq_id, false);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_q.get()) != 0) {
                fprintf(stderr, "[bench] ERROR: query prefill failed\n");
                return 1;
            }
            if (spec && !common_speculative_process(spec, batch_q)) {
                fprintf(stderr, "[bench] ERROR: speculative query process failed\n");
                return 1;
            }
        }
        prompt_tgt.insert(prompt_tgt.end(), q_toks.begin(), q_toks.end() - 1);
        n_past += (int) (q_toks.size() - 1);
    }
    const double query_s = (ggml_time_us() - tq0) / 1e6;

    llama_token id_last = q_toks.back();
    if (spec) {
        common_speculative_begin(spec, seq_id, prompt_tgt);
    }

    common_batch batch_tgt(ctx_tgt);
    llama_tokens draft;
    common_prompt_checkpoint ckpt;
    std::string generated;

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;
    int n_steps   = 0;
    bool has_eos  = false;

    const auto t_dec_start = ggml_time_us();

    while (true) {
        if (spec && draft.empty()) {
            ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
            int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
            if (params.n_predict >= 0) {
                n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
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
        ++n_steps;
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
            fprintf(stderr, "[bench] ERROR: target decode failed at step %d\n", n_steps);
            return 1;
        }
        if (spec && !common_speculative_process(spec, batch_tgt)) {
            fprintf(stderr, "[bench] ERROR: speculative process failed\n");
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
        n_past    += (int) (ids.size() - 1);
        n_drafted += (int) n_draft;
        n_accept  += (int) (ids.size() - 1);
        n_predict += (int) ids.size();

        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);
            id_last = ids[i];
            if (llama_vocab_is_eog(vocab, id_last)) {
                has_eos = true;
                break;
            }
            generated += common_token_to_piece(ctx_tgt, id_last);
        }

        draft.clear();
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
        }
        if ((params.n_predict >= 0 && n_predict >= params.n_predict) || has_eos) {
            break;
        }
    }

    const double dec_s = (ggml_time_us() - t_dec_start) / 1e6;
    const double tps   = n_predict / dec_s;
    const double ms_step = (dec_s * 1e3) / std::max(1, n_steps);
    const double acc_pct = n_drafted > 0 ? (100.0 * n_accept / n_drafted) : 0.0;
    const bool exact_hit = (generated.find("FALCON-9314-OMEGA") != std::string::npos);

    fprintf(stderr, "\n=== BENCH SUMMARY ===\n");
    fprintf(stderr, "depth=%d load_s=%.2f query_s=%.2f n_predict=%d n_steps=%d dec_s=%.3f tps=%.2f ms_step=%.2f accept=%.1f%% (%d/%d) NEEDLE=%s\n",
            n_past - n_predict, load_s, query_s, n_predict, n_steps, dec_s, tps, ms_step, acc_pct, n_accept, n_drafted,
            exact_hit ? "EXACT HIT" : "MISS");
    fprintf(stderr, "OUTPUT:\n%s\n", generated.c_str());

    if (spec) {
        common_speculative_free(spec);
    }
    llama_backend_free();
    return 0;
}
