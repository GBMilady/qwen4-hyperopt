// harvest_dflash2_data.cpp
// Extracts exact hc_mixed target features (target_layers) + top-K target logits
// directly from Qwen4-35B-A3B (optionally with --top-e 12 or --lora target.gguf)
// for fast DFlash2 LoRA retuning (selector_hidden + gamma=0.85 + top-K KL).

#include "llama.h"
#include "llama-ext.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

struct df2d_header {
    char     magic[4];       // "DF2D"
    uint32_t version;        // 1
    uint32_t n_seqs;
    uint32_t seq_len;
    uint32_t n_extract;
    uint32_t n_embd;
    uint32_t top_k;
    uint32_t n_vocab;
    int32_t  mask_tok;
    int32_t  target_layers[8];
};

static void usage(const char * argv0) {
    std::fprintf(stderr,
        "Usage: %s -m <target.gguf> -i <corpus.txt> -o <out.bin> [options]\n"
        "  --seq-len <N>      Tokens per sequence (default: 512)\n"
        "  --max-seqs <N>     Max sequences to harvest (default: 64)\n"
        "  --top-k <K>        Top-K teacher logits per token (default: 32)\n"
        "  --top-e <E>        Override qwen4exp.expert_used_count (default: model default 8)\n"
        "  --lora <path>      Optional target LoRA adapter GGUF\n"
        "  --lora-scale <f>   Optional target LoRA scale (default: 1.0)\n"
        "  --ngl <N>          GPU layers (default: 99)\n", argv0);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string corpus_path;
    std::string out_path;
    std::string lora_path;
    float       lora_scale = 1.0f;
    int32_t     seq_len    = 512;
    int32_t     max_seqs   = 64;
    int32_t     top_k      = 32;
    int32_t     top_e      = 0;
    int32_t     n_gpu_layers = 99;
    std::vector<int32_t> target_layers = { 20, 24, 28, 32, 36 };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc)        model_path  = argv[++i];
        else if ((a == "-i" || a == "--input") && i + 1 < argc)   corpus_path = argv[++i];
        else if ((a == "-o" || a == "--output") && i + 1 < argc)  out_path    = argv[++i];
        else if (a == "--seq-len" && i + 1 < argc)                seq_len     = std::atoi(argv[++i]);
        else if (a == "--max-seqs" && i + 1 < argc)               max_seqs    = std::atoi(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc)                  top_k       = std::atoi(argv[++i]);
        else if (a == "--top-e" && i + 1 < argc)                  top_e       = std::atoi(argv[++i]);
        else if (a == "--lora" && i + 1 < argc)                   lora_path   = argv[++i];
        else if (a == "--lora-scale" && i + 1 < argc)             lora_scale  = std::strtof(argv[++i], nullptr);
        else if (a == "--ngl" && i + 1 < argc)                    n_gpu_layers = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); usage(argv[0]); return 1; }
    }

    if (model_path.empty() || corpus_path.empty() || out_path.empty()) {
        usage(argv[0]);
        return 1;
    }

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    std::vector<llama_model_kv_override> kv_overrides;
    if (top_e > 0) {
        llama_model_kv_override ov = {};
        ov.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::snprintf(ov.key, sizeof(ov.key), "qwen4exp.expert_used_count");
        ov.val_i64 = top_e;
        kv_overrides.push_back(ov);
        llama_model_kv_override end_ov = {};
        kv_overrides.push_back(end_ov);
        mparams.kv_overrides = kv_overrides.data();
    }

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t       n_embd  = llama_model_n_embd(model);
    const int32_t       mask_tok = llama_vocab_mask(vocab) >= 0 ? llama_vocab_mask(vocab) : 248077;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) (seq_len + 64);
    cparams.n_batch         = (uint32_t) seq_len;
    cparams.n_ubatch        = (uint32_t) seq_len;
    cparams.n_seq_max       = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.offload_kqv     = true;
    cparams.no_perf         = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create llama_context\n");
        return 1;
    }

    llama_adapter_lora * lora = nullptr;
    if (!lora_path.empty()) {
        lora = llama_adapter_lora_init(model, lora_path.c_str());
        if (!lora) {
            std::fprintf(stderr, "Failed to load target LoRA: %s\n", lora_path.c_str());
            return 1;
        }
        llama_set_adapters_lora(ctx, &lora, 1, &lora_scale);
        std::fprintf(stderr, "Loaded target LoRA '%s' (scale=%.3f)\n", lora_path.c_str(), lora_scale);
    }

    // Enable exact DFlash2 target feature extraction (hc_mixed / attn_input at target_layers)
    if (!llama_set_embeddings_layer_inp_attn(ctx, true)) {
        std::fprintf(stderr, "Failed to enable attn_input layer_inp feature extraction\n");
        return 1;
    }
    for (int32_t lid : target_layers) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) lid, true);
    }

    // Read & tokenize corpus
    std::ifstream ifs(corpus_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open corpus: %s\n", corpus_path.c_str());
        return 1;
    }
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::vector<llama_token> all_toks(text.size() + 32);
    int32_t n_tok = llama_tokenize(vocab, text.data(), (int32_t) text.size(),
            all_toks.data(), (int32_t) all_toks.size(), true, true);
    if (n_tok < 0) {
        all_toks.resize((size_t) (-n_tok) + 16);
        n_tok = llama_tokenize(vocab, text.data(), (int32_t) text.size(),
                all_toks.data(), (int32_t) all_toks.size(), true, true);
    }
    all_toks.resize((size_t) std::max(0, n_tok));

    const int32_t avail_seqs = (int32_t) all_toks.size() / seq_len;
    const int32_t n_seqs     = std::min(max_seqs, avail_seqs);
    if (n_seqs <= 0) {
        std::fprintf(stderr, "Corpus too short: %d tokens < seq_len %d\n", n_tok, seq_len);
        return 1;
    }
    std::fprintf(stderr, "Harvesting %d sequences x %d tokens (%d total tok), n_vocab=%d, n_embd=%d, top_k=%d, top_e=%d\n",
            n_seqs, seq_len, n_seqs * seq_len, n_vocab, n_embd, top_k, top_e > 0 ? top_e : 8);

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open output: %s\n", out_path.c_str());
        return 1;
    }

    df2d_header hdr = {};
    std::memcpy(hdr.magic, "DF2D", 4);
    hdr.version   = 1;
    hdr.n_seqs    = (uint32_t) n_seqs;
    hdr.seq_len   = (uint32_t) seq_len;
    hdr.n_extract = (uint32_t) target_layers.size();
    hdr.n_embd    = (uint32_t) n_embd;
    hdr.top_k     = (uint32_t) top_k;
    hdr.n_vocab   = (uint32_t) n_vocab;
    hdr.mask_tok  = mask_tok;
    for (size_t k = 0; k < target_layers.size() && k < 8; ++k) {
        hdr.target_layers[k] = target_layers[k];
    }
    ofs.write((const char *) &hdr, sizeof(hdr));

    const size_t n_extract = target_layers.size();
    std::vector<ggml_fp16_t> hc_fp16((size_t) seq_len * n_extract * (size_t) n_embd);
    std::vector<int32_t>     tk_ids((size_t) seq_len * (size_t) top_k);
    std::vector<ggml_fp16_t> tk_val((size_t) seq_len * (size_t) top_k);
    std::vector<int32_t>     vocab_idx((size_t) n_vocab);
    std::iota(vocab_idx.begin(), vocab_idx.end(), 0);

    llama_batch batch = llama_batch_init(seq_len, 0, 1);

    auto t_all0 = std::chrono::steady_clock::now();
    for (int32_t s = 0; s < n_seqs; ++s) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const llama_token * seq_toks = all_toks.data() + (size_t) s * (size_t) seq_len;

        batch.n_tokens = seq_len;
        for (int32_t i = 0; i < seq_len; ++i) {
            batch.token[i]     = seq_toks[i];
            batch.pos[i]       = i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1; // extract logits at EVERY token position
        }

        const int rc = llama_decode(ctx, batch);
        if (rc != 0) {
            std::fprintf(stderr, "llama_decode failed rc=%d at seq %d\n", rc, s);
            return 1;
        }

        // Pack extracted hc_mixed features in [seq_len, n_extract, n_embd] FP16 layout
        for (size_t k = 0; k < n_extract; ++k) {
            const float * layer_f = llama_get_embeddings_layer_inp(ctx, (uint32_t) target_layers[k]);
            if (!layer_f) {
                std::fprintf(stderr, "Missing extracted layer_inp for layer %d\n", target_layers[k]);
                return 1;
            }
            for (int32_t i = 0; i < seq_len; ++i) {
                const float * src = layer_f + (size_t) i * (size_t) n_embd;
                ggml_fp16_t * dst = hc_fp16.data() + ((size_t) i * n_extract + k) * (size_t) n_embd;
                ggml_fp32_to_fp16_row(src, dst, n_embd);
            }
        }

        // Extract top-K teacher logits per token position (fast partial_sort on top-K)
        for (int32_t i = 0; i < seq_len; ++i) {
            const float * logits = llama_get_logits_ith(ctx, i);
            if (!logits) {
                std::fprintf(stderr, "Missing logits at seq=%d pos=%d\n", s, i);
                return 1;
            }
            // Fast 2-pass threshold + partial_sort (10x faster than full nth_element on 248K vocab!)
            float max_v = -1e30f;
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (logits[v] > max_v) max_v = logits[v];
            }
            float thresh = max_v - 10.0f;
            std::vector<int32_t> cands;
            cands.reserve(256);
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (logits[v] >= thresh) cands.push_back(v);
            }
            if ((int32_t) cands.size() < top_k) {
                cands = vocab_idx;
            }
            std::partial_sort(cands.begin(), cands.begin() + top_k, cands.end(),
                    [logits](int32_t a, int32_t b) { return logits[a] > logits[b]; });
            for (int32_t j = 0; j < top_k; ++j) {
                const int32_t id = cands[j];
                tk_ids[(size_t) i * (size_t) top_k + (size_t) j] = id;
                tk_val[(size_t) i * (size_t) top_k + (size_t) j] = ggml_fp32_to_fp16(logits[id]);
            }
        }

        ofs.write((const char *) seq_toks, (size_t) seq_len * sizeof(int32_t));
        ofs.write((const char *) hc_fp16.data(), hc_fp16.size() * sizeof(ggml_fp16_t));
        ofs.write((const char *) tk_ids.data(), tk_ids.size() * sizeof(int32_t));
        ofs.write((const char *) tk_val.data(), tk_val.size() * sizeof(ggml_fp16_t));

        if ((s + 1) % 8 == 0 || s + 1 == n_seqs) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
            std::fprintf(stderr, "  [%3d/%3d] harvested %d tokens in %.2fs (%.1f tok/s)\n",
                    s + 1, n_seqs, (s + 1) * seq_len, dt, (double) ((s + 1) * seq_len) / dt);
        }
    }

    ofs.flush();
    llama_batch_free(batch);
    if (lora) llama_adapter_lora_free(lora);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::fprintf(stderr, "Done! Wrote %s\n", out_path.c_str());
    return 0;
}
