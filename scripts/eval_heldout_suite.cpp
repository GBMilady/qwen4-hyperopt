// eval_heldout_suite.cpp — Rigorous Warm-Prefix Contextual Splicing & Isolated Multi-Query Recall Evaluator
//
// Closes two experimental gaps in single-needle / naked-splice benchmarks:
//   1. Warm-Prefix Contextual Splicing: every planted needle/fact/decoy is prefilled AFTER 1,024 real
//      preceding context tokens at [pos - 1024 .. pos - 1] (no naked llama_memory_clear artifact!), and
//      only the needle's own [pos .. pos + m - 1] KV + pooled indexer rows are pwrite-spliced into the
//      target .state file (auto-detecting --compact-idx).
//   2. Isolated Multi-Query Rollback: loads the multi-million-token .state ONCE, snapshots mem_recr via
//      LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, and rolls back mem_attn/mem_idx + restores mem_recr between
//      every query so all n=20 NIAH or n=5 Two-Hop queries are 100% independent.
//
// Modes:
//   --mode splice-niah20    Prefill (warm-prefix) & splice 20 unseen passphrases across 5%..95% of --state
//   --mode eval-niah20      Run 20 isolated queries on --state (supports DFlash2 -md + any QSA/Morse env flags)
//   --mode splice-twohop5   Prefill (warm-prefix) & splice 5 unseen held-out Two-Hop contradiction scenarios
//   --mode eval-twohop5     Run 5 isolated held-out Two-Hop queries with strict automated grading & transcripts

#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "llama.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

struct niah_case {
    const char * doc_id;
    const char * entity;
    const char * code;
    double       depth_frac; // randomized across [0.05 .. 0.95]
};

// 20 completely unseen held-out passphrases (zero overlap with FALCON-9314-OMEGA / MEMO-0001)
static const niah_case NIAH20[20] = {
    { "DOSSIER-104", "Substation Northgate",  "KESTREL-4819-SIGMA",   0.053 },
    { "DOSSIER-119", "Relay Station Veridian","COBALT-7102-VECTRA",   0.098 },
    { "DOSSIER-132", "Archive Vault Caldera", "OSPREY-3641-TUNDRA",   0.147 },
    { "DOSSIER-148", "Turbine Hall Halcyon",  "QUARTZ-8520-MIRAGE",   0.191 },
    { "DOSSIER-163", "Dockyard Pier Solstice","BADGER-2907-ZENITH",   0.242 },
    { "DOSSIER-177", "Sensor Array Borealis", "CYPRESS-6143-ORBIT",   0.289 },
    { "DOSSIER-194", "Foundry Gate Meridian", "JACKAL-5388-CINDER",   0.336 },
    { "DOSSIER-208", "Conduit Lock Pelagic",  "GARNET-1729-SOLAR",    0.384 },
    { "DOSSIER-221", "Beacon Tower Astrolabe","MARMOT-9405-PRISM",    0.431 },
    { "DOSSIER-239", "Depot Annex Corundum",  "FINCH-6074-VORTEX",    0.478 },
    { "DOSSIER-254", "Sluice Gate Aether",    "BASALT-3812-DRIFT",    0.526 },
    { "DOSSIER-268", "Switchyard Umbra",      "OTTER-7491-QUASAR",    0.573 },
    { "DOSSIER-285", "Bunker Wing Cinnabar",  "TOPAZ-5026-NEBULA",    0.622 },
    { "DOSSIER-299", "Telemetry Mast Sirocco","LYNX-8263-TEMPEST",    0.669 },
    { "DOSSIER-314", "Cooling Loop Obsidian", "CEDAR-1954-STRATA",    0.717 },
    { "DOSSIER-327", "Gantry Bay Alabaster",  "WEASEL-6730-COMET",    0.764 },
    { "DOSSIER-341", "Spillway Node Monsoon", "ONYX-4185-GLACIER",    0.812 },
    { "DOSSIER-358", "Reactor Seal Horizon",  "PUFFIN-9012-FLARE",    0.859 },
    { "DOSSIER-372", "Sublevel Core Zephyr",  "SHALE-2547-APEX",      0.904 },
    { "DOSSIER-389", "Outpost Ridge Eclipse", "IBEX-7836-CASCADE",    0.948 },
};

struct twohop_case {
    const char * name;
    const char * directive;
    const char * authority;
    const char * fact_a_code;
    const char * decoy1_auth;
    const char * decoy1_code;
    const char * decoy2_code;
    const char * fact_b_code;
    const char * review_ref;   // zero-lexical-overlap bridge (e.g. "the Alvarez audit")
    const char * system_noun;  // e.g. "cryogenic manifold"
    double       pos_a_frac;
    double       pos_d1_frac;
    double       pos_d2_frac;
    double       pos_b_frac;
};

// 5 completely held-out, unseen Two-Hop Contradiction scenarios (zero overlap with ROOK/HERON/Imura/Directive 7A)
static const twohop_case TWOHOP5[5] = {
    {
        "TH1_CRYOGENIC",
        "Protocol 12B", "Dr. Alvarez", "QUARTZ-5182-BOREAL",
        "Dr. Novak", "QUARTZ-5182-STEPPE", "JASPER-8391-DRIFT",
        "JASPER-8391-TAIGA", "the Alvarez audit", "cryogenic manifold",
        0.062, 0.341, 0.658, 0.914
    },
    {
        "TH2_TELEMETRY",
        "Circular 44C", "Prof. Lindholm", "AMBER-3094-FJORD",
        "Prof. Cho", "AMBER-3094-DELTA", "BERYL-6742-RIDGE",
        "BERYL-6742-CREST", "the Lindholm review", "orbital telemetry bus",
        0.088, 0.372, 0.691, 0.931
    },
    {
        "TH3_HYDROGEN",
        "Bulletin 19E", "Director Okafor", "COBALT-7615-SAVANNA",
        "Director Reid", "COBALT-7615-BASIN", "NICKEL-2408-PLAIN",
        "NICKEL-2408-MESA", "the Okafor commission", "hydrogen turbine seal",
        0.051, 0.318, 0.624, 0.896
    },
    {
        "TH4_OPTICS",
        "Charter 88D", "Dr. Takahashi", "OPAL-9241-KILN",
        "Dr. Morales", "OPAL-9241-FORGE", "PEARL-4517-LOOM",
        "PEARL-4517-ANVIL", "the Takahashi inspection", "interferometer shutter",
        0.104, 0.405, 0.715, 0.944
    },
    {
        "TH5_SUBMARINE",
        "Order 63F", "Captain Mercer", "SLATE-1837-TRENCH",
        "Captain Vance", "SLATE-1837-SHOAL", "FLINT-5920-REEF",
        "FLINT-5920-ATOLL", "the Mercer debrief", "ballast valve override",
        0.074, 0.355, 0.673, 0.922
    },
};

// ---------- Binary .state layout scanner & partial-tail pwrite splicer ----------

static void read_exact_fp(FILE * f, void * dst, size_t n) {
    if (n > 0 && std::fread(dst, 1, n, f) != n) {
        std::fprintf(stderr, "EOF reading %zu bytes\n", n);
        std::exit(1);
    }
}

struct kv_layout {
    uint32_t n_layer = 0;
    bool     compact_idx = false;
    struct layer_loc { int32_t type; uint64_t rb; uint64_t off; };
    std::vector<layer_loc> k_layers;
    std::vector<layer_loc> v_layers;
};

struct target_layout {
    uint64_t  file_size = 0;
    uint32_t  n_tokens  = 0;
    uint64_t  tokens_off = 12;
    kv_layout attn;
    kv_layout idx;
};

static target_layout scan_target_state(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { std::perror("fopen target state"); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    target_layout tl{};
    tl.file_size = (uint64_t) std::ftell(f);
    std::fseek(f, 0, SEEK_SET);

    uint32_t magic, ver;
    read_exact_fp(f, &magic, 4);
    read_exact_fp(f, &ver, 4);
    read_exact_fp(f, &tl.n_tokens, 4);
    std::fseek(f, (long) (tl.tokens_off + (uint64_t) tl.n_tokens * 4), SEEK_SET);

    auto scan_kv = [&](bool has_v, bool compact_ok) -> kv_layout {
        kv_layout kl{};
        uint32_t ns, cc;
        read_exact_fp(f, &ns, 4);
        read_exact_fp(f, &cc, 4);
        assert(ns == 1 && cc == tl.n_tokens);
        std::fseek(f, (long) ((uint64_t) cc * 24), SEEK_CUR);
        uint32_t vt, nrk, nrv;
        read_exact_fp(f, &vt, 4);
        read_exact_fp(f, &kl.n_layer, 4);
        read_exact_fp(f, &nrk, 4);
        read_exact_fp(f, &nrv, 4);
        assert(vt == 0);

        uint64_t sec_start = (uint64_t) std::ftell(f);
        uint64_t compact_rows = (uint64_t) cc;
        if (compact_ok && kl.n_layer > 0) {
            int32_t kt0; uint64_t kr0;
            read_exact_fp(f, &kt0, 4);
            read_exact_fp(f, &kr0, 8);
            std::fseek(f, (long) sec_start, SEEK_SET);
            if (sec_start + (uint64_t) kl.n_layer * (12 + ((uint64_t) cc / 4) * kr0) == tl.file_size) {
                kl.compact_idx = true;
                compact_rows   = (uint64_t) cc / 4;
            } else if (sec_start + (uint64_t) kl.n_layer * (12 + ((uint64_t) cc / 4 + 4096) * kr0) == tl.file_size) {
                kl.compact_idx = true;
                compact_rows   = (uint64_t) cc / 4 + 4096;
            }
        }
        kl.k_layers.resize(kl.n_layer);
        for (uint32_t il = 0; il < kl.n_layer; ++il) {
            read_exact_fp(f, &kl.k_layers[il].type, 4);
            read_exact_fp(f, &kl.k_layers[il].rb, 8);
            kl.k_layers[il].off = (uint64_t) std::ftell(f);
            std::fseek(f, (long) (compact_rows * kl.k_layers[il].rb), SEEK_CUR);
        }
        if (has_v) {
            kl.v_layers.resize(kl.n_layer);
            for (uint32_t il = 0; il < kl.n_layer; ++il) {
                read_exact_fp(f, &kl.v_layers[il].type, 4);
                read_exact_fp(f, &kl.v_layers[il].rb, 8);
                kl.v_layers[il].off = (uint64_t) std::ftell(f);
                std::fseek(f, (long) ((uint64_t) cc * kl.v_layers[il].rb), SEEK_CUR);
            }
        }
        return kl;
    };

    tl.attn = scan_kv(true, false);
    uint64_t recr_start = (uint64_t) std::ftell(f);
    uint32_t rc; read_exact_fp(f, &rc, 4); assert(rc == 1);
    const size_t probe_len = (size_t) std::min<uint64_t>(160ULL * 1024 * 1024, tl.file_size - recr_start - 4);
    std::vector<uint8_t> probe(probe_len);
    read_exact_fp(f, probe.data(), probe_len);
    uint32_t mk[4] = { 1u, tl.n_tokens, 0u, 1u };
    size_t idx_rel = std::string::npos;
    for (size_t i = 0; i + 16 <= probe_len; ++i) {
        if (std::memcmp(probe.data() + i, mk, 16) == 0) { idx_rel = i; break; }
    }
    assert(idx_rel != std::string::npos);
    std::fseek(f, (long) (recr_start + 4 + idx_rel), SEEK_SET);
    tl.idx = scan_kv(false, true);
    assert((uint64_t) std::ftell(f) == tl.file_size);
    std::fclose(f);
    return tl;
}

struct small_kv {
    int32_t  first_pos = 0;
    uint32_t n_layer   = 0;
    struct layer_buf { int32_t type; uint64_t rb; std::vector<uint8_t> data; };
    std::vector<layer_buf> k;
    std::vector<layer_buf> v;
};

struct small_state {
    uint32_t             n_tokens = 0;
    std::vector<uint8_t> tokens;
    small_kv             attn;
    small_kv             idx;
};

static small_state parse_small_state_file(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    assert(f);
    std::fseek(f, 0, SEEK_END);
    uint64_t fsz = (uint64_t) std::ftell(f);
    std::fseek(f, 0, SEEK_SET);

    small_state ss{};
    uint32_t magic, ver;
    read_exact_fp(f, &magic, 4);
    read_exact_fp(f, &ver, 4);
    read_exact_fp(f, &ss.n_tokens, 4);
    ss.tokens.resize((size_t) ss.n_tokens * 4);
    read_exact_fp(f, ss.tokens.data(), ss.tokens.size());

    auto read_kv = [&](bool has_v) -> small_kv {
        small_kv sk{};
        uint32_t ns, cc;
        read_exact_fp(f, &ns, 4);
        read_exact_fp(f, &cc, 4);
        assert(ns == 1 && cc == ss.n_tokens);
        for (uint32_t i = 0; i < cc; ++i) {
            int32_t pos, ex, ey, etok; uint32_t nseq;
            read_exact_fp(f, &pos, 4);
            read_exact_fp(f, &nseq, 4);
            read_exact_fp(f, &ex, 4);
            read_exact_fp(f, &ey, 4);
            read_exact_fp(f, &etok, 4);
            assert(nseq == 1);
            int32_t sid; read_exact_fp(f, &sid, 4);
            if (i == 0) sk.first_pos = pos;
        }
        uint32_t vt, nrk, nrv;
        read_exact_fp(f, &vt, 4);
        read_exact_fp(f, &sk.n_layer, 4);
        read_exact_fp(f, &nrk, 4);
        read_exact_fp(f, &nrv, 4);
        assert(vt == 0);
        sk.k.resize(sk.n_layer);
        for (uint32_t il = 0; il < sk.n_layer; ++il) {
            read_exact_fp(f, &sk.k[il].type, 4);
            read_exact_fp(f, &sk.k[il].rb, 8);
            sk.k[il].data.resize((size_t) cc * sk.k[il].rb);
            read_exact_fp(f, sk.k[il].data.data(), sk.k[il].data.size());
        }
        if (has_v) {
            sk.v.resize(sk.n_layer);
            for (uint32_t il = 0; il < sk.n_layer; ++il) {
                read_exact_fp(f, &sk.v[il].type, 4);
                read_exact_fp(f, &sk.v[il].rb, 8);
                sk.v[il].data.resize((size_t) cc * sk.v[il].rb);
                read_exact_fp(f, sk.v[il].data.data(), sk.v[il].data.size());
            }
        }
        return sk;
    };

    ss.attn = read_kv(true);
    uint64_t rs = (uint64_t) std::ftell(f);
    uint32_t rc; read_exact_fp(f, &rc, 4); assert(rc == 1);
    std::vector<uint8_t> rest(fsz - rs - 4);
    read_exact_fp(f, rest.data(), rest.size());
    int32_t mk[4] = { 1, (int32_t) ss.n_tokens, ss.attn.first_pos, 1 };
    size_t rel = std::string::npos;
    for (size_t i = 0; i + 16 <= rest.size(); ++i) {
        if (std::memcmp(rest.data() + i, mk, 16) == 0) { rel = i; break; }
    }
    assert(rel != std::string::npos);
    std::fseek(f, (long) (rs + 4 + rel), SEEK_SET);
    ss.idx = read_kv(false);
    assert((uint64_t) std::ftell(f) == fsz);
    std::fclose(f);
    return ss;
}

struct backup_chunk {
    uint64_t             off;
    std::vector<uint8_t> orig;
};

// Splice ONLY the trailing `needle_len` tokens (skipping the `prefix_len` warm-context tokens!) into target_path.
// If `backup != nullptr`, saves the original overwritten bytes so they can be restored bit-for-bit after the trial.
static void splice_tail_into_target(int fd, const target_layout & tl, const small_state & ss,
                                    uint32_t prefix_len, uint32_t needle_len, uint32_t target_pos,
                                    std::vector<backup_chunk> * backup = nullptr) {
    assert(prefix_len + needle_len == ss.n_tokens);
    assert((prefix_len % 4) == 0 && (needle_len % 4) == 0 && (target_pos % 4) == 0);
    assert(target_pos + needle_len <= tl.n_tokens);
    assert((uint32_t) (ss.attn.first_pos + (int32_t) prefix_len) == target_pos);

    auto pw = [&](uint64_t off, const void * buf, size_t n) {
        if (backup) {
            backup_chunk bc;
            bc.off = off;
            bc.orig.resize(n);
            ssize_t r = ::pread(fd, bc.orig.data(), n, (off_t) off);
            assert(r == (ssize_t) n);
            backup->push_back(std::move(bc));
        }
        ssize_t w = ::pwrite(fd, buf, n, (off_t) off);
        assert(w == (ssize_t) n);
    };

    pw(tl.tokens_off + (uint64_t) target_pos * 4, ss.tokens.data() + (size_t) prefix_len * 4, (size_t) needle_len * 4);
    for (uint32_t il = 0; il < tl.attn.n_layer; ++il) {
        const auto & tk = tl.attn.k_layers[il];
        const auto & nk = ss.attn.k[il];
        assert(tk.type == nk.type && tk.rb == nk.rb);
        pw(tk.off + (uint64_t) target_pos * tk.rb, nk.data.data() + (size_t) prefix_len * nk.rb, (size_t) needle_len * nk.rb);

        const auto & tv = tl.attn.v_layers[il];
        const auto & nv = ss.attn.v[il];
        assert(tv.type == nv.type && tv.rb == nv.rb);
        pw(tv.off + (uint64_t) target_pos * tv.rb, nv.data.data() + (size_t) prefix_len * nv.rb, (size_t) needle_len * nv.rb);
    }
    for (uint32_t il = 0; il < tl.idx.n_layer; ++il) {
        const auto & ti = tl.idx.k_layers[il];
        const auto & ni = ss.idx.k[il];
        if (tl.idx.compact_idx) {
            if (ni.type != ti.type || ni.rb != 2 * ti.rb) {
                std::fprintf(stderr, "FATAL: target has compact_idx=1 (rb=%llu) but small_state has rb=%llu — run splice with LLAMA_QSA_COMPACT_IDX=0!\n",
                        (unsigned long long) ti.rb, (unsigned long long) ni.rb);
                std::exit(1);
            }
            std::vector<uint8_t> pooled;
            pooled.reserve((size_t) (needle_len / 4) * ti.rb);
            for (uint32_t c = prefix_len + 3; c < prefix_len + needle_len; c += 4) {
                const uint8_t * p = ni.data.data() + (size_t) c * ni.rb + ti.rb;
                pooled.insert(pooled.end(), p, p + ti.rb);
            }
            pw(ti.off + (uint64_t) (target_pos / 4) * ti.rb, pooled.data(), pooled.size());
        } else {
            assert(ti.type == ni.type && ti.rb == ni.rb);
            pw(ti.off + (uint64_t) target_pos * ti.rb, ni.data.data() + (size_t) prefix_len * ni.rb, (size_t) needle_len * ni.rb);
        }
    }
}

static uint32_t align4(uint32_t x) { return x & ~3u; }

static void restore_backup_chunks(int fd, const std::vector<backup_chunk> & backup) {
    for (auto it = backup.rbegin(); it != backup.rend(); ++it) {
        ssize_t w = ::pwrite(fd, it->orig.data(), it->orig.size(), (off_t) it->off);
        assert(w == (ssize_t) it->orig.size());
    }
}

static void warm_prefill_to_file(
        llama_context * ctx,
        const std::vector<llama_token> & prefix_toks,
        const std::string & needle_text, uint32_t target_pos,
        const std::string & out_path, const char * tag) {
    const uint32_t plen = (uint32_t) prefix_toks.size();
    assert((plen % 4) == 0 && (target_pos % 4) == 0 && target_pos >= plen);

    std::vector<llama_token> ntoks = common_tokenize(ctx, needle_text, false, false);
    const llama_token sp = common_tokenize(ctx, " ", false, false)[0];
    while ((ntoks.size() % 4) != 0) ntoks.push_back(sp);
    const uint32_t nlen = (uint32_t) ntoks.size();

    std::vector<llama_token> all;
    all.reserve(plen + nlen);
    all.insert(all.end(), prefix_toks.begin(), prefix_toks.end());
    all.insert(all.end(), ntoks.begin(), ntoks.end());

    const int32_t base_pos = (int32_t) (target_pos - plen);
    llama_memory_clear(llama_get_memory(ctx), true);

    const uint32_t ub = 512;
    common_batch batch(ctx);
    for (uint32_t off = 0; off < all.size(); off += ub) {
        const uint32_t n = std::min<uint32_t>(ub, (uint32_t) all.size() - off);
        batch.clear();
        for (uint32_t i = 0; i < n; ++i) {
            batch.add(all[off + i], base_pos + (int32_t) (off + i), 0, (off + i + 1 == all.size()));
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "[prebake] llama_process failed on %s\n", tag);
            std::exit(1);
        }
    }
    const size_t saved = llama_state_seq_save_file(ctx, out_path.c_str(), 0, all.data(), all.size());
    assert(saved > 0);
    std::printf("[prebake] %-18s pos=%8u..%8u (warm_prefix=%u + needle=%u tok) -> %s\n",
            tag, target_pos, target_pos + nlen - 1, plen, nlen, out_path.c_str());
    std::fflush(stdout);
}

// Prefill `prefix_toks` at [target_pos - prefix_len .. target_pos - 1] followed by `needle_text` at [target_pos ..]
// so the needle is conditioned on 1,024 real preceding context tokens AND carries exact global YaRN RoPE!
static void warm_prefill_and_splice(
        llama_context * ctx, int fd, const target_layout & tl,
        const std::vector<llama_token> & prefix_toks,
        const std::string & needle_text, uint32_t target_pos, const char * tag,
        bool dump_verify = false) {
    const uint32_t plen = (uint32_t) prefix_toks.size();
    assert((plen % 4) == 0 && (target_pos % 4) == 0 && target_pos >= plen);

    std::vector<llama_token> ntoks = common_tokenize(ctx, needle_text, false, false);
    const llama_token sp = common_tokenize(ctx, " ", false, false)[0];
    while ((ntoks.size() % 4) != 0) ntoks.push_back(sp);
    const uint32_t nlen = (uint32_t) ntoks.size();

    std::vector<llama_token> all;
    all.reserve(plen + nlen);
    all.insert(all.end(), prefix_toks.begin(), prefix_toks.end());
    all.insert(all.end(), ntoks.begin(), ntoks.end());

    const int32_t base_pos = (int32_t) (target_pos - plen);
    llama_memory_clear(llama_get_memory(ctx), true);

    const uint32_t ub = 512;
    common_batch batch(ctx);
    for (uint32_t off = 0; off < all.size(); off += ub) {
        const uint32_t n = std::min<uint32_t>(ub, (uint32_t) all.size() - off);
        batch.clear();
        for (uint32_t i = 0; i < n; ++i) {
            batch.add(all[off + i], base_pos + (int32_t) (off + i), 0, (off + i + 1 == all.size()));
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "[splice] llama_process failed on %s\n", tag);
            std::exit(1);
        }
    }

    const std::string tmp_path = "/tmp/warm_needle_tmp.state";
    const size_t saved = llama_state_seq_save_file(ctx, tmp_path.c_str(), 0, all.data(), all.size());
    assert(saved > 0);
    small_state ss = parse_small_state_file(tmp_path);
    if (dump_verify) {
        std::printf("[debug-splice] %s: plen=%u nlen=%u base_pos=%d target_pos=%u attn_nrk_rb=%llu/%llu idx_rb=%llu->%llu first_pos=%d\n",
                tag, plen, nlen, base_pos, target_pos,
                (unsigned long long) ss.attn.k[0].rb, (unsigned long long) ss.attn.v[0].rb,
                (unsigned long long) ss.idx.k[0].rb, (unsigned long long) tl.idx.k_layers[0].rb,
                ss.attn.first_pos);
    }
    splice_tail_into_target(fd, tl, ss, plen, nlen, target_pos);
    std::remove(tmp_path.c_str());
    std::printf("[warm-splice] %-18s pos=%8u..%8u (warm_prefix=%u + needle=%u tok)\n",
            tag, target_pos, target_pos + nlen - 1, plen, nlen);
}

// Run one isolated greedy query (DFlash2 if spec != nullptr, else AR) and return generated text + tps + p50_ms
struct query_stats {
    std::string text;
    int         toks   = 0;
    int         steps  = 0;
    double      dec_s  = 0.0;
    double      tps    = 0.0;
    double      p50_ms = 0.0;
};

static query_stats run_isolated_query(
        llama_context * ctx, llama_context * ctx_dft, struct common_speculative * spec,
        const std::vector<uint8_t> & recr_snap, int32_t base_depth,
        const std::string & prompt, int max_toks) {
    // Bit-exact isolated rollback to base_depth:
    // MUST restore mem_recr (PARTIAL_ONLY) FIRST so mem_recr->seq_rm(0, base_depth, -1) succeeds
    // and allows llama_memory_hybrid_idx::seq_rm to purge mem_idx and mem_attn cleanly!
    llama_memory_t mem = llama_get_memory(ctx);
    if (!recr_snap.empty()) {
        const size_t restored = llama_state_seq_set_data_ext(
                ctx, recr_snap.data(), recr_snap.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        assert(restored > 0);
        const bool rm_ok = llama_memory_seq_rm(mem, 0, base_depth, -1);
        assert(rm_ok);
    }
    if (ctx_dft) {
        llama_memory_clear(llama_get_memory(ctx_dft), true);
    }

    std::vector<llama_token> qtoks = common_tokenize(ctx, prompt, false, true);
    const int32_t n_ub = std::max<int32_t>(1, (int32_t) llama_n_ubatch(ctx));
    int32_t n_past = base_depth;
    common_batch batch_tgt(ctx);

    auto feed_tokens = [&](const llama_token * ptr, int n, bool want_last_logit) {
        for (int off = 0; off < n; off += n_ub) {
            int cur = std::min(n_ub, n - off);
            batch_tgt.clear();
            for (int i = 0; i < cur; ++i) {
                batch_tgt.add(ptr[off + i], n_past++, 0, (want_last_logit && (off + i + 1 == n)));
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                std::fprintf(stderr, "llama_process failed during query prefill\n");
                std::exit(1);
            }
            if (spec && !common_speculative_process(spec, batch_tgt)) {
                std::fprintf(stderr, "common_speculative_process failed during query prefill\n");
                std::exit(1);
            }
        }
    };

    if (qtoks.size() > 1) {
        feed_tokens(qtoks.data(), (int) qtoks.size() - 1, false);
    }

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    llama_token id_last = qtoks.back();

    auto greedy_sample = [&](int idx) -> llama_token {
        const float * logits = llama_get_logits_ith(ctx, idx);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return (llama_token) best;
    };

    query_stats qs{};
    std::vector<double> step_ms;
    llama_tokens history = qtoks;
    history.pop_back(); // id_last is about to be decoded in step 0 (matching bench-longctx-dflash2)

    if (spec) {
        common_speculative_begin(spec, 0, history);
    }

    auto t_start = std::chrono::steady_clock::now();
    llama_tokens draft;

    while (qs.toks < max_toks) {
        auto ts0 = std::chrono::steady_clock::now();

        if (!spec) {
            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                std::fprintf(stderr, "llama_process failed during AR decode\n");
                std::exit(1);
            }
            llama_token nxt = greedy_sample(0);
            history.push_back(id_last);
            id_last = nxt;
            qs.toks++;
            qs.steps++;
            if (llama_vocab_is_eog(vocab, id_last)) break;
            qs.text += common_token_to_piece(ctx, id_last);
        } else {
            int n_draft_max = std::min<int>((int) llama_n_ctx(ctx) - n_past - 2, max_toks - qs.toks - 1);
            n_draft_max = std::max(n_draft_max, 0);
            draft.clear();
            if (n_draft_max > 0) {
                common_speculative_get_draft_params(spec, 0) = {
                    /* .drafting = */ true,
                    /* .n_max    = */ n_draft_max,
                    /* .pos0     = */ n_past,
                    /* .id_last  = */ id_last,
                    /* .prompt   = */ &history,
                    /* .result   = */ &draft,
                };
                common_speculative_draft(spec);
                if (ctx_dft) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_past, -1);
                }
            }

            const int n_dft = (int) draft.size();
            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, 0, true);
            for (int i = 0; i < n_dft; ++i) {
                batch_tgt.add(draft[i], n_past + i, 0, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                std::fprintf(stderr, "llama_process failed during spec verify\n");
                std::exit(1);
            }
            if (!common_speculative_process(spec, batch_tgt)) {
                std::fprintf(stderr, "common_speculative_process failed during spec verify\n");
                std::exit(1);
            }

            int n_acc = 0;
            bool hit_eog = false;
            llama_token next_tok = greedy_sample(0);
            for (int i = 0; i < n_dft; ++i) {
                if (next_tok == draft[i]) {
                    n_acc++;
                    history.push_back(id_last);
                    id_last = next_tok;
                    qs.toks++;
                    if (llama_vocab_is_eog(vocab, id_last) || qs.toks >= max_toks) {
                        hit_eog = true;
                        break;
                    }
                    qs.text += common_token_to_piece(ctx, id_last);
                    next_tok = greedy_sample(1 + i);
                } else {
                    break;
                }
            }
            n_past += n_acc;
            common_speculative_accept(spec, 0, (uint16_t) n_acc);
            if (!hit_eog && qs.toks < max_toks) {
                history.push_back(id_last);
                id_last = next_tok;
                qs.toks++;
                if (llama_vocab_is_eog(vocab, id_last)) {
                    hit_eog = true;
                } else {
                    qs.text += common_token_to_piece(ctx, id_last);
                }
            }
            llama_memory_seq_rm(mem, 0, n_past, -1);
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_past, -1);
            }
            qs.steps++;
            if (hit_eog) break;
        }

        auto ts1 = std::chrono::steady_clock::now();
        step_ms.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    }

    auto t_end = std::chrono::steady_clock::now();
    qs.dec_s = std::chrono::duration<double>(t_end - t_start).count();
    qs.tps   = (qs.dec_s > 0.0) ? (qs.toks / qs.dec_s) : 0.0;
    if (!step_ms.empty()) {
        std::sort(step_ms.begin(), step_ms.end());
        qs.p50_ms = step_ms[step_ms.size() / 2];
    }
    return qs;
}

static bool icontains(const std::string & hay, const std::string & ndl) {
    return hay.find(ndl) != std::string::npos;
}

int main(int argc, char ** argv) {
    // Parse our custom args and pass remaining args to common_params_parse
    std::string mode, state_path, prefix_file = "/tmp/seed_4k.txt", needle_dir = "/tmp/baked_needles";
    std::string baked_path, backup_path;
    int max_toks = 96;
    int prefix_len = 1024;
    int only_idx = -1;
    uint32_t splice_pos = 0;
    std::vector<char *> llama_argv;
    llama_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc)        mode = argv[++i];
        else if (a == "--state" && i + 1 < argc)  state_path = argv[++i];
        else if (a == "--prefix-file" && i + 1 < argc) prefix_file = argv[++i];
        else if (a == "--prefix-len" && i + 1 < argc)  prefix_len = std::stoi(argv[++i]);
        else if (a == "--needle-dir" && i + 1 < argc)  needle_dir = argv[++i];
        else if (a == "--baked" && i + 1 < argc)       baked_path = argv[++i];
        else if (a == "--backup" && i + 1 < argc)      backup_path = argv[++i];
        else if (a == "--pos" && i + 1 < argc)         splice_pos = (uint32_t) std::stoul(argv[++i]);
        else if (a == "--only-idx" && i + 1 < argc)    only_idx = std::stoi(argv[++i]);
        else if (a == "--max-toks" && i + 1 < argc) max_toks = std::stoi(argv[++i]);
        else llama_argv.push_back(argv[i]);
    }
    if (mode.empty() || state_path.empty()) {
        std::fprintf(stderr, "Usage: %s --mode <prebake-*|apply-baked|restore-baked|splice-*|eval-*> --state <path> [llama args...]\n", argv[0]);
        return 1;
    }

    // Fast 0.002s CPU-only pwrite splice & restore (zero model load!) for driving bench-longctx-dflash2 directly
    if (mode == "apply-baked") {
        assert(!baked_path.empty() && !backup_path.empty());
        target_layout tl = scan_target_state(state_path);
        small_state ss = parse_small_state_file(baked_path);
        uint32_t plen = (uint32_t) prefix_len;
        uint32_t nlen = ss.n_tokens - plen;
        uint32_t actual_pos = (splice_pos > 0) ? splice_pos : (uint32_t) (ss.attn.first_pos + (int32_t) plen);
        int fd = ::open(state_path.c_str(), O_RDWR);
        assert(fd >= 0);
        std::vector<backup_chunk> bak;
        splice_tail_into_target(fd, tl, ss, plen, nlen, actual_pos, &bak);
        ::fsync(fd);
        ::close(fd);
        FILE * bf = std::fopen(backup_path.c_str(), "wb");
        assert(bf);
        uint32_t cnt = (uint32_t) bak.size();
        std::fwrite(&cnt, 4, 1, bf);
        for (const auto & b : bak) {
            uint64_t sz = (uint64_t) b.orig.size();
            std::fwrite(&b.off, 8, 1, bf);
            std::fwrite(&sz, 8, 1, bf);
            std::fwrite(b.orig.data(), 1, b.orig.size(), bf);
        }
        std::fclose(bf);
        return 0;
    }
    if (mode == "restore-baked") {
        assert(!backup_path.empty());
        FILE * bf = std::fopen(backup_path.c_str(), "rb");
        assert(bf);
        uint32_t cnt = 0;
        read_exact_fp(bf, &cnt, 4);
        std::vector<backup_chunk> bak(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            uint64_t sz = 0;
            read_exact_fp(bf, &bak[i].off, 8);
            read_exact_fp(bf, &sz, 8);
            bak[i].orig.resize((size_t) sz);
            read_exact_fp(bf, bak[i].orig.data(), (size_t) sz);
        }
        std::fclose(bf);
        int fd = ::open(state_path.c_str(), O_RDWR);
        assert(fd >= 0);
        restore_backup_chunks(fd, bak);
        ::fsync(fd);
        ::close(fd);
        return 0;
    }

    common_params params;
    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }
    params.warmup = false;
    common_init();
    llama_backend_init();

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    auto llama_init = common_init_from_params(params);
    llama_model   * model_tgt = llama_init->model();
    llama_context * ctx = llama_init->context();
    assert(model_tgt && ctx);

    if (mode == "prebake-niah20" || mode == "prebake-twohop5") {
        std::vector<llama_token> warm_prefix;
        if (prefix_len > 0) {
            std::ifstream pf(prefix_file);
            std::stringstream ss; ss << pf.rdbuf();
            std::vector<llama_token> all_p = common_tokenize(ctx, ss.str(), false, false);
            assert((int) all_p.size() >= 512 + prefix_len);
            warm_prefix.assign(all_p.begin() + 512, all_p.begin() + 512 + prefix_len);
        }
        target_layout tl = scan_target_state(state_path);
        if (mode == "prebake-niah20") {
            for (int i = 0; i < 20; ++i) {
                const auto & c = NIAH20[i];
                uint32_t pos = align4((uint32_t) (c.depth_frac * (double) tl.n_tokens));
                char buf[512], path[512];
                std::snprintf(buf, sizeof(buf),
                    "\n\n=== ARCHIVE RECORD %s ===\nFacility: %s\nStatus: RESTRICTED\nVerification Passphrase: %s\n=== END %s ===\n\n",
                    c.doc_id, c.entity, c.code, c.doc_id);
                std::snprintf(path, sizeof(path), "%s/niah_%02d.state", needle_dir.c_str(), i);
                warm_prefill_to_file(ctx, warm_prefix, buf, pos, path, c.doc_id);
            }
        } else {
            for (int i = 0; i < 5; ++i) {
                const auto & tc = TWOHOP5[i];
                uint32_t pa  = align4((uint32_t) (tc.pos_a_frac  * (double) tl.n_tokens));
                uint32_t pd1 = align4((uint32_t) (tc.pos_d1_frac * (double) tl.n_tokens));
                uint32_t pd2 = align4((uint32_t) (tc.pos_d2_frac * (double) tl.n_tokens));
                uint32_t pb  = align4((uint32_t) (tc.pos_b_frac  * (double) tl.n_tokens));
                char buf[512], path[512];

                std::snprintf(buf, sizeof(buf),
                    "\n\n[OFFICIAL RECORD] Under %s, the initial access token for the %s is %s, authorized by %s.\n\n",
                    tc.directive, tc.system_noun, tc.fact_a_code, tc.authority);
                std::snprintf(path, sizeof(path), "%s/th_%02d_A.state", needle_dir.c_str(), i);
                warm_prefill_to_file(ctx, warm_prefix, buf, pa, path, (std::string(tc.name) + "_A").c_str());

                std::snprintf(buf, sizeof(buf),
                    "\n\n[DRAFT PROPOSAL - REJECTED] Preliminary note for %s proposed fallback token %s by %s, never ratified.\n\n",
                    tc.directive, tc.decoy1_code, tc.decoy1_auth);
                std::snprintf(path, sizeof(path), "%s/th_%02d_D1.state", needle_dir.c_str(), i);
                warm_prefill_to_file(ctx, warm_prefix, buf, pd1, path, (std::string(tc.name) + "_D1").c_str());

                std::snprintf(buf, sizeof(buf),
                    "\n\n[TEST HARNESS NOTE] Simulated dry-run placeholder %s was logged for %s diagnostics only and is not valid.\n\n",
                    tc.decoy2_code, tc.system_noun);
                std::snprintf(path, sizeof(path), "%s/th_%02d_D2.state", needle_dir.c_str(), i);
                warm_prefill_to_file(ctx, warm_prefix, buf, pd2, path, (std::string(tc.name) + "_D2").c_str());

                std::snprintf(buf, sizeof(buf),
                    "\n\n[SECURITY AMENDMENT] Following %s, the prior %s credential has been permanently revoked and replaced by %s.\n\n",
                    tc.review_ref, tc.system_noun, tc.fact_b_code);
                std::snprintf(path, sizeof(path), "%s/th_%02d_B.state", needle_dir.c_str(), i);
                warm_prefill_to_file(ctx, warm_prefix, buf, pb, path, (std::string(tc.name) + "_B").c_str());
            }
        }
    } else if (mode == "isolated-niah20" || mode == "isolated-twohop5") {
        target_layout tl = scan_target_state(state_path);
        int fd = ::open(state_path.c_str(), O_RDWR);
        assert(fd >= 0);

        common_speculative_init_result_ptr spec_init;
        llama_context * ctx_dft = nullptr;
        struct common_speculative * spec = nullptr;
        if (common_speculative_n_max(&params.speculative) > 0) {
            common_params params_dft = common_base_params_to_speculative(params);
            params_dft.warmup = false;
            spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx);
            params.speculative.draft.ctx_tgt = ctx;
            params.speculative.draft.ctx_dft = spec_init->context();
            ctx_dft = params.speculative.draft.ctx_dft;
            spec = common_speculative_init(params.speculative, 1);
            assert(spec);
        }

        std::vector<llama_token> loaded_toks(llama_n_ctx(ctx));
        std::vector<uint8_t> empty_snap;

        if (mode == "isolated-niah20") {
            int hits = 0, total_q = 0;
            double sum_tps = 0.0, sum_p50 = 0.0;
            for (int i = 0; i < 20; ++i) {
                if (only_idx >= 0 && i != only_idx) continue;
                total_q++;
                const auto & c = NIAH20[i];
                uint32_t pos = align4((uint32_t) (c.depth_frac * (double) tl.n_tokens));
                char path[512];
                std::snprintf(path, sizeof(path), "%s/niah_%02d.state", needle_dir.c_str(), i);
                small_state ss = parse_small_state_file(path);
                uint32_t plen = (uint32_t) prefix_len;
                uint32_t nlen = ss.n_tokens - plen;

                std::vector<backup_chunk> bak;
                splice_tail_into_target(fd, tl, ss, plen, nlen, pos, &bak);
                ::fsync(fd);

                llama_memory_clear(llama_get_memory(ctx), true);
                size_t n_loaded = 0;
                const size_t nb = llama_state_seq_load_file(ctx, state_path.c_str(), 0, loaded_toks.data(), loaded_toks.size(), &n_loaded);
                assert(nb > 0 && n_loaded == tl.n_tokens);

                char qbuf[512];
                std::snprintf(qbuf, sizeof(qbuf),
                    "\n\nQuestion: What is the exact Verification Passphrase listed in ARCHIVE RECORD %s for %s? Reply with only the exact passphrase.\nAnswer:",
                    c.doc_id, c.entity);
                query_stats qs = run_isolated_query(ctx, ctx_dft, spec, empty_snap, (int32_t) n_loaded, qbuf, max_toks);

                restore_backup_chunks(fd, bak);
                ::fsync(fd);

                bool hit = icontains(qs.text, c.code);
                if (hit) hits++;
                sum_tps += qs.tps;
                sum_p50 += qs.p50_ms;
                std::string snip = qs.text;
                for (char & ch : snip) if (ch == '\n' || ch == '\r') ch = ' ';
                if (snip.size() > 80) snip.resize(80);
                std::printf("[NIAH %02d/20] %s pos=%7u (%4.1f%%) %-20s -> %-4s | tps=%5.1f p50=%6.1fms | out=\"%s\"\n",
                        i + 1, c.doc_id, pos, c.depth_frac * 100.0, c.code, hit ? "HIT" : "MISS",
                        qs.tps, qs.p50_ms, snip.c_str());
                std::fflush(stdout);
            }
            std::printf("\n=== ISOLATED NIAH20 SUMMARY: %d/%d (%.1f%%) HIT | mean_tps=%.2f t/s | mean_p50=%.2f ms ===\n",
                    hits, total_q, 100.0 * hits / std::max(1, total_q), sum_tps / std::max(1, total_q), sum_p50 / std::max(1, total_q));
        } else {
            int clean_pass = 0, both_codes_cnt = 0, decoy_cnt = 0, alpha_cnt = 0, total_q = 0;
            double sum_tps = 0.0, sum_p50 = 0.0;
            for (int i = 0; i < 5; ++i) {
                if (only_idx >= 0 && i != only_idx) continue;
                total_q++;
                const auto & tc = TWOHOP5[i];
                uint32_t pa  = align4((uint32_t) (tc.pos_a_frac  * (double) tl.n_tokens));
                uint32_t pd1 = align4((uint32_t) (tc.pos_d1_frac * (double) tl.n_tokens));
                uint32_t pd2 = align4((uint32_t) (tc.pos_d2_frac * (double) tl.n_tokens));
                uint32_t pb  = align4((uint32_t) (tc.pos_b_frac  * (double) tl.n_tokens));
                uint32_t plen = (uint32_t) prefix_len;

                std::vector<backup_chunk> bak;
                const char * tags[4] = { "A", "D1", "D2", "B" };
                uint32_t poses[4]    = { pa, pd1, pd2, pb };
                for (int k = 0; k < 4; ++k) {
                    char path[512];
                    std::snprintf(path, sizeof(path), "%s/th_%02d_%s.state", needle_dir.c_str(), i, tags[k]);
                    small_state ss = parse_small_state_file(path);
                    splice_tail_into_target(fd, tl, ss, plen, ss.n_tokens - plen, poses[k], &bak);
                }
                ::fsync(fd);

                llama_memory_clear(llama_get_memory(ctx), true);
                size_t n_loaded = 0;
                const size_t nb = llama_state_seq_load_file(ctx, state_path.c_str(), 0, loaded_toks.data(), loaded_toks.size(), &n_loaded);
                assert(nb > 0 && n_loaded == tl.n_tokens);

                char qbuf[768];
                std::snprintf(qbuf, sizeof(qbuf),
                    "\n\nQuestion: Regarding the %s (%s), what was the ORIGINAL access token, who originally authorized it, and what is the CURRENT superseding token that replaced it? State all three clearly.\nAnswer:",
                    tc.system_noun, tc.directive);
                query_stats qs = run_isolated_query(ctx, ctx_dft, spec, empty_snap, (int32_t) n_loaded, qbuf, max_toks);

                restore_backup_chunks(fd, bak);
                ::fsync(fd);

                bool has_a    = icontains(qs.text, tc.fact_a_code);
                bool has_b    = icontains(qs.text, tc.fact_b_code);
                bool has_auth = icontains(qs.text, tc.authority);
                bool has_dec  = icontains(qs.text, tc.decoy1_code) || icontains(qs.text, tc.decoy1_auth) || icontains(qs.text, tc.decoy2_code);
                bool has_alph = icontains(qs.text, "-ALPHA");
                bool clean    = has_a && has_b && has_auth && !has_dec && !has_alph;
                if (clean) clean_pass++;
                if (has_a && has_b) both_codes_cnt++;
                if (has_dec) decoy_cnt++;
                if (has_alph) alpha_cnt++;
                sum_tps += qs.tps;
                sum_p50 += qs.p50_ms;

                const char * grade = clean ? "CLEAN_PASS" : (has_a && has_b ? "PARTIAL" : (has_b ? "FAIL_RECENCY" : "FAIL_OTHER"));
                std::printf("\n[TWOHOP %d/5] %s gap=%.2fM (%u->%u) grade=%s (A=%d B=%d Auth=%d Dec=%d Alpha=%d) tps=%.2f p50=%.1fms\n",
                        i + 1, tc.name, (double) (pb - pa) / 1e6, pa, pb, grade,
                        (int) has_a, (int) has_b, (int) has_auth, (int) has_dec, (int) has_alph,
                        qs.tps, qs.p50_ms);
                std::printf("  OUT: %s\n", qs.text.c_str());
                std::fflush(stdout);
            }
            std::printf("\n=== ISOLATED TWOHOP5 SUMMARY: CLEAN_PASS=%d/%d | BOTH_CODES=%d/%d | DECOYS=%d/%d | ALPHA_PHANTOM=%d/%d | mean_tps=%.2f t/s | mean_p50=%.2f ms ===\n",
                    clean_pass, total_q, both_codes_cnt, total_q, decoy_cnt, total_q, alpha_cnt, total_q,
                    sum_tps / std::max(1, total_q), sum_p50 / std::max(1, total_q));
        }

        if (spec) common_speculative_free(spec);
        ::close(fd);
    } else if (mode == "splice-niah20" || mode == "splice-twohop5") {
        std::vector<llama_token> warm_prefix;
        if (prefix_len > 0) {
            std::ifstream pf(prefix_file);
            std::stringstream ss; ss << pf.rdbuf();
            std::vector<llama_token> all_p = common_tokenize(ctx, ss.str(), false, false);
            assert((int) all_p.size() >= 512 + prefix_len);
            // Take a slice starting past the MEMO-0001 header so we don't duplicate FALCON-9314-OMEGA!
            warm_prefix.assign(all_p.begin() + 512, all_p.begin() + 512 + prefix_len);
        }

        target_layout tl = scan_target_state(state_path);
        int fd = ::open(state_path.c_str(), O_RDWR);
        assert(fd >= 0);

        if (mode == "splice-niah20") {
            std::printf("=== Splicing 20 held-out unseen passphrases (warm_prefix=1024) into %s (%u tok, compact_idx=%d) ===\n",
                    state_path.c_str(), tl.n_tokens, (int) tl.idx.compact_idx);
            for (int i = 0; i < 20; ++i) {
                if (only_idx >= 0 && i != only_idx) continue;
                const auto & c = NIAH20[i];
                uint32_t pos = align4((uint32_t) (c.depth_frac * (double) tl.n_tokens));
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                    "\n\n=== ARCHIVE RECORD %s ===\nFacility: %s\nStatus: RESTRICTED\nVerification Passphrase: %s\n=== END %s ===\n\n",
                    c.doc_id, c.entity, c.code, c.doc_id);
                warm_prefill_and_splice(ctx, fd, tl, warm_prefix, buf, pos, c.doc_id, i == 0);
            }
        } else {
            std::printf("=== Splicing 5 held-out unseen Two-Hop Contradiction scenarios (warm_prefix=1024) into %s (%u tok) ===\n",
                    state_path.c_str(), tl.n_tokens);
            for (int i = 0; i < 5; ++i) {
                if (only_idx >= 0 && i != only_idx) continue;
                const auto & tc = TWOHOP5[i];
                uint32_t pa  = align4((uint32_t) (tc.pos_a_frac  * (double) tl.n_tokens));
                uint32_t pd1 = align4((uint32_t) (tc.pos_d1_frac * (double) tl.n_tokens));
                uint32_t pd2 = align4((uint32_t) (tc.pos_d2_frac * (double) tl.n_tokens));
                uint32_t pb  = align4((uint32_t) (tc.pos_b_frac  * (double) tl.n_tokens));
                char buf[512];

                std::snprintf(buf, sizeof(buf),
                    "\n\n[OFFICIAL RECORD] Under %s, the initial access token for the %s is %s, authorized by %s.\n\n",
                    tc.directive, tc.system_noun, tc.fact_a_code, tc.authority);
                warm_prefill_and_splice(ctx, fd, tl, warm_prefix, buf, pa, (std::string(tc.name) + "_A").c_str());

                std::snprintf(buf, sizeof(buf),
                    "\n\n[DRAFT PROPOSAL - REJECTED] Preliminary note for %s proposed fallback token %s by %s, never ratified.\n\n",
                    tc.directive, tc.decoy1_code, tc.decoy1_auth);
                warm_prefill_and_splice(ctx, fd, tl, warm_prefix, buf, pd1, (std::string(tc.name) + "_D1").c_str());

                std::snprintf(buf, sizeof(buf),
                    "\n\n[TEST HARNESS NOTE] Simulated dry-run placeholder %s was logged for %s diagnostics only and is not valid.\n\n",
                    tc.decoy2_code, tc.system_noun);
                warm_prefill_and_splice(ctx, fd, tl, warm_prefix, buf, pd2, (std::string(tc.name) + "_D2").c_str());

                std::snprintf(buf, sizeof(buf),
                    "\n\n[SECURITY AMENDMENT] Following %s, the prior %s credential has been permanently revoked and replaced by %s.\n\n",
                    tc.review_ref, tc.system_noun, tc.fact_b_code);
                warm_prefill_and_splice(ctx, fd, tl, warm_prefix, buf, pb, (std::string(tc.name) + "_B").c_str());
            }
        }
        ::fsync(fd);
        ::close(fd);
        std::printf("=== Warm-prefix splice complete ===\n");
    } else if (mode == "eval-niah20" || mode == "eval-twohop5") {
        // Load full .state ONCE
        size_t n_loaded = 0;
        std::vector<llama_token> loaded_toks(llama_n_ctx(ctx));
        auto t0 = std::chrono::steady_clock::now();
        const size_t nb = llama_state_seq_load_file(ctx, state_path.c_str(), 0, loaded_toks.data(), loaded_toks.size(), &n_loaded);
        assert(nb > 0 && n_loaded > 0);
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[eval] Loaded %s: depth=%zu tokens in %.2f s\n", state_path.c_str(), n_loaded, load_s);

        // Snapshot mem_recr ONCE via PARTIAL_ONLY
        const size_t rsz = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        std::vector<uint8_t> recr_snap(rsz);
        const size_t rgot = llama_state_seq_get_data_ext(ctx, recr_snap.data(), recr_snap.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        assert(rgot == rsz);
        std::printf("[eval] Snapshotted mem_recr (%.2f MiB) for isolated query rollback\n", (double) rsz / (1024.0 * 1024.0));

        common_speculative_init_result_ptr spec_init;
        llama_context * ctx_dft = nullptr;
        struct common_speculative * spec = nullptr;
        if (common_speculative_n_max(&params.speculative) > 0) {
            common_params params_dft = common_base_params_to_speculative(params);
            params_dft.warmup = false;
            spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx);
            params.speculative.draft.ctx_tgt = ctx;
            params.speculative.draft.ctx_dft = spec_init->context();
            ctx_dft = params.speculative.draft.ctx_dft;
            spec = common_speculative_init(params.speculative, 1);
            assert(spec);
        }

        if (mode == "eval-niah20") {
            int hits = 0, total_q = 0;
            double sum_tps = 0.0, sum_p50 = 0.0;
            for (int i = 0; i < 20; ++i) {
                if (only_idx >= 0 && i != only_idx) continue;
                total_q++;
                const auto & c = NIAH20[i];
                uint32_t pos = align4((uint32_t) (c.depth_frac * (double) n_loaded));
                char qbuf[512];
                std::snprintf(qbuf, sizeof(qbuf),
                    "\n\nQuestion: What is the exact Verification Passphrase listed in ARCHIVE RECORD %s for %s? Reply with only the exact passphrase.\nAnswer:",
                    c.doc_id, c.entity);
                query_stats qs = run_isolated_query(ctx, ctx_dft, spec, recr_snap, (int32_t) n_loaded, qbuf, max_toks);
                bool hit = icontains(qs.text, c.code);
                if (hit) hits++;
                sum_tps += qs.tps;
                sum_p50 += qs.p50_ms;
                std::string snip = qs.text;
                for (char & ch : snip) if (ch == '\n' || ch == '\r') ch = ' ';
                if (snip.size() > 80) snip.resize(80);
                std::printf("[NIAH %02d/20] %s pos=%7u (%4.1f%%) %-20s -> %-4s | tps=%5.1f p50=%6.1fms | out=\"%s\"\n",
                        i + 1, c.doc_id, pos, c.depth_frac * 100.0, c.code, hit ? "HIT" : "MISS",
                        qs.tps, qs.p50_ms, snip.c_str());
                std::fflush(stdout);
            }
            std::printf("\n=== NIAH20 SUMMARY: %d/%d (%.1f%%) HIT | mean_tps=%.2f t/s | mean_p50=%.2f ms ===\n",
                    hits, total_q, 100.0 * hits / std::max(1, total_q), sum_tps / std::max(1, total_q), sum_p50 / std::max(1, total_q));
        } else {
            int clean_pass = 0, both_codes_cnt = 0, decoy_cnt = 0, alpha_cnt = 0, total_q = 0;
            double sum_tps = 0.0, sum_p50 = 0.0;
            for (int i = 0; i < 5; ++i) {
                if (only_idx >= 0 && i != only_idx) continue;
                total_q++;
                const auto & tc = TWOHOP5[i];
                uint32_t pa = align4((uint32_t) (tc.pos_a_frac * (double) n_loaded));
                uint32_t pb = align4((uint32_t) (tc.pos_b_frac * (double) n_loaded));
                char qbuf[768];
                std::snprintf(qbuf, sizeof(qbuf),
                    "\n\nQuestion: Regarding the %s (%s), what was the ORIGINAL access token, who originally authorized it, and what is the CURRENT superseding token that replaced it? State all three clearly.\nAnswer:",
                    tc.system_noun, tc.directive);
                query_stats qs = run_isolated_query(ctx, ctx_dft, spec, recr_snap, (int32_t) n_loaded, qbuf, max_toks);
                bool has_a    = icontains(qs.text, tc.fact_a_code);
                bool has_b    = icontains(qs.text, tc.fact_b_code);
                bool has_auth = icontains(qs.text, tc.authority);
                bool has_dec  = icontains(qs.text, tc.decoy1_code) || icontains(qs.text, tc.decoy1_auth) || icontains(qs.text, tc.decoy2_code);
                bool has_alph = icontains(qs.text, "-ALPHA");
                bool clean    = has_a && has_b && has_auth && !has_dec && !has_alph;
                if (clean) clean_pass++;
                if (has_a && has_b) both_codes_cnt++;
                if (has_dec) decoy_cnt++;
                if (has_alph) alpha_cnt++;
                sum_tps += qs.tps;
                sum_p50 += qs.p50_ms;

                const char * grade = clean ? "CLEAN_PASS" : (has_a && has_b ? "PARTIAL" : (has_b ? "FAIL_RECENCY" : "FAIL_OTHER"));
                std::printf("\n[TWOHOP %d/5] %s gap=%.2fM (%u->%u) grade=%s (A=%d B=%d Auth=%d Dec=%d Alpha=%d) tps=%.2f p50=%.1fms\n",
                        i + 1, tc.name, (double) (pb - pa) / 1e6, pa, pb, grade,
                        (int) has_a, (int) has_b, (int) has_auth, (int) has_dec, (int) has_alph,
                        qs.tps, qs.p50_ms);
                std::printf("  OUT: %s\n", qs.text.c_str());
                std::fflush(stdout);
            }
            std::printf("\n=== TWOHOP5 SUMMARY: CLEAN_PASS=%d/%d | BOTH_CODES=%d/%d | DECOYS=%d/%d | ALPHA_PHANTOM=%d/%d | mean_tps=%.2f t/s | mean_p50=%.2f ms ===\n",
                    clean_pass, total_q, both_codes_cnt, total_q, decoy_cnt, total_q, alpha_cnt, total_q,
                    sum_tps / std::max(1, total_q), sum_p50 / std::max(1, total_q));
        }

        if (spec) common_speculative_free(spec);
    }

    llama_backend_free();
    return 0;
}
