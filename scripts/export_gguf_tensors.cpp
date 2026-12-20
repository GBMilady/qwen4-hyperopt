// export_gguf_tensors.cpp
// Dequantizes selected (or all) tensors from a GGUF file to exact FP16/FP32 raw binaries
// using libggml's exact ggml_get_type_traits()->to_float, plus a JSON manifest.

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <input.gguf> <out_dir> [--only name1,name2,...] [--fp32]\n", argv[0]);
        return 1;
    }
    const std::string in_path = argv[1];
    const std::string out_dir = argv[2];
    std::set<std::string> only;
    bool force_fp32 = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) {
            std::string s = argv[++i];
            size_t p = 0;
            while (p < s.size()) {
                size_t c = s.find(',', p);
                only.insert(c == std::string::npos ? s.substr(p) : s.substr(p, c - p));
                p = (c == std::string::npos) ? s.size() : (c + 1);
            }
        } else if (a == "--fp32") {
            force_fp32 = true;
        }
    }

    fs::create_directories(out_dir);

    struct gguf_init_params gparams = { /*no_alloc=*/ true, /*ctx=*/ nullptr };
    struct gguf_context * gctx = gguf_init_from_file(in_path.c_str(), gparams);
    if (!gctx) {
        std::fprintf(stderr, "Failed to open GGUF: %s\n", in_path.c_str());
        return 1;
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open file stream: %s\n", in_path.c_str());
        gguf_free(gctx);
        return 1;
    }

    const size_t data_off  = gguf_get_data_offset(gctx);
    const int64_t n_tensors = gguf_get_n_tensors(gctx);

    std::ofstream mf(out_dir + "/manifest.json");
    mf << "{\n  \"tensors\": [\n";
    bool first = true;

    std::vector<uint8_t>     raw_buf;
    std::vector<float>       f32_row;
    std::vector<ggml_fp16_t> f16_row;

    for (int64_t ti = 0; ti < n_tensors; ++ti) {
        const char * name = gguf_get_tensor_name(gctx, ti);
        if (!only.empty() && !only.count(name)) {
            continue;
        }
        const enum ggml_type ttype = gguf_get_tensor_type(gctx, ti);
        const size_t toff   = data_off + gguf_get_tensor_offset(gctx, ti);
        const size_t tsize  = gguf_get_tensor_size(gctx, ti);
        // Retrieve dims via a small metadata context
        (void) tsize;
        const auto * traits = ggml_get_type_traits(ttype);
        if (ttype != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
            std::fprintf(stderr, "Skipping unsupported type %s for %s\n", ggml_type_name(ttype), name);
            continue;
        }

        // Open ggml tensor dims using a fresh gguf_init_from_file with ctx
        // Better: load dims once outside loop; handled below.
        (void) toff;
        break;
    }

    gguf_free(gctx);

    // Re-open with ggml_context (no_alloc=true) so we have exact ne[0..3] for every tensor!
    struct ggml_context * mctx = nullptr;
    struct gguf_init_params gparams2 = { /*no_alloc=*/ true, /*ctx=*/ &mctx };
    gctx = gguf_init_from_file(in_path.c_str(), gparams2);
    if (!gctx || !mctx) {
        std::fprintf(stderr, "Failed to open GGUF with ggml_context: %s\n", in_path.c_str());
        return 1;
    }

    for (int64_t ti = 0; ti < n_tensors; ++ti) {
        const char * name = gguf_get_tensor_name(gctx, ti);
        if (!only.empty() && !only.count(name)) {
            continue;
        }
        struct ggml_tensor * t = ggml_get_tensor(mctx, name);
        if (!t) continue;
        const enum ggml_type ttype = t->type;
        const auto * traits = ggml_get_type_traits(ttype);
        if (ttype != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
            std::fprintf(stderr, "Skipping unsupported type %s for %s\n", ggml_type_name(ttype), name);
            continue;
        }

        const int64_t ne0 = t->ne[0];
        const int64_t n_rows = ggml_nrows(t);
        const size_t  row_bytes = ggml_row_size(ttype, ne0);
        const size_t  toff = data_off + gguf_get_tensor_offset(gctx, ti);

        const bool out_f32 = force_fp32 || (ttype == GGML_TYPE_F32 && n_rows <= 4);
        std::string safe_name = name;
        for (char & c : safe_name) if (c == '/' || c == '\\') c = '_';
        const std::string bin_name = safe_name + (out_f32 ? ".f32" : ".f16");
        const std::string bin_path = out_dir + "/" + bin_name;

        std::ofstream ofs(bin_path, std::ios::binary);
        ifs.seekg((std::streamoff) toff, std::ios::beg);

        // Stream in 4096-row chunks so even 1GB output.weight uses tiny RAM
        const int64_t chunk_rows = std::min<int64_t>(n_rows, 4096);
        raw_buf.resize((size_t) chunk_rows * row_bytes);
        f32_row.resize((size_t) ne0);
        f16_row.resize((size_t) ne0);

        for (int64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
            const int64_t nr = std::min(chunk_rows, n_rows - r0);
            ifs.read((char *) raw_buf.data(), (std::streamsize) ((size_t) nr * row_bytes));
            for (int64_t r = 0; r < nr; ++r) {
                const uint8_t * src = raw_buf.data() + (size_t) r * row_bytes;
                if (ttype == GGML_TYPE_F32) {
                    std::memcpy(f32_row.data(), src, (size_t) ne0 * sizeof(float));
                } else {
                    traits->to_float(src, f32_row.data(), ne0);
                }
                if (out_f32) {
                    ofs.write((const char *) f32_row.data(), (std::streamsize) ((size_t) ne0 * sizeof(float)));
                } else {
                    ggml_fp32_to_fp16_row(f32_row.data(), f16_row.data(), ne0);
                    ofs.write((const char *) f16_row.data(), (std::streamsize) ((size_t) ne0 * sizeof(ggml_fp16_t)));
                }
            }
        }

        // Write shape in PyTorch row-major order (reversed from ggml ne[0..n_dims-1])
        int n_dims = ggml_n_dims(t);
        if (!first) mf << ",\n";
        first = false;
        mf << "    {\"name\": \"" << name << "\", \"file\": \"" << bin_name
           << "\", \"dtype\": \"" << (out_f32 ? "float32" : "float16") << "\", \"shape\": [";
        for (int d = n_dims - 1; d >= 0; --d) {
            mf << t->ne[d] << (d > 0 ? ", " : "");
        }
        mf << "]}";
    }

    mf << "\n  ]\n}\n";
    mf.close();
    ggml_free(mctx);
    gguf_free(gctx);
    std::fprintf(stderr, "Exported tensors from %s -> %s\n", in_path.c_str(), out_dir.c_str());
    return 0;
}
