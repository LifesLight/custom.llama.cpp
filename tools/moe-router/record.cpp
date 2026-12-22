// llama-moe-router-record: records what the prefetch of llama_moe_stream can see of the next layer, to fit the
// router adapters with fit.py
//
// usage: LLAMA_MOE_ROUTER_RECORD=1 LLAMA_DSV41_CED=0 llama-moe-router-record -m MODEL [model/context flags]
//            -c CTX -b CTX -ub CTX --in-file a.txt --in-file b.txt [--chunks N] -o DIR
//
// The files are cut in chunks of CTX tokens, each one a new sequence, a rest of less than 64 tokens is dropped.
// --chunks limits the chunks of each file. DIR gets, with one row per token, all F16:
//   inp.IL         [n_embd]    the input of the router of layer IL
//   next.IL        [n_embd]    the estimate of the input of the router of layer IL + 1 (build_moe_next_inp)
//   log_streams.IL [n_expert]  the logits of the router of layer IL + 1 for the estimate without the shared experts
//   log_ffn.IL     [n_expert]  the same with the output of all the experts (only the attention is missing)
//   meta.json                  the sizes, and the tokens of each file

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct recorder {
    struct out {
        FILE *  f    = nullptr;
        int64_t ne   = 0;
        int64_t rows = 0;
    };

    std::string                  dir;
    std::map<std::string, out>   outs;
    std::vector<uint8_t>         raw;
    std::vector<ggml_fp16_t>     half;

    // the output name of a node, empty if it is not recorded
    static std::string name_of(const ggml_tensor * t) {
        static const std::pair<const char *, const char *> names[] = {
            { "ffn_moe_logits-",       "inp."         },
            { "moe_next_inp-",         "next."        },
            { "moe_next_log_streams-", "log_streams." },
            { "moe_next_log_ffn-",     "log_ffn."     },
        };
        for (const auto & [node, name] : names) {
            const size_t n = strlen(node);
            if (strncmp(t->name, node, n) == 0 && t->name[n] != '\0' && strspn(t->name + n, "0123456789") == strlen(t->name + n)) {
                return std::string(name) + (t->name + n);
            }
        }
        return "";
    }

    void write(const std::string & name, const ggml_tensor * t) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            LOG_ERR("%s: %s is not a contiguous F32 tensor\n", __func__, t->name);
            exit(1);
        }
        raw.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        half.resize(ggml_nelements(t));
        ggml_fp32_to_fp16_row((const float *) raw.data(), half.data(), half.size());

        auto & o = outs[name];
        if (!o.f) {
            o.f  = fopen((dir + "/" + name).c_str(), "wb");
            o.ne = t->ne[0];
            if (!o.f) {
                LOG_ERR("%s: failed to create %s/%s\n", __func__, dir.c_str(), name.c_str());
                exit(1);
            }
        }
        if (o.ne != t->ne[0] || fwrite(half.data(), sizeof(ggml_fp16_t), half.size(), o.f) != half.size()) {
            LOG_ERR("%s: failed to write %s/%s\n", __func__, dir.c_str(), name.c_str());
            exit(1);
        }
        o.rows += ggml_nrows(t);
    }

    static bool callback(ggml_tensor * t, bool ask, void * data) {
        const std::string name = name_of(t);
        if (ask || name.empty()) {
            return !name.empty();
        }
        const bool router = name.compare(0, 4, "inp.") == 0;
        if (router && t->op != GGML_OP_MUL_MAT) {
            LOG_ERR("%s: %s is not a matrix product\n", __func__, t->name);
            exit(1);
        }
        static_cast<recorder *>(data)->write(name, router ? t->src[1] : t);
        return true;
    }
};

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    params.out_file = "";
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_IMATRIX)) {
        return 1;
    }
    if (params.in_files.empty() || params.out_file.empty() || !getenv("LLAMA_MOE_ROUTER_RECORD")) {
        LOG_ERR("%s: needs LLAMA_MOE_ROUTER_RECORD=1, --in-file and -o DIR\n", __func__);
        return 1;
    }

    recorder rec;
    rec.dir = params.out_file;
    std::filesystem::create_directories(rec.dir);

    params.cb_eval           = recorder::callback;
    params.cb_eval_user_data = &rec;
    params.warmup            = false;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx   = init->context();
    if (!model || !ctx) {
        return 1;
    }
    const auto * vocab  = llama_model_get_vocab(model);
    const int    n_ctx  = (int) llama_n_ctx_seq(ctx);

    std::ostringstream files;
    int64_t n_total = 0;
    for (const auto & path : params.in_files) {
        std::ifstream f(path, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        const llama_tokens tokens = common_tokenize(ctx, ss.str(), llama_vocab_get_add_bos(vocab), true);
        if (tokens.empty()) {
            LOG_ERR("%s: %s is missing or empty\n", __func__, path.c_str());
            return 1;
        }

        int64_t n_file = 0;
        std::ostringstream chunks;
        for (int i = 0, c = 0; i + 64 <= (int) tokens.size() && (params.n_chunks < 0 || c < params.n_chunks); i += n_ctx, ++c) {
            const int n = std::min<int>(n_ctx, (int) tokens.size() - i);
            llama_memory_clear(llama_get_memory(ctx), true);
            const int64_t t0 = ggml_time_us();
            common_batch batch = common_batch_get_one(ctx, tokens.data() + i, n);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("%s: failed to decode\n", __func__);
                return 1;
            }
            llama_synchronize(ctx);
            n_file += n;
            chunks << (c ? ", " : "") << n;
            for (const auto & [name, o] : rec.outs) {
                if (o.rows != n_total + n_file) {
                    LOG_ERR("%s: %s has %lld rows after %lld tokens\n", __func__, name.c_str(), (long long) o.rows, (long long) (n_total + n_file));
                    return 1;
                }
            }
            LOG_INF("%s: %s: %lld tokens, the last %d in %.1f s\n", __func__, path.c_str(), (long long) n_file, n, (ggml_time_us() - t0)/1e6);
        }
        files << (n_total ? ",\n" : "") << "    {\"name\": \"" << std::filesystem::path(path).stem().string() << "\", \"tokens\": " << n_file
              << ", \"chunks\": [" << chunks.str() << "]}";
        n_total += n_file;
    }

    std::ofstream meta(rec.dir + "/meta.json");
    meta << "{\n  \"tokens\": " << n_total << ",\n  \"files\": [\n" << files.str() << "\n  ],\n  \"tensors\": {";
    bool first = true;
    for (auto & [name, o] : rec.outs) {
        if (fclose(o.f) != 0) {
            LOG_ERR("%s: failed to close %s\n", __func__, name.c_str());
            return 1;
        }
        meta << (first ? "\n" : ",\n") << "    \"" << name << "\": " << o.ne;
        first = false;
    }
    meta << "\n  }\n}\n";

    llama_backend_free();
    return 0;
}
