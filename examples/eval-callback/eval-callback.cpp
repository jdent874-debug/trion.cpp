#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

struct TensorStats {
    uint64_t count = 0;
    uint64_t samples = 0;
    std::vector<double> sum;
    std::vector<double> sumsq;
    std::vector<float> absmax;
};
struct BlockCov {
    int block = 32;
    int nblocks = 0;
    std::vector<double> sum;
    std::vector<double> cov; // full block*block per block (stores symmetric)
    uint64_t count = 0;
};
struct State {
    std::mutex m;
    std::map<std::string, TensorStats> stats;
    std::map<std::string, std::vector<double>> routing_weight_sum;
    std::map<std::string, std::vector<uint64_t>> routing_count;
    std::map<std::string, BlockCov> blockcov;
    std::string out_path = "diag_capture.json";
    int max_channels = 4096;
    bool raw = false;
    std::string raw_dir;
    std::vector<std::string> raw_names;
    std::map<std::string, int> raw_count;
};

static bool raw_match(const State & st, const char * name) {
    if (!st.raw || !name) return false;
    const std::string n(name);
    for (const auto & p : st.raw_names) {
        if (n == p) return true;
    }
    return false;
}

static bool name_match(const char * name) {
    if (!name) return false;
    std::string n(name);
    return n.find("ffn_moe_") != std::string::npos || n.find("ffn_gate_inp") != std::string::npos;
}
static bool is_topk(const std::string & n){ return n.find("ffn_moe_topk") != std::string::npos; }
static bool is_weight(const std::string & n){ return n.find("ffn_moe_weights") != std::string::npos || n.find("ffn_moe_probs") != std::string::npos; }
static bool want_blockcov(const std::string & n){
    return n=="ffn_moe_gate-2"||n=="ffn_moe_up-2"||n=="ffn_moe_down-2"||
           n=="ffn_moe_gate-10"||n=="ffn_moe_up-10"||n=="ffn_moe_down-10"||
           n=="ffn_moe_gate-20"||n=="ffn_moe_up-20"||n=="ffn_moe_down-20";
}
static void accum_stats(TensorStats & st, const float * data, int64_t n, int64_t channels) {
    int64_t rows = std::max<int64_t>(1, n / channels);
    if ((int64_t)st.sum.size() != channels) { st.sum.assign(channels,0.0); st.sumsq.assign(channels,0.0); st.absmax.assign(channels,0.0f); }
    for (int64_t r=0;r<rows;++r){ const float* row=data+r*channels; for(int64_t c=0;c<channels;++c){ float v=row[c]; st.sum[c]+=v; st.sumsq[c]+=(double)v*(double)v; float av=std::fabs(v); if(av>st.absmax[c]) st.absmax[c]=av; } }
    st.count += 1; st.samples += rows;
}
static void accum_blockcov(BlockCov & bc, const float * data, int64_t n, int64_t channels) {
    int64_t rows = std::max<int64_t>(1, n / channels);
    int nblocks = (int)((channels + bc.block - 1) / bc.block);
    if (bc.nblocks != nblocks) { bc.nblocks=nblocks; bc.sum.assign((size_t)nblocks*bc.block,0.0); bc.cov.assign((size_t)nblocks*bc.block*bc.block,0.0); bc.count=0; }
    for (int64_t r=0;r<rows;++r){ const float* row=data+r*channels;
        for(int b=0;b<nblocks;++b){ int off=b*bc.block; int len=std::min(bc.block,(int)channels-off); double* s=&bc.sum[(size_t)b*bc.block]; double* c=&bc.cov[(size_t)b*bc.block*bc.block];
            for(int i=0;i<len;++i){ double vi=row[off+i]; s[i]+=vi; double* ci=c+(size_t)i*bc.block; for(int j=0;j<=i;++j){ ci[j]+=vi*(double)row[off+j]; } }
        }
        bc.count += 1;
    }
}
static void accum_routing(State & st, const std::string & name, const float * data, int64_t n, int64_t n_expert) {
    int64_t rows = std::max<int64_t>(1, n / n_expert);
    auto & sum = st.routing_weight_sum[name]; auto & cnt = st.routing_count[name];
    if ((int64_t)sum.size() != n_expert) { sum.assign(n_expert,0.0); cnt.assign(n_expert,0); }
    for (int64_t r=0;r<rows;++r){ const float* row=data+r*n_expert; for(int64_t e=0;e<n_expert;++e){ float v=row[e]; if(v!=0.0f){ sum[e]+=v; cnt[e]+=1; } } }
}

static bool capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (State *) user_data;
    if (ask) return name_match(t->name) || raw_match(*st, t->name);
    std::string name(t->name);
    if (!name_match(t->name) && !raw_match(*st, t->name)) return true;
    std::vector<uint8_t> buf(ggml_nbytes(t));
    if (t->buffer) { ggml_backend_tensor_get(t, buf.data(), 0, buf.size()); } else { return true; }
    int64_t n = ggml_nelements(t);
    std::lock_guard<std::mutex> lk(st->m);

    if (st->raw && raw_match(*st, t->name)) {
        auto dump = [&](ggml_tensor * s, const char * suffix) {
            if (!s || !s->buffer) return;
            std::vector<uint8_t> sb(ggml_nbytes(s));
            ggml_backend_tensor_get(s, sb.data(), 0, sb.size());
            std::string base = name + suffix + "_u" + std::to_string(st->raw_count[name + suffix]++);
            for (auto & ch : base) {
                if (ch == '\\' || ch == '/' || ch == ':' || ch == '*' || ch == '?' || ch == '"' || ch == '<' || ch == '>' || ch == '|' || ch == ' ') {
                    ch = '_';
                }
            }
            std::string fn = st->raw_dir + "\\" + base + ".bin";
            std::ofstream out(fn, std::ios::binary);
            out.write((const char *) sb.data(), (std::streamsize) sb.size());
            out.close();
            std::ofstream idx(st->raw_dir + "\\index.jsonl", std::ios::app);
            idx << "{\"op\":\"" << name << "\",\"suffix\":\"" << suffix << "\",\"file\":\"" << fn
                << "\",\"type\":" << (int) s->type << ",\"ne\":[" << s->ne[0] << "," << s->ne[1]
                << "," << s->ne[2] << "," << s->ne[3] << "]}\n";
        };
        if (!getenv("LLAMA_DIAG_RAW_SRC_ONLY")) {
            dump(t, "_out");
        }
        dump(t->src[1], "_src1");
        dump(t->src[2], "_src2");
    }

    if (t->type == GGML_TYPE_I32) {
        const int32_t * idata = (const int32_t *) buf.data();
        if (is_topk(name)) {
            auto & rc = st->routing_count[name];
            int32_t max_id = -1; for (int64_t i=0;i<n;i++) if (idata[i]>max_id) max_id=idata[i];
            if ((int64_t)rc.size() <= max_id) rc.resize(max_id+1,0);
            for (int64_t i=0;i<n;i++) { int32_t v=idata[i]; if (v>=0 && (size_t)v<rc.size()) rc[v]++; }
            st->stats[name].count += 1; st->stats[name].samples += n;
        }
        return true;
    }
    std::vector<float> f32;
    if (t->type == GGML_TYPE_F32) { f32.assign((float*)buf.data(), (float*)buf.data() + n); }
    else if (t->type == GGML_TYPE_F16) { const ggml_fp16_t * src = (const ggml_fp16_t *) buf.data(); f32.resize(n); for (int64_t i=0;i<n;++i) f32[i]=ggml_fp16_to_fp32(src[i]); }
    else { return true; }
    if (is_weight(name)) { int64_t n_expert = t->ne[0]; accum_routing(*st, name, f32.data(), n, n_expert); }
    int64_t channels = t->ne[0];
    if (channels > 0 && channels <= st->max_channels) { accum_stats(st->stats[name], f32.data(), n, channels); if (want_blockcov(name)) accum_blockcov(st->blockcov[name], f32.data(), n, channels); }
    else { accum_stats(st->stats[name], f32.data(), n, n); }
    return true;
}

static void write_json(State & st) {
    std::ofstream out(st.out_path, std::ios::binary);
    out << "{\n  \"tensors\": {\n"; bool first=true;
    for (auto & kv : st.stats) { if(!first) out<<",\n"; first=false; auto & s=kv.second; out<<"    \""<<kv.first<<"\": {\"count\":"<<s.count<<",\"samples\":"<<s.samples<<",\"channels\":"<<s.sum.size()<<",\"sum\":["; for(size_t i=0;i<s.sum.size();++i){ if(i) out<<","; out<<s.sum[i]; } out<<"],\"sumsq\":["; for(size_t i=0;i<s.sumsq.size();++i){ if(i) out<<","; out<<s.sumsq[i]; } out<<"],\"absmax\":["; for(size_t i=0;i<s.absmax.size();++i){ if(i) out<<","; out<<s.absmax[i]; } out<<"]}"; }
    out << "\n  },\n  \"routing\": {\n"; first=true; std::map<std::string,bool> keys; for(auto &kv: st.routing_weight_sum) keys[kv.first]=true; for(auto &kv: st.routing_count) keys[kv.first]=true;
    for (auto & kk : keys) { if(!first) out<<",\n"; first=false; auto &ws=st.routing_weight_sum[kk.first]; auto &rc=st.routing_count[kk.first]; out<<"    \""<<kk.first<<"\": {\"weight_sum\":["; for(size_t i=0;i<ws.size();++i){ if(i) out<<","; out<<ws[i]; } out<<"],\"count\":["; for(size_t i=0;i<rc.size();++i){ if(i) out<<","; out<<rc[i]; } out<<"]}"; }
    out << "\n  },\n  \"blockcov\": {\n"; first=true;
    for (auto & kv : st.blockcov) { if(!first) out<<",\n"; first=false; auto & bc=kv.second; out<<"    \""<<kv.first<<"\": {\"block\":"<<bc.block<<",\"nblocks\":"<<bc.nblocks<<",\"count\":"<<bc.count<<",\"sum\":["; for(size_t i=0;i<bc.sum.size();++i){ if(i) out<<","; out<<bc.sum[i]; } out<<"],\"cov\":["; for(size_t i=0;i<bc.cov.size();++i){ if(i) out<<","; out<<bc.cov[i]; } out<<"]}"; }
    out << "\n  }\n}\n";
}

static bool run(llama_context * ctx, const common_params & params) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, add_bos, true);
    if (tokens.empty()) { LOG_ERR("%s : there are not input tokens to process - (try to provide a prompt with '-p')\n", __func__); return false; }
    LOG_INF("number of input tokens = %zu\n", tokens.size());
    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("%s : failed to eval\n", __func__); return false; }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) { return 1; }
    llama_backend_init();
    llama_numa_init(params.numa);

    State st;
    const char * out = std::getenv("LLAMA_DIAG_OUT");
    if (out) st.out_path = out;
    const char * raw_dir = std::getenv("LLAMA_DIAG_RAW_DIR");
    if (raw_dir) {
        st.raw = true;
        st.raw_dir = raw_dir;
        const char * raw_names = std::getenv("LLAMA_DIAG_RAW_NAMES");
        if (raw_names) {
            std::string s(raw_names);
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                if (comma == std::string::npos) comma = s.size();
                st.raw_names.push_back(s.substr(pos, comma - pos));
                pos = comma + 1;
            }
        }
    }

    params.cb_eval = capture_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) { LOG_ERR("%s : failed to init\n", __func__); return 1; }
    { LOG_INF("\n"); LOG_INF("%s\n", common_params_get_system_info(params).c_str()); LOG_INF("\n"); }
    bool OK = run(ctx, params);
    if (!OK) { return 1; }
    write_json(st);
    LOG("\n");
    llama_perf_context_print(ctx);
    llama_backend_free();
    return 0;
}
