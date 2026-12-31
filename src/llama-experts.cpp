#include "llama-experts.h"
#include "llama-impl.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using split_begin_t = bool (*)(ggml_backend_buffer_type_t, bool);
using split_bind_t  = bool (*)(ggml_backend_buffer_t, const size_t *, const size_t *, size_t);

static constexpr size_t PAGE = 65536; // as VK_SPLIT_PAGE

static void * vk_proc(ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev ? ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), name) : nullptr;
}

static int in_ram() {
    const char * s = std::getenv("LLAMA_EXPERTS_IN_RAM");
    return s ? std::atoi(s) : 0;
}

bool llama_experts_begin(ggml_backend_buffer_type_t buft) {
    if (in_ram() <= 0 || ggml_backend_buft_is_host(buft)) {
        return false;
    }
    auto begin = (split_begin_t) vk_proc(buft, "ggml_backend_vk_split_begin");
    return begin && begin(buft, true);
}

void llama_experts_place(ggml_backend_buffer_type_t buft, ggml_context * ctx) {
    ((split_begin_t) vk_proc(buft, "ggml_backend_vk_split_begin"))(buft, false);
    auto bind = (split_bind_t) vk_proc(buft, "ggml_backend_vk_split_bind");

    std::map<std::pair<int, int>, double> use;
    if (const char * path = std::getenv("LLAMA_EXPERT_USE")) {
        FILE * f = std::fopen(path, "r");
        if (!f) {
            throw std::runtime_error(format("cannot read LLAMA_EXPERT_USE file %s", path));
        }
        int l, e;
        double r, w;
        while (std::fscanf(f, "%d %d %lf %lf", &l, &e, &r, &w) == 4) {
            use[{l, e}] = w + 0.1 * r; // while reading, a batch needs nearly all of them anyway
        }
        std::fclose(f);
    }

    std::vector<std::pair<double, std::pair<int, int>>> order;
    std::set<ggml_backend_buffer_t> buffers;
    std::set<int> layers;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->buffer) {
            buffers.insert(t->buffer);
        }
        int il = -1;
        if (std::sscanf(t->name, "blk.%d.ffn_", &il) == 1 && std::string(t->name).find("_exps.weight") != std::string::npos && layers.insert(il).second) {
            for (int e = 0; e < (int) t->ne[2]; ++e) {
                const auto u = use.find({il, e});
                order.push_back({u == use.end() ? 0.0 : u->second, {il, e}});
            }
        }
    }
    std::sort(order.begin(), order.end());
    order.resize(std::min(order.size(), (size_t) in_ram()));

    double cold_use = 0, all_use = 0;
    std::set<std::pair<int, int>> cold;
    for (const auto & o : order) {
        cold.insert(o.second);
        cold_use += o.first;
    }
    for (const auto & u : use) {
        all_use += u.second;
    }

    size_t bytes = 0;
    for (ggml_backend_buffer_t buf : buffers) {
        std::vector<std::pair<size_t, size_t>> parts;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            int il = -1;
            if (t->buffer != buf || std::sscanf(t->name, "blk.%d.ffn_", &il) != 1 || std::string(t->name).find("_exps.weight") == std::string::npos) {
                continue;
            }
            const size_t at = (size_t) ((char *) t->data - (char *) ggml_backend_buffer_get_base(buf));
            for (int e = 0; e < (int) t->ne[2]; ++e) {
                if (cold.count({il, e})) {
                    parts.push_back({at + (size_t) e * t->nb[2], t->nb[2]});
                }
            }
        }
        std::sort(parts.begin(), parts.end());
        std::vector<size_t> from, size;
        for (const auto & p : parts) {
            if (!from.empty() && from.back() + size.back() == p.first) {
                size.back() += p.second;
            } else {
                from.push_back(p.first);
                size.push_back(p.second);
            }
        }
        // whole pages only: what a page shares with an expert that stays, stays too
        size_t n = 0;
        for (size_t i = 0; i < from.size(); ++i) {
            const size_t a = GGML_PAD(from[i], PAGE), b = (from[i] + size[i]) / PAGE * PAGE;
            if (a < b) {
                from[n] = a;
                size[n++] = b - a;
                bytes += b - a;
            }
        }
        from.resize(n);
        size.resize(n);
        if (!bind(buf, from.data(), size.data(), from.size())) {
            throw std::runtime_error("cannot place the experts: not enough graphics memory or RAM");
        }
    }
    LLAMA_LOG_INFO("%s: %zu experts (%.2f GiB) in RAM, read by the graphics card; they do %.2f%% of the counted work\n", __func__,
            cold.size(), bytes / 1024.0 / 1024.0 / 1024.0, all_use > 0 ? 100.0 * cold_use / all_use : 0.0);
}

static bool count_cb(ggml_tensor * t, bool ask, void *) {
    int il = -1;
    if (std::sscanf(t->name, "ffn_moe_topk-%d", &il) != 1 || t->type != GGML_TYPE_I32) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    static std::mutex mutex;
    static std::map<std::pair<int, int>, std::pair<double, double>> counts;
    static auto saved = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> guard(mutex);

    std::vector<uint8_t> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    for (int64_t i = 0; i < t->ne[1]; ++i) {
        for (int64_t j = 0; j < t->ne[0]; ++j) {
            auto & c = counts[{il, *(const int32_t *) (data.data() + i * t->nb[1] + j * t->nb[0])}];
            (t->ne[1] > 1 ? c.first : c.second) += 1;
        }
    }
    if (std::chrono::steady_clock::now() - saved > std::chrono::seconds(2)) {
        if (FILE * f = std::fopen(std::getenv("LLAMA_EXPERT_COUNT"), "w")) {
            for (const auto & c : counts) {
                std::fprintf(f, "%d %d %.0f %.0f\n", c.first.first, c.first.second, c.second.first, c.second.second);
            }
            std::fclose(f);
        }
        saved = std::chrono::steady_clock::now();
    }
    return true;
}

ggml_backend_sched_eval_callback llama_experts_counter() {
    return std::getenv("LLAMA_EXPERT_COUNT") ? count_cb : nullptr;
}
