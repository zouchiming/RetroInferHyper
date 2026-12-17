#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <torch/extension.h>

// RAM-only key codes, in the same logical order used by the disk page table.
class HyperPagePQ {
    static constexpr int dim = 128;
    static constexpr int subspaces = 16;
    static constexpr int centroids = 16;
    static constexpr int subdim = dim / subspaces;
    static constexpr int code_bytes = subspaces / 2;
    using Code = std::array<uint8_t, code_bytes>;
    using Clock = std::chrono::steady_clock;

public:
    struct Page {
        int index;
        float score;
    };

private:
    struct HeadScratch {
        std::vector<float> tables;
        std::vector<Page> pages;
        bool tables_ready = false;
        int64_t scored_clusters = 0, candidate_pages = 0, kept_pages = 0;
        double elapsed = 0;
    };

    const int heads_, stride_, queries_per_head_, keep_percent_, protect_clusters_;
    std::vector<Code> organized_;
    std::vector<HeadScratch> scratch_;
    torch::Tensor input_, books_, query_;
    int input_stride_ = 0;
    const uint8_t* input_codes_ = nullptr;

    void fill_tables(int head, HeadScratch& s) const {
        const auto* q = query_.data_ptr<float>() + int64_t(head) * queries_per_head_ * dim;
        const auto* book = books_.data_ptr<float>() + int64_t(head) * subspaces * centroids * subdim;
        for (int h = 0; h < queries_per_head_; ++h) {
            for (int m = 0; m < subspaces; ++m) {
                for (int c = 0; c < centroids; ++c) {
                    float dot = 0;
                    for (int j = 0; j < subdim; ++j)
                        dot += q[h * dim + m * subdim + j] * book[(m * centroids + c) * subdim + j];
                    s.tables[(h * subspaces + m) * centroids + c] = dot;
                }
            }
        }
        s.tables_ready = true;
    }

    float score(const Code& code, const HeadScratch& s) const {
        float best = -std::numeric_limits<float>::infinity();
        const auto* lut = s.tables.data();
        for (int h = 0; h < queries_per_head_; ++h) {
            float value = 0;
            for (int i = 0; i < code_bytes; ++i) {
                const int packed = code[i];
                value += lut[(2 * i) * centroids + (packed & 15)] +
                         lut[(2 * i + 1) * centroids + (packed >> 4)];
            }
            best = std::max(best, value);
            lut += subspaces * centroids;
        }
        return best;
    }

public:
    HyperPagePQ(int heads, int stride, int queries_per_head, int max_pages,
                int keep_percent, int protect_clusters)
        : heads_(heads), stride_(stride), queries_per_head_(queries_per_head),
          keep_percent_(keep_percent), protect_clusters_(protect_clusters),
          organized_(int64_t(heads) * stride), scratch_(heads) {
        for (auto& s : scratch_) {
            s.tables.resize(queries_per_head * subspaces * centroids);
            s.pages.reserve(max_pages);
        }
    }

    void set_input(const torch::Tensor& codes, const torch::Tensor& books) {
        TORCH_CHECK(codes.device().is_cpu() && codes.is_contiguous() && codes.scalar_type() == at::kByte &&
                    codes.dim() == 3 && codes.size(0) <= heads_ && codes.size(2) == code_bytes,
                    "Invalid PQ code tensor");
        TORCH_CHECK(books.device().is_cpu() && books.is_contiguous() && books.scalar_type() == at::kFloat &&
                    books.dim() == 4 && books.size(0) == heads_ && books.size(1) == subspaces &&
                    books.size(2) == centroids && books.size(3) == subdim, "Invalid PQ codebooks");
        input_ = codes;
        books_ = books;
        input_stride_ = codes.size(1);
        input_codes_ = input_.data_ptr<uint8_t>();
    }

    void clear_input() {
        input_ = torch::Tensor();
        input_codes_ = nullptr;
    }

    void organize(int head, int input_head, int start, const int* tokens, int count) {
        auto* dst = organized_.data() + int64_t(head) * stride_ + start;
        const auto* src = input_codes_ + int64_t(input_head) * input_stride_ * code_bytes;
        for (int j = 0; j < count; ++j)
            std::memcpy(dst[j].data(), src + int64_t(tokens[j]) * code_bytes, code_bytes);
    }

    void set_query(const torch::Tensor& input) {
        TORCH_CHECK(input.device().is_cpu() && input.is_contiguous() && input.scalar_type() == at::kFloat &&
                    input.dim() == 3 && input.size(0) == heads_ && input.size(1) == queries_per_head_ &&
                    input.size(2) == dim, "Invalid PQ query tensor");
        query_ = input;
        for (auto& s : scratch_) s.tables_ready = false;
    }

    // nullptr means the cluster can use the normal full-read and admission path.
    void score_tokens(int head, int start, int count, float* out) {
        auto& s = scratch_.at(head);
        if (!s.tables_ready) fill_tables(head, s);
        const auto* codes = organized_.data() + int64_t(head) * stride_ + start;
        for (int i = 0; i < count; ++i) out[i] = score(codes[i], s);
    }

    const std::vector<Page>* select_pages(int head, int rank, int start, int pages,
                                          int tail, int block_size) {
        const int keep = std::max(1, (pages * keep_percent_ + 99) / 100);
        if (keep >= pages || rank < protect_clusters_) return nullptr;
        const auto begin = Clock::now();
        auto& s = scratch_[head];
        if (!s.tables_ready) fill_tables(head, s);
        s.pages.clear();
        const auto* codes = organized_.data() + int64_t(head) * stride_ + start;
        for (int page = 0; page < pages; ++page) {
            float best = -std::numeric_limits<float>::infinity();
            const int length = page + 1 == pages ? tail : block_size;
            for (int lane = 0; lane < length; ++lane)
                best = std::max(best, score(codes[page * block_size + lane], s));
            s.pages.push_back({page, best});
        }
        std::partial_sort(s.pages.begin(), s.pages.begin() + keep, s.pages.end(),
                          [](const Page& a, const Page& b) {
                              if (a.score == b.score) return a.index < b.index;
                              return a.score > b.score;
                          });
        s.pages.resize(keep);
        std::sort(s.pages.begin(), s.pages.end(), [](const Page& a, const Page& b) { return a.index < b.index; });
        ++s.scored_clusters;
        s.candidate_pages += pages;
        s.kept_pages += keep;
        s.elapsed += std::chrono::duration<double>(Clock::now() - begin).count();
        return &s.pages;
    }

    torch::Tensor save_codes() const {
        auto result = torch::empty({heads_, stride_, code_bytes}, torch::dtype(torch::kUInt8));
        std::memcpy(result.data_ptr<uint8_t>(), organized_.data(), organized_.size() * sizeof(Code));
        return result;
    }

    void load_codes(const torch::Tensor& codes, const torch::Tensor& books) {
        TORCH_CHECK(codes.dim() == 3 && codes.size(0) == heads_ && codes.size(1) == stride_,
                    "Invalid persisted PQ code shape");
        set_input(codes, books);
        std::memcpy(organized_.data(), input_codes_, organized_.size() * sizeof(Code));
        clear_input();
    }

    std::array<double, 5> stats() const {
        std::array<double, 5> result{};
        for (const auto& s : scratch_) {
            result[0] += s.scored_clusters;
            result[1] += s.candidate_pages;
            result[2] += s.kept_pages;
            result[3] += s.elapsed;
        }
        result[4] = organized_.size() * sizeof(Code) + (books_.defined() ? books_.nbytes() : 0);
        return result;
    }
};
