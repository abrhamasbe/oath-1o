// ============================================================================
// `paged_kv_512k.cpp` — 2-Tier 4GB VRAM Hot Window + 16GB RAM Sparse-Paged Q4
// KV Cache + True Online-Softmax SDPA + Partial YaRN 512K RoPE + Real Vulkan
// 1.2 SPIR-V Compute Pipeline & Intel Arc A530M Guardrail
// ============================================================================

#include "oath_runtime.hpp"
#include "vulkan_spirv_kernels.hpp"

#include <stdexcept>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define VKAPI_CALL __stdcall
#else
#include <dlfcn.h>
#define VKAPI_CALL
#endif

namespace oath {

namespace {

void quantize_f32_to_q4_0_slice(const float* src, size_t n_elems, uint8_t* dst_blocks) {
    const size_t n_blocks = (n_elems + 31) / 32;
    for (size_t b = 0; b < n_blocks; ++b) {
        float amax = 0.0f;
        float block_vals[32]{};
        for (size_t j = 0; j < 32; ++j) {
            const size_t idx = b * 32 + j;
            const float v = (idx < n_elems) ? src[idx] : 0.0f;
            block_vals[j] = v;
            amax = std::max(amax, std::abs(v));
        }
        const uint16_t d_fp16 = fp32_to_fp16(amax / 7.0f);
        const float d_eff = fp16_to_fp32(d_fp16);
        const float inv_d = (d_eff == 0.0f) ? 0.0f : (1.0f / d_eff);

        uint8_t* blk = dst_blocks + b * 18;
        std::memcpy(blk, &d_fp16, sizeof(uint16_t));
        uint8_t* qs = blk + 2;
        for (size_t j = 0; j < 16; ++j) {
            const int q0 = std::clamp(static_cast<int>(std::lround(block_vals[j] * inv_d)), -8, 7) + 8;
            const int q1 = std::clamp(static_cast<int>(std::lround(block_vals[j + 16] * inv_d)), -8, 7) + 8;
            qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void quantize_kv_heads_q4_0(
    const float* src_all_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    size_t q4_bytes_per_head,
    std::vector<uint8_t>& dst
) {
    dst.resize(static_cast<size_t>(num_kv_heads) * q4_bytes_per_head);
    for (uint32_t h = 0; h < num_kv_heads; ++h) {
        quantize_f32_to_q4_0_slice(
            src_all_heads + static_cast<size_t>(h) * head_dim,
            head_dim,
            dst.data() + static_cast<size_t>(h) * q4_bytes_per_head
        );
    }
}

float dot_q4_head(const uint8_t* q4_head_ptr, const float* q_fp32, size_t head_dim) noexcept {
    if ((head_dim % 32) == 0) {
        return vec_dot_q4_0_f32(q4_head_ptr, q_fp32, head_dim);
    }
    float tmp[256]{};
    dequantize_q4_0_row(q4_head_ptr, head_dim, tmp);
    double sum = 0.0;
    for (size_t d = 0; d < head_dim; ++d) {
        sum += static_cast<double>(tmp[d]) * static_cast<double>(q_fp32[d]);
    }
    return static_cast<float>(sum);
}

// Validated 388-word SPIR-V 1.0 Compute Shader (`local_size_x = 64`):
//   set=0, binding=0: readonly buffer BufW { float w[]; }
//   set=0, binding=1: readonly buffer BufX { float x[]; }
//   set=0, binding=2: buffer BufY { float y[]; }
//   set=0, binding=3: readonly buffer Dims { uint rows; uint cols; }
constexpr uint32_t kMatvecF32Spirv[] = {
    0x07230203u, 0x00010000u, 0x00000000u, 0x0000003eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000009u,
    0x00060010u, 0x00000001u, 0x00000011u, 0x00000040u, 0x00000001u, 0x00000001u, 0x00040047u, 0x00000009u,
    0x0000000bu, 0x0000001cu, 0x00040047u, 0x0000000bu, 0x00000006u, 0x00000004u, 0x00050048u, 0x0000000cu,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x0000000cu, 0x00000003u, 0x00050048u, 0x0000000du,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x0000000du, 0x00000003u, 0x00050048u, 0x0000000eu,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x0000000eu, 0x00000003u, 0x00040048u, 0x0000000cu,
    0x00000000u, 0x00000018u, 0x00040048u, 0x0000000du, 0x00000000u, 0x00000018u, 0x00040047u, 0x00000012u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000012u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000013u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000014u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000014u, 0x00000021u, 0x00000002u, 0x00050048u, 0x00000016u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000016u, 0x00000001u, 0x00000023u, 0x00000004u,
    0x00040048u, 0x00000016u, 0x00000000u, 0x00000018u, 0x00040048u, 0x00000016u, 0x00000001u, 0x00000018u,
    0x00030047u, 0x00000016u, 0x00000003u, 0x00040047u, 0x00000018u, 0x00000022u, 0x00000000u, 0x00040047u,
    0x00000018u, 0x00000021u, 0x00000003u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00040015u, 0x00000004u, 0x00000020u, 0x00000000u, 0x00030016u, 0x00000005u, 0x00000020u, 0x00020014u,
    0x00000006u, 0x00040017u, 0x00000007u, 0x00000004u, 0x00000003u, 0x00040020u, 0x00000008u, 0x00000001u,
    0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x00040020u, 0x0000000au, 0x00000001u,
    0x00000004u, 0x0003001du, 0x0000000bu, 0x00000005u, 0x0003001eu, 0x0000000cu, 0x0000000bu, 0x0003001eu,
    0x0000000du, 0x0000000bu, 0x0003001eu, 0x0000000eu, 0x0000000bu, 0x00040020u, 0x0000000fu, 0x00000002u,
    0x0000000cu, 0x00040020u, 0x00000010u, 0x00000002u, 0x0000000du, 0x00040020u, 0x00000011u, 0x00000002u,
    0x0000000eu, 0x0004003bu, 0x0000000fu, 0x00000012u, 0x00000002u, 0x0004003bu, 0x00000010u, 0x00000013u,
    0x00000002u, 0x0004003bu, 0x00000011u, 0x00000014u, 0x00000002u, 0x00040020u, 0x00000015u, 0x00000002u,
    0x00000005u, 0x0004001eu, 0x00000016u, 0x00000004u, 0x00000004u, 0x00040020u, 0x00000017u, 0x00000002u,
    0x00000016u, 0x0004003bu, 0x00000017u, 0x00000018u, 0x00000002u, 0x00040020u, 0x00000019u, 0x00000002u,
    0x00000004u, 0x00040020u, 0x0000001au, 0x00000007u, 0x00000004u, 0x00040020u, 0x0000001bu, 0x00000007u,
    0x00000005u, 0x0004002bu, 0x00000004u, 0x0000001cu, 0x00000000u, 0x0004002bu, 0x00000004u, 0x0000001du,
    0x00000001u, 0x0004002bu, 0x00000005u, 0x0000001eu, 0x00000000u, 0x00050036u, 0x00000002u, 0x00000001u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x0000001fu, 0x0004003bu, 0x0000001au, 0x00000020u, 0x00000007u,
    0x0004003bu, 0x0000001bu, 0x00000021u, 0x00000007u, 0x00050041u, 0x0000000au, 0x00000022u, 0x00000009u,
    0x0000001cu, 0x0004003du, 0x00000004u, 0x00000023u, 0x00000022u, 0x00050041u, 0x00000019u, 0x00000024u,
    0x00000018u, 0x0000001cu, 0x0004003du, 0x00000004u, 0x00000025u, 0x00000024u, 0x00050041u, 0x00000019u,
    0x00000026u, 0x00000018u, 0x0000001du, 0x0004003du, 0x00000004u, 0x00000027u, 0x00000026u, 0x000500b0u,
    0x00000006u, 0x00000028u, 0x00000023u, 0x00000025u, 0x000300f7u, 0x0000002au, 0x00000000u, 0x000400fau,
    0x00000028u, 0x00000029u, 0x0000002au, 0x000200f8u, 0x00000029u, 0x0003003eu, 0x00000020u, 0x0000001cu,
    0x0003003eu, 0x00000021u, 0x0000001eu, 0x000200f9u, 0x0000002bu, 0x000200f8u, 0x0000002bu, 0x0004003du,
    0x00000004u, 0x0000002fu, 0x00000020u, 0x000500b0u, 0x00000006u, 0x00000030u, 0x0000002fu, 0x00000027u,
    0x000400f6u, 0x0000002eu, 0x0000002du, 0x00000000u, 0x000400fau, 0x00000030u, 0x0000002cu, 0x0000002eu,
    0x000200f8u, 0x0000002cu, 0x00050084u, 0x00000004u, 0x00000031u, 0x00000023u, 0x00000027u, 0x00050080u,
    0x00000004u, 0x00000032u, 0x00000031u, 0x0000002fu, 0x00060041u, 0x00000015u, 0x00000033u, 0x00000012u,
    0x0000001cu, 0x00000032u, 0x0004003du, 0x00000005u, 0x00000034u, 0x00000033u, 0x00060041u, 0x00000015u,
    0x00000035u, 0x00000013u, 0x0000001cu, 0x0000002fu, 0x0004003du, 0x00000005u, 0x00000036u, 0x00000035u,
    0x00050085u, 0x00000005u, 0x00000037u, 0x00000034u, 0x00000036u, 0x0004003du, 0x00000005u, 0x00000038u,
    0x00000021u, 0x00050081u, 0x00000005u, 0x00000039u, 0x00000038u, 0x00000037u, 0x0003003eu, 0x00000021u,
    0x00000039u, 0x000200f9u, 0x0000002du, 0x000200f8u, 0x0000002du, 0x00050080u, 0x00000004u, 0x0000003au,
    0x0000002fu, 0x0000001du, 0x0003003eu, 0x00000020u, 0x0000003au, 0x000200f9u, 0x0000002bu, 0x000200f8u,
    0x0000002eu, 0x0004003du, 0x00000005u, 0x0000003bu, 0x00000021u, 0x00060041u, 0x00000015u, 0x0000003cu,
    0x00000014u, 0x0000001cu, 0x00000023u, 0x0003003eu, 0x0000003cu, 0x0000003bu, 0x000200f9u, 0x0000002au,
    0x000200f8u, 0x0000002au, 0x000100fdu, 0x00010038u
};

} // namespace

// ============================================================================
// TwoTierPagedKVCache512K Implementation
// ============================================================================
TwoTierPagedKVCache512K::TwoTierPagedKVCache512K(const PagedKVConfig& cfg)
    : cfg_(cfg),
      kv_dim_(static_cast<size_t>(cfg.num_kv_heads) * static_cast<size_t>(cfg.head_dim)),
      q4_bytes_per_head_(((static_cast<size_t>(cfg.head_dim) + 31) / 32) * 18),
      q4_bytes_per_vec_(static_cast<size_t>(cfg.num_kv_heads) * q4_bytes_per_head_),
      attn_layers_(cfg.num_attn_layers),
      deltanet_states_(cfg.num_deltanet_layers),
      deltanet_conv_states_(cfg.num_deltanet_layers) {
    rotary_dim_ = std::max<uint32_t>(
        2u,
        (static_cast<uint32_t>(static_cast<float>(cfg.head_dim) * cfg.partial_rotary_factor) / 2u) * 2u
    );
    const uint32_t half_rot = rotary_dim_ / 2u;
    yarn_inv_freq_.resize(half_rot, 1.0f);

    const float factor = (cfg.yarn_enabled && cfg.yarn_factor > 1.0f) ? cfg.yarn_factor : 1.0f;
    eff_mscale_ = (cfg.yarn_enabled && cfg.yarn_factor > 1.0f) ? cfg.yarn_mscale : 1.0f;

    auto find_corr_dim = [&](float num_rotations) -> float {
        constexpr float two_pi = 6.283185307179586f;
        return static_cast<float>(rotary_dim_)
            * std::log(static_cast<float>(cfg.orig_max_pos) / (num_rotations * two_pi))
            / (2.0f * std::log(cfg.rope_theta));
    };

    float low = std::max(std::floor(find_corr_dim(cfg.yarn_beta_fast)), 0.0f);
    float high = std::min(std::ceil(find_corr_dim(cfg.yarn_beta_slow)), static_cast<float>(half_rot) - 1.0f);
    if (std::abs(high - low) < 1e-6f) {
        high += 0.001f;
    }

    for (uint32_t i = 0; i < half_rot; ++i) {
        const float pos_freq = std::pow(
            cfg.rope_theta,
            static_cast<float>(2u * i) / static_cast<float>(rotary_dim_)
        );
        const float inv_extrap = 1.0f / pos_freq;
        if (!cfg.yarn_enabled || factor <= 1.0f) {
            yarn_inv_freq_[i] = inv_extrap;
        } else {
            const float inv_interp = 1.0f / (factor * pos_freq);
            const float ramp = std::clamp((static_cast<float>(i) - low) / (high - low), 0.0f, 1.0f);
            const float ramp_mask = 1.0f - ramp;
            yarn_inv_freq_[i] = inv_interp * (1.0f - ramp_mask) + inv_extrap * ramp_mask;
        }
    }

    const size_t state_elems =
        static_cast<size_t>(cfg.linear_num_value_heads)
        * static_cast<size_t>(cfg.linear_key_head_dim)
        * static_cast<size_t>(cfg.linear_value_head_dim);
    const size_t conv_dim =
        2u * static_cast<size_t>(cfg.linear_num_key_heads) * static_cast<size_t>(cfg.linear_key_head_dim)
        + static_cast<size_t>(cfg.linear_num_value_heads) * static_cast<size_t>(cfg.linear_value_head_dim);
    const size_t conv_pad = (cfg.linear_conv_kernel_dim > 0) ? (cfg.linear_conv_kernel_dim - 1u) : 0u;

    for (auto& st : deltanet_states_) {
        st.assign(state_elems, 0.0f);
    }
    for (auto& cst : deltanet_conv_states_) {
        cst.assign(conv_dim * conv_pad, 0.0f);
    }
}

void TwoTierPagedKVCache512K::apply_yarn_rope_inplace(
    float* head_vec,
    uint32_t token_pos,
    float /*yarn_factor_override*/,
    uint32_t /*orig_max_pos_override*/,
    float /*rope_theta_override*/
) const noexcept {
    // Exact `_rotate_half` over leading `rotary_dim_` channels matching `apply_partial_rotary_pos_emb` in `layers.py`
    const uint32_t half = rotary_dim_ / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const float angle = static_cast<float>(token_pos) * yarn_inv_freq_[i];
        const float c = std::cos(angle) * eff_mscale_;
        const float s = std::sin(angle) * eff_mscale_;
        const float x1 = head_vec[i];
        const float x2 = head_vec[i + half];
        head_vec[i]        = x1 * c - x2 * s;
        head_vec[i + half] = x2 * c + x1 * s;
    }
}

void TwoTierPagedKVCache512K::commit_attention_kv(
    uint32_t attn_layer_idx,
    const float* k_fp32,
    const float* v_fp32,
    bool allow_cold_seal
) {
    if (attn_layer_idx >= attn_layers_.size() || committed_tokens_ >= cfg_.max_context_tokens) return;
    auto& tier = attn_layers_[attn_layer_idx];

    TokenQ4Entry entry{};
    entry.token_pos = committed_tokens_;
    quantize_kv_heads_q4_0(k_fp32, cfg_.num_kv_heads, cfg_.head_dim, q4_bytes_per_head_, entry.k_q4);
    quantize_kv_heads_q4_0(v_fp32, cfg_.num_kv_heads, cfg_.head_dim, q4_bytes_per_head_, entry.v_q4);

    if (tier.sink_vram.size() < cfg_.sink_tokens) {
        tier.sink_vram.push_back(std::move(entry));
        return;
    }

    tier.hot_vram.push_back(std::move(entry));

    if (allow_cold_seal && cfg_.page_size_tokens > 0) {
        while (tier.hot_vram.size() >= size_t{cfg_.hot_window_tokens} + cfg_.page_size_tokens) {
            seal_oldest_256_to_cold_ram(attn_layer_idx);
        }
    }
}

void TwoTierPagedKVCache512K::flush_pending_cold_seals() {
    if (cfg_.page_size_tokens == 0) return;
    for (uint32_t layer = 0; layer < attn_layers_.size(); ++layer) {
        while (attn_layers_[layer].hot_vram.size() >= size_t{cfg_.hot_window_tokens} + cfg_.page_size_tokens) {
            seal_oldest_256_to_cold_ram(layer);
        }
    }
}

void TwoTierPagedKVCache512K::seal_oldest_256_to_cold_ram(uint32_t attn_layer_idx) {
    auto& tier = attn_layers_[attn_layer_idx];
    const size_t P = cfg_.page_size_tokens;
    if (tier.hot_vram.size() < P) return;

    ColdRAMPage256 page{};
    page.start_token_pos = tier.hot_vram.front().token_pos;
    page.num_tokens = static_cast<uint32_t>(P);
    page.k_q4_blob.reserve(P * q4_bytes_per_vec_);
    page.v_q4_blob.reserve(P * q4_bytes_per_vec_);
    page.k_min.assign(kv_dim_, std::numeric_limits<float>::infinity());
    page.k_max.assign(kv_dim_, -std::numeric_limits<float>::infinity());

    std::vector<float> decoded_key(cfg_.head_dim);
    for (size_t t = 0; t < P; ++t) {
        const auto& tok = tier.hot_vram[t];
        page.k_q4_blob.insert(page.k_q4_blob.end(), tok.k_q4.begin(), tok.k_q4.end());
        page.v_q4_blob.insert(page.v_q4_blob.end(), tok.v_q4.begin(), tok.v_q4.end());
        for (size_t h = 0; h < cfg_.num_kv_heads; ++h) {
            dequantize_q4_0_row(tok.k_q4.data() + h * q4_bytes_per_head_, cfg_.head_dim, decoded_key.data());
            for (size_t d = 0; d < cfg_.head_dim; ++d) {
                const size_t idx = h * cfg_.head_dim + d;
                page.k_min[idx] = std::min(page.k_min[idx], decoded_key[d]);
                page.k_max[idx] = std::max(page.k_max[idx], decoded_key[d]);
            }
        }
    }

    tier.hot_vram.erase(tier.hot_vram.begin(), tier.hot_vram.begin() + static_cast<std::ptrdiff_t>(P));
    tier.cold_ram_pages.push_back(std::move(page));
}

void TwoTierPagedKVCache512K::compute_sparse_paged_attention(
    uint32_t attn_layer_idx,
    uint32_t kv_head_idx,
    const float* query_head_fp32,
    const float* cur_k_head_fp32,
    const float* cur_v_head_fp32,
    float* out_head_fp32
) const {
    const size_t hd = cfg_.head_dim;
    std::fill(out_head_fp32, out_head_fp32 + hd, 0.0f);
    if (attn_layer_idx >= attn_layers_.size() || kv_head_idx >= cfg_.num_kv_heads) {
        return;
    }

    const auto& tier = attn_layers_[attn_layer_idx];
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t head_byte_off = static_cast<size_t>(kv_head_idx) * q4_bytes_per_head_;

    // Numerically stable FlashAttention-style single-pass online softmax accumulator
    double max_logit = -1e300;
    double sum_exp = 0.0;
    std::vector<double> acc_v(hd, 0.0);
    std::vector<float> tmp_v(hd, 0.0f);

    auto attend_kv_pair = [&](float raw_dot, const float* v_ptr) {
        const double score = static_cast<double>(raw_dot * inv_sqrt_d);
        if (score > max_logit) {
            const double rescale = (sum_exp > 0.0) ? std::exp(max_logit - score) : 0.0;
            for (size_t d = 0; d < hd; ++d) {
                acc_v[d] = acc_v[d] * rescale + static_cast<double>(v_ptr[d]);
            }
            sum_exp = sum_exp * rescale + 1.0;
            max_logit = score;
        } else {
            const double w = std::exp(score - max_logit);
            for (size_t d = 0; d < hd; ++d) {
                acc_v[d] += w * static_cast<double>(v_ptr[d]);
            }
            sum_exp += w;
        }
    };

    // 1. Pinned Attention Sink VRAM tokens [0 .. sink_tokens)
    for (const auto& tok : tier.sink_vram) {
        const float dot = dot_q4_head(tok.k_q4.data() + head_byte_off, query_head_fp32, hd);
        dequantize_q4_0_row(tok.v_q4.data() + head_byte_off, hd, tmp_v.data());
        attend_kv_pair(dot, tmp_v.data());
    }

    // 2. Quest Top-B Cold Host RAM Pages (256 Q4_0 tokens per page)
    if (!tier.cold_ram_pages.empty() && cfg_.top_b_cold_pages > 0) {
        std::vector<uint32_t> top_pages = select_top_b_cold_pages(attn_layer_idx, kv_head_idx, query_head_fp32);
        std::sort(top_pages.begin(), top_pages.end());
        for (uint32_t p_idx : top_pages) {
            const auto& page = tier.cold_ram_pages[p_idx];
            for (uint32_t t = 0; t < page.num_tokens; ++t) {
                const size_t tok_base = static_cast<size_t>(t) * q4_bytes_per_vec_ + head_byte_off;
                const float dot = dot_q4_head(page.k_q4_blob.data() + tok_base, query_head_fp32, hd);
                dequantize_q4_0_row(page.v_q4_blob.data() + tok_base, hd, tmp_v.data());
                attend_kv_pair(dot, tmp_v.data());
            }
        }
    }

    // 3. Hot Sliding Window VRAM tokens
    for (const auto& tok : tier.hot_vram) {
        const float dot = dot_q4_head(tok.k_q4.data() + head_byte_off, query_head_fp32, hd);
        dequantize_q4_0_row(tok.v_q4.data() + head_byte_off, hd, tmp_v.data());
        attend_kv_pair(dot, tmp_v.data());
    }

    // 4. Current causal self-position (provisional `(k^(t), v^(t))` on loop step t)
    if (cur_k_head_fp32 && cur_v_head_fp32) {
        double self_dot = 0.0;
        for (size_t d = 0; d < hd; ++d) {
            self_dot += static_cast<double>(query_head_fp32[d]) * static_cast<double>(cur_k_head_fp32[d]);
        }
        attend_kv_pair(static_cast<float>(self_dot), cur_v_head_fp32);
    }

    const double inv_denom = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
    for (size_t d = 0; d < hd; ++d) {
        out_head_fp32[d] = static_cast<float>(acc_v[d] * inv_denom);
    }
}

void TwoTierPagedKVCache512K::finalize_token_commit() {
    if (committed_tokens_ < cfg_.max_context_tokens) {
        ++committed_tokens_;
    }
}

std::vector<uint32_t> TwoTierPagedKVCache512K::select_top_b_cold_pages(
    uint32_t attn_layer_idx,
    uint32_t kv_head_idx,
    const float* query_head_fp32
) const {
    if (attn_layer_idx >= attn_layers_.size()) return {};
    const auto& pages = attn_layers_[attn_layer_idx].cold_ram_pages;
    if (pages.empty()) return {};

    const size_t hd = cfg_.head_dim;
    const size_t head_offset = static_cast<size_t>(kv_head_idx) * hd;

    std::vector<std::pair<float, uint32_t>> scored;
    scored.reserve(pages.size());
    for (uint32_t p_idx = 0; p_idx < pages.size(); ++p_idx) {
        const float* kmin = pages[p_idx].k_min.data() + head_offset;
        const float* kmax = pages[p_idx].k_max.data() + head_offset;
        float upper_dot = 0.0f;
        for (size_t d = 0; d < hd; ++d) {
            const float q = query_head_fp32[d];
            upper_dot += std::max(q * kmin[d], q * kmax[d]);
        }
        scored.emplace_back(upper_dot, p_idx);
    }

    const size_t k_keep = std::min<size_t>(cfg_.top_b_cold_pages, scored.size());
    std::partial_sort(
        scored.begin(),
        scored.begin() + static_cast<std::ptrdiff_t>(k_keep),
        scored.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; }
    );

    std::vector<uint32_t> chosen;
    chosen.reserve(k_keep);
    for (size_t i = 0; i < k_keep; ++i) chosen.push_back(scored[i].second);
    return chosen;
}

std::vector<float>& TwoTierPagedKVCache512K::deltanet_state(uint32_t deltanet_layer_idx) {
    return deltanet_states_.at(deltanet_layer_idx % deltanet_states_.size());
}

const std::vector<float>& TwoTierPagedKVCache512K::deltanet_state(uint32_t deltanet_layer_idx) const {
    return deltanet_states_.at(deltanet_layer_idx % deltanet_states_.size());
}

std::vector<float>& TwoTierPagedKVCache512K::deltanet_conv_state(uint32_t deltanet_layer_idx) {
    return deltanet_conv_states_.at(deltanet_layer_idx % deltanet_conv_states_.size());
}

const std::vector<float>& TwoTierPagedKVCache512K::deltanet_conv_state(uint32_t deltanet_layer_idx) const {
    return deltanet_conv_states_.at(deltanet_layer_idx % deltanet_conv_states_.size());
}

TwoTierPagedKVCache512K::CacheSnapshot TwoTierPagedKVCache512K::capture_snapshot() const {
    return CacheSnapshot{
        committed_tokens_,
        attn_layers_,
        deltanet_states_,
        deltanet_conv_states_
    };
}

void TwoTierPagedKVCache512K::restore_snapshot(CacheSnapshot snap) {
    committed_tokens_ = snap.committed_tokens;
    attn_layers_ = std::move(snap.attn_layers);
    deltanet_states_ = std::move(snap.deltanet_states);
    deltanet_conv_states_ = std::move(snap.deltanet_conv_states);
}

TwoTierPagedKVCache512K::LightRollbackPoint TwoTierPagedKVCache512K::capture_light_rollback() const {
    LightRollbackPoint point{};
    point.committed_tokens = committed_tokens_;
    for (const auto& layer : attn_layers_) {
        point.sink_sizes.push_back(layer.sink_vram.size());
        point.hot_sizes.push_back(layer.hot_vram.size());
        point.cold_sizes.push_back(layer.cold_ram_pages.size());
    }
    point.deltanet_states = deltanet_states_;
    point.deltanet_conv_states = deltanet_conv_states_;
    return point;
}

void TwoTierPagedKVCache512K::restore_light_rollback(LightRollbackPoint point) {
    if (point.sink_sizes.size() != attn_layers_.size() || point.hot_sizes.size() != attn_layers_.size()
        || point.cold_sizes.size() != attn_layers_.size() || point.committed_tokens > committed_tokens_) {
        throw std::logic_error("Invalid KV rollback point");
    }
    for (size_t i = 0; i < attn_layers_.size(); ++i) {
        const auto& layer = attn_layers_[i];
        if (layer.cold_ram_pages.size() != point.cold_sizes[i] || layer.hot_vram.size() < point.hot_sizes[i]
            || layer.sink_vram.size() < point.sink_sizes[i]) {
            throw std::logic_error("KV rollback requires deferred cold-page sealing");
        }
    }
    for (size_t i = 0; i < attn_layers_.size(); ++i) {
        attn_layers_[i].hot_vram.resize(point.hot_sizes[i]);
        attn_layers_[i].sink_vram.resize(point.sink_sizes[i]);
    }
    committed_tokens_ = point.committed_tokens;
    deltanet_states_ = std::move(point.deltanet_states);
    deltanet_conv_states_ = std::move(point.deltanet_conv_states);
}

uint32_t TwoTierPagedKVCache512K::cold_page_count(uint32_t attn_layer_idx) const noexcept {
    if (attn_layer_idx >= attn_layers_.size()) return 0;
    return static_cast<uint32_t>(attn_layers_[attn_layer_idx].cold_ram_pages.size());
}

KVMemoryTelemetry TwoTierPagedKVCache512K::memory_telemetry() const noexcept {
    constexpr double MB = 1024.0 * 1024.0;
    const double deltanet_bytes =
        static_cast<double>(cfg_.num_deltanet_layers)
        * static_cast<double>(cfg_.linear_num_value_heads)
        * static_cast<double>(cfg_.linear_key_head_dim)
        * static_cast<double>(cfg_.linear_value_head_dim)
        * 2.0;

    size_t hot_bytes = 0;
    size_t cold_bytes = 0;
    uint32_t total_pages = 0;
    for (const auto& layer : attn_layers_) {
        hot_bytes += (layer.sink_vram.size() + layer.hot_vram.size()) * (2 * q4_bytes_per_vec_);
        for (const auto& pg : layer.cold_ram_pages) {
            cold_bytes += pg.k_q4_blob.size() + pg.v_q4_blob.size()
                        + (pg.k_min.size() + pg.k_max.size()) * sizeof(float);
        }
        total_pages += static_cast<uint32_t>(layer.cold_ram_pages.size());
    }
    const double scratch_page_bytes =
        static_cast<double>(cfg_.num_attn_layers) * cfg_.top_b_cold_pages * cfg_.page_size_tokens * (2 * q4_bytes_per_vec_);

    KVMemoryTelemetry tel{};
    tel.weights_vram_mb = cfg_.model_weights_vram_mb;
    tel.deltanet_state_vram_mb = deltanet_bytes / MB;
    tel.hot_kv_vram_mb = (static_cast<double>(hot_bytes) + scratch_page_bytes) / MB;
    tel.total_vram_used_mb =
        tel.weights_vram_mb + tel.deltanet_state_vram_mb + tel.hot_kv_vram_mb + cfg_.runtime_scratch_vram_mb;
    tel.cold_ram_kv_mb = static_cast<double>(cold_bytes) / MB;
    tel.total_committed_tokens = committed_tokens_;
    tel.cold_pages_allocated = total_pages;
    tel.fits_4gb_vram = (tel.total_vram_used_mb <= cfg_.vram_limit_mb);
    return tel;
}

// ============================================================================
// Dynamic Vulkan 1.2 Adapter Guardrail & Real SPIR-V Compute Pipeline
// ============================================================================
VulkanDeviceReport evaluate_vulkan_adapter_guardrail(
    const std::vector<VulkanAdapterCandidate>& candidates,
    const std::string& preferred_match,
    bool allow_igpu_fallback
) {
    VulkanDeviceReport rep{};
    rep.vulkan_loader_found = true;
    if (candidates.empty()) {
        rep.selected_ok = false;
        rep.diagnostic_message = "Zero Vulkan physical devices enumerated.";
        return rep;
    }

    int best_arc_idx = -1;
    int fallback_idx = -1;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        rep.enumerated_devices.push_back(
            c.name + " (" + std::to_string(static_cast<int>(c.dedicated_vram_mb)) + " MB)"
        );
        const bool is_uhd_igpu = (c.name.find("UHD") != std::string::npos);
        const bool matches_pref = c.device_type == 2u
            && (preferred_match.empty() || c.name.find(preferred_match) != std::string::npos);
        if (matches_pref && !is_uhd_igpu && best_arc_idx < 0) {
            best_arc_idx = static_cast<int>(i);
        } else if (fallback_idx < 0) {
            fallback_idx = static_cast<int>(i);
        }
    }

    if (best_arc_idx >= 0) {
        const auto& picked = candidates[static_cast<size_t>(best_arc_idx)];
        rep.selected_ok = true;
        rep.selected_device_index = best_arc_idx;
        rep.selected_device_name = picked.name;
        rep.dedicated_vram_mb = picked.dedicated_vram_mb;
        rep.is_discrete_or_arc = true;
        rep.diagnostic_message = "Locked discrete/Arc Vulkan device: " + picked.name;
        return rep;
    }

    if (allow_igpu_fallback && fallback_idx >= 0) {
        const auto& picked = candidates[static_cast<size_t>(fallback_idx)];
        rep.selected_ok = true;
        rep.selected_device_index = fallback_idx;
        rep.selected_device_name = picked.name;
        rep.dedicated_vram_mb = picked.dedicated_vram_mb;
        rep.is_discrete_or_arc = false;
        rep.diagnostic_message = "WARNING: Using fallback Vulkan ICD (--allow-igpu-fallback enabled): " + picked.name;
        return rep;
    }

    rep.selected_ok = false;
    rep.diagnostic_message =
        "GUARDRAIL BLOCKED: Intel Arc / discrete Vulkan GPU not matched (found only iGPU/software adapter). "
        "Pass --allow-igpu-fallback to override.";
    return rep;
}

namespace {

// Minimal Vulkan 1.0/1.2 C-ABI structures & handles (64-bit non-dispatchable handles per Vulkan spec)
using VkInstanceH = void*;
using VkPhysicalDeviceH = void*;
using VkDeviceH = void*;
using VkQueueH = void*;
using VkCommandBufferH = void*;

using VkBufferH = uint64_t;
using VkDeviceMemoryH = uint64_t;
using VkShaderModuleH = uint64_t;
using VkDescriptorSetLayoutH = uint64_t;
using VkPipelineLayoutH = uint64_t;
using VkPipelineH = uint64_t;
using VkDescriptorPoolH = uint64_t;
using VkDescriptorSetH = uint64_t;
using VkCommandPoolH = uint64_t;
using VkFenceH = uint64_t;

struct VkApplicationInfoMin {
    uint32_t sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};

struct VkInstanceCreateInfoMin {
    uint32_t sType;
    const void* pNext;
    uint32_t flags;
    const VkApplicationInfoMin* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};

struct VkPhysicalDevicePropertiesMin {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t limitsAndSparsePad[536];
};

struct VkMemoryTypeMin {
    uint32_t propertyFlags;
    uint32_t heapIndex;
};

struct VkMemoryHeapMin {
    uint64_t size;
    uint32_t flags;
    uint32_t reserved;
};

struct VkPhysicalDeviceMemoryPropertiesMin {
    uint32_t memoryTypeCount;
    VkMemoryTypeMin memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeapMin memoryHeaps[16];
};

struct VkExtent3DMin {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

struct VkQueueFamilyPropertiesMin {
    uint32_t queueFlags; // bit 1 (0x2) = VK_QUEUE_COMPUTE_BIT
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3DMin minImageTransferGranularity;
};

struct VkDeviceQueueCreateInfoMin {
    uint32_t sType; // 2
    const void* pNext;
    uint32_t flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};

struct VkDeviceCreateInfoMin {
    uint32_t sType; // 3
    const void* pNext;
    uint32_t flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfoMin* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};

struct VkBufferCreateInfoMin {
    uint32_t sType; // 12
    const void* pNext;
    uint32_t flags;
    uint64_t size;
    uint32_t usage; // 0x20 = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

struct VkMemoryRequirementsMin {
    uint64_t size;
    uint64_t alignment;
    uint32_t memoryTypeBits;
};

struct VkMemoryAllocateInfoMin {
    uint32_t sType; // 5
    const void* pNext;
    uint64_t allocationSize;
    uint32_t memoryTypeIndex;
};

struct VkShaderModuleCreateInfoMin {
    uint32_t sType; // 16
    const void* pNext;
    uint32_t flags;
    size_t codeSize;
    const uint32_t* pCode;
};

struct VkDescriptorSetLayoutBindingMin {
    uint32_t binding;
    uint32_t descriptorType; // 7 = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    uint32_t descriptorCount;
    uint32_t stageFlags;     // 0x20 = VK_SHADER_STAGE_COMPUTE_BIT
    const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfoMin {
    uint32_t sType; // 32
    const void* pNext;
    uint32_t flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBindingMin* pBindings;
};

struct VkPipelineLayoutCreateInfoMin {
    uint32_t sType; // 30
    const void* pNext;
    uint32_t flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayoutH* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const void* pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfoMin {
    uint32_t sType; // 18
    const void* pNext;
    uint32_t flags;
    uint32_t stage; // 0x20 = VK_SHADER_STAGE_COMPUTE_BIT
    VkShaderModuleH module;
    const char* pName;
    const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfoMin {
    uint32_t sType; // 29
    const void* pNext;
    uint32_t flags;
    VkPipelineShaderStageCreateInfoMin stage;
    VkPipelineLayoutH layout;
    VkPipelineH basePipelineHandle;
    int32_t basePipelineIndex;
};

struct VkDescriptorPoolSizeMin {
    uint32_t type;
    uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfoMin {
    uint32_t sType; // 33
    const void* pNext;
    uint32_t flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSizeMin* pPoolSizes;
};

struct VkDescriptorSetAllocateInfoMin {
    uint32_t sType; // 34
    const void* pNext;
    VkDescriptorPoolH descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayoutH* pSetLayouts;
};

struct VkDescriptorBufferInfoMin {
    VkBufferH buffer;
    uint64_t offset;
    uint64_t range;
};

struct VkWriteDescriptorSetMin {
    uint32_t sType; // 35
    const void* pNext;
    VkDescriptorSetH dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfoMin* pBufferInfo;
    const void* pTexelBufferView;
};

struct VkCommandPoolCreateInfoMin {
    uint32_t sType; // 39
    const void* pNext;
    uint32_t flags; // 0x2 = RESET_COMMAND_BUFFER_BIT
    uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfoMin {
    uint32_t sType; // 40
    const void* pNext;
    VkCommandPoolH commandPool;
    uint32_t level; // 0 = PRIMARY
    uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfoMin {
    uint32_t sType; // 42
    const void* pNext;
    uint32_t flags; // 0x1 = ONE_TIME_SUBMIT_BIT
    const void* pInheritanceInfo;
};

struct VkSubmitInfoMin {
    uint32_t sType; // 4
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const void* pWaitSemaphores;
    const uint32_t* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBufferH* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const void* pSignalSemaphores;
};

struct VkFenceCreateInfoMin {
    uint32_t sType; // 8
    const void* pNext;
    uint32_t flags;
};

using PFN_vkCreateInstance = int32_t (VKAPI_CALL*)(const VkInstanceCreateInfoMin*, const void*, VkInstanceH*);
using PFN_vkDestroyInstance = void (VKAPI_CALL*)(VkInstanceH, const void*);
using PFN_vkEnumeratePhysicalDevices = int32_t (VKAPI_CALL*)(VkInstanceH, uint32_t*, VkPhysicalDeviceH*);
using PFN_vkGetPhysicalDeviceProperties = void (VKAPI_CALL*)(VkPhysicalDeviceH, VkPhysicalDevicePropertiesMin*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (VKAPI_CALL*)(VkPhysicalDeviceH, VkPhysicalDeviceMemoryPropertiesMin*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (VKAPI_CALL*)(VkPhysicalDeviceH, uint32_t*, VkQueueFamilyPropertiesMin*);
using PFN_vkCreateDevice = int32_t (VKAPI_CALL*)(VkPhysicalDeviceH, const VkDeviceCreateInfoMin*, const void*, VkDeviceH*);
using PFN_vkDestroyDevice = void (VKAPI_CALL*)(VkDeviceH, const void*);
using PFN_vkGetDeviceQueue = void (VKAPI_CALL*)(VkDeviceH, uint32_t, uint32_t, VkQueueH*);
using PFN_vkCreateBuffer = int32_t (VKAPI_CALL*)(VkDeviceH, const VkBufferCreateInfoMin*, const void*, VkBufferH*);
using PFN_vkDestroyBuffer = void (VKAPI_CALL*)(VkDeviceH, VkBufferH, const void*);
using PFN_vkGetBufferMemoryRequirements = void (VKAPI_CALL*)(VkDeviceH, VkBufferH, VkMemoryRequirementsMin*);
using PFN_vkAllocateMemory = int32_t (VKAPI_CALL*)(VkDeviceH, const VkMemoryAllocateInfoMin*, const void*, VkDeviceMemoryH*);
using PFN_vkFreeMemory = void (VKAPI_CALL*)(VkDeviceH, VkDeviceMemoryH, const void*);
using PFN_vkBindBufferMemory = int32_t (VKAPI_CALL*)(VkDeviceH, VkBufferH, VkDeviceMemoryH, uint64_t);
using PFN_vkMapMemory = int32_t (VKAPI_CALL*)(VkDeviceH, VkDeviceMemoryH, uint64_t, uint64_t, uint32_t, void**);
using PFN_vkUnmapMemory = void (VKAPI_CALL*)(VkDeviceH, VkDeviceMemoryH);
using PFN_vkCreateShaderModule = int32_t (VKAPI_CALL*)(VkDeviceH, const VkShaderModuleCreateInfoMin*, const void*, VkShaderModuleH*);
using PFN_vkDestroyShaderModule = void (VKAPI_CALL*)(VkDeviceH, VkShaderModuleH, const void*);
using PFN_vkCreateDescriptorSetLayout = int32_t (VKAPI_CALL*)(VkDeviceH, const VkDescriptorSetLayoutCreateInfoMin*, const void*, VkDescriptorSetLayoutH*);
using PFN_vkDestroyDescriptorSetLayout = void (VKAPI_CALL*)(VkDeviceH, VkDescriptorSetLayoutH, const void*);
using PFN_vkCreatePipelineLayout = int32_t (VKAPI_CALL*)(VkDeviceH, const VkPipelineLayoutCreateInfoMin*, const void*, VkPipelineLayoutH*);
using PFN_vkDestroyPipelineLayout = void (VKAPI_CALL*)(VkDeviceH, VkPipelineLayoutH, const void*);
using PFN_vkCreateComputePipelines = int32_t (VKAPI_CALL*)(VkDeviceH, uint64_t, uint32_t, const VkComputePipelineCreateInfoMin*, const void*, VkPipelineH*);
using PFN_vkDestroyPipeline = void (VKAPI_CALL*)(VkDeviceH, VkPipelineH, const void*);
using PFN_vkCreateDescriptorPool = int32_t (VKAPI_CALL*)(VkDeviceH, const VkDescriptorPoolCreateInfoMin*, const void*, VkDescriptorPoolH*);
using PFN_vkDestroyDescriptorPool = void (VKAPI_CALL*)(VkDeviceH, VkDescriptorPoolH, const void*);
using PFN_vkAllocateDescriptorSets = int32_t (VKAPI_CALL*)(VkDeviceH, const VkDescriptorSetAllocateInfoMin*, VkDescriptorSetH*);
using PFN_vkUpdateDescriptorSets = void (VKAPI_CALL*)(VkDeviceH, uint32_t, const VkWriteDescriptorSetMin*, uint32_t, const void*);
using PFN_vkCreateCommandPool = int32_t (VKAPI_CALL*)(VkDeviceH, const VkCommandPoolCreateInfoMin*, const void*, VkCommandPoolH*);
using PFN_vkDestroyCommandPool = void (VKAPI_CALL*)(VkDeviceH, VkCommandPoolH, const void*);
using PFN_vkAllocateCommandBuffers = int32_t (VKAPI_CALL*)(VkDeviceH, const VkCommandBufferAllocateInfoMin*, VkCommandBufferH*);
using PFN_vkResetCommandBuffer = int32_t (VKAPI_CALL*)(VkCommandBufferH, uint32_t);
using PFN_vkBeginCommandBuffer = int32_t (VKAPI_CALL*)(VkCommandBufferH, const VkCommandBufferBeginInfoMin*);
using PFN_vkEndCommandBuffer = int32_t (VKAPI_CALL*)(VkCommandBufferH);
using PFN_vkCmdBindPipeline = void (VKAPI_CALL*)(VkCommandBufferH, uint32_t, VkPipelineH);
using PFN_vkCmdBindDescriptorSets = void (VKAPI_CALL*)(VkCommandBufferH, uint32_t, VkPipelineLayoutH, uint32_t, uint32_t, const VkDescriptorSetH*, uint32_t, const uint32_t*);
using PFN_vkCmdDispatch = void (VKAPI_CALL*)(VkCommandBufferH, uint32_t, uint32_t, uint32_t);
using PFN_vkCreateFence = int32_t (VKAPI_CALL*)(VkDeviceH, const VkFenceCreateInfoMin*, const void*, VkFenceH*);
using PFN_vkDestroyFence = void (VKAPI_CALL*)(VkDeviceH, VkFenceH, const void*);
using PFN_vkResetFences = int32_t (VKAPI_CALL*)(VkDeviceH, uint32_t, const VkFenceH*);
using PFN_vkWaitForFences = int32_t (VKAPI_CALL*)(VkDeviceH, uint32_t, const VkFenceH*, uint32_t, uint64_t);
using PFN_vkQueueSubmit = int32_t (VKAPI_CALL*)(VkQueueH, uint32_t, const VkSubmitInfoMin*, VkFenceH);

} // namespace

VulkanDeviceReport select_intel_arc_vulkan_device(
    const std::string& preferred_match,
    bool allow_igpu_fallback
) {
    VulkanDeviceReport rep{};
#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    auto load_sym = [&](const char* name) -> void* {
        return lib ? reinterpret_cast<void*>(GetProcAddress(lib, name)) : nullptr;
    };
    auto close_lib = [&]() { if (lib) FreeLibrary(lib); };
#else
    void* lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    auto load_sym = [&](const char* name) -> void* {
        return lib ? dlsym(lib, name) : nullptr;
    };
    auto close_lib = [&]() { if (lib) dlclose(lib); };
#endif

    if (!lib) {
        rep.vulkan_loader_found = false;
        rep.diagnostic_message =
            "Vulkan loader not present on host; executing CPU reference kernels. "
            "On Lenovo LOQ Windows 11, install Intel Arc Graphics Driver >= 32.0.101 for Vulkan 1.3.";
        return rep;
    }

    const auto fn_create = reinterpret_cast<PFN_vkCreateInstance>(load_sym("vkCreateInstance"));
    const auto fn_destroy = reinterpret_cast<PFN_vkDestroyInstance>(load_sym("vkDestroyInstance"));
    const auto fn_enum = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(load_sym("vkEnumeratePhysicalDevices"));
    const auto fn_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(load_sym("vkGetPhysicalDeviceProperties"));
    const auto fn_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(load_sym("vkGetPhysicalDeviceMemoryProperties"));

    if (!fn_create || !fn_destroy || !fn_enum || !fn_props || !fn_mem) {
        close_lib();
        rep.vulkan_loader_found = true;
        rep.diagnostic_message = "Incomplete Vulkan entrypoints in loader.";
        return rep;
    }

    VkApplicationInfoMin app{0, nullptr, "oath-runtime", 1, "octanon", 1, (1u << 22) | (2u << 12)};
    VkInstanceCreateInfoMin ci{1, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstanceH instance = nullptr;
    if (fn_create(&ci, nullptr, &instance) != 0 || !instance) {
        close_lib();
        rep.vulkan_loader_found = true;
        rep.diagnostic_message = "vkCreateInstance returned no active ICD driver.";
        return rep;
    }

    uint32_t dev_count = 0;
    fn_enum(instance, &dev_count, nullptr);
    std::vector<VulkanAdapterCandidate> cands;
    if (dev_count > 0) {
        std::vector<VkPhysicalDeviceH> phys_devs(dev_count, nullptr);
        fn_enum(instance, &dev_count, phys_devs.data());
        cands.reserve(dev_count);
        for (uint32_t i = 0; i < dev_count; ++i) {
            VkPhysicalDevicePropertiesMin p{};
            VkPhysicalDeviceMemoryPropertiesMin mp{};
            fn_props(phys_devs[i], &p);
            fn_mem(phys_devs[i], &mp);
            uint64_t local_bytes = 0;
            for (uint32_t h = 0; h < mp.memoryHeapCount && h < 16; ++h) {
                if (mp.memoryHeaps[h].flags & 0x1u) {
                    local_bytes = std::max(local_bytes, mp.memoryHeaps[h].size);
                }
            }
            cands.push_back(VulkanAdapterCandidate{
                std::string(p.deviceName),
                p.deviceType,
                static_cast<double>(local_bytes) / (1024.0 * 1024.0)
            });
        }
    }

    fn_destroy(instance, nullptr);
    close_lib();
    return evaluate_vulkan_adapter_guardrail(cands, preferred_match, allow_igpu_fallback);
}

struct VulkanComputeEngine::Impl {
#if defined(_WIN32)
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    VkInstanceH instance = nullptr;
    VkPhysicalDeviceH phys_dev = nullptr;
    VkDeviceH device = nullptr;
    VkQueueH queue = nullptr;
    uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryPropertiesMin mem_props{};

    std::array<VkShaderModuleH, 3> shader_modules{};
    VkDescriptorSetLayoutH dsl = 0;
    VkPipelineLayoutH pipe_layout = 0;
    std::array<VkPipelineH, 3> pipelines{};
    VkDescriptorPoolH desc_pool = 0;
    VkDescriptorSetH desc_set = 0;
    VkCommandPoolH cmd_pool = 0;
    VkCommandBufferH cmd_buf = nullptr;
    VkFenceH fence = 0;
    bool ready = false;

    PFN_vkDestroyInstance fn_destroy_instance = nullptr;
    PFN_vkDestroyDevice fn_destroy_device = nullptr;
    PFN_vkCreateBuffer fn_create_buffer = nullptr;
    PFN_vkDestroyBuffer fn_destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements fn_buf_mem_req = nullptr;
    PFN_vkAllocateMemory fn_alloc_mem = nullptr;
    PFN_vkFreeMemory fn_free_mem = nullptr;
    PFN_vkBindBufferMemory fn_bind_buf_mem = nullptr;
    PFN_vkMapMemory fn_map_mem = nullptr;
    PFN_vkUnmapMemory fn_unmap_mem = nullptr;
    PFN_vkDestroyShaderModule fn_destroy_shader = nullptr;
    PFN_vkDestroyDescriptorSetLayout fn_destroy_dsl = nullptr;
    PFN_vkDestroyPipelineLayout fn_destroy_pipe_layout = nullptr;
    PFN_vkDestroyPipeline fn_destroy_pipeline = nullptr;
    PFN_vkDestroyDescriptorPool fn_destroy_desc_pool = nullptr;
    PFN_vkUpdateDescriptorSets fn_update_desc = nullptr;
    PFN_vkDestroyCommandPool fn_destroy_cmd_pool = nullptr;
    PFN_vkResetCommandBuffer fn_reset_cmd = nullptr;
    PFN_vkBeginCommandBuffer fn_begin_cmd = nullptr;
    PFN_vkEndCommandBuffer fn_end_cmd = nullptr;
    PFN_vkCmdBindPipeline fn_cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets fn_cmd_bind_desc = nullptr;
    PFN_vkCmdDispatch fn_cmd_dispatch = nullptr;
    PFN_vkDestroyFence fn_destroy_fence = nullptr;
    PFN_vkResetFences fn_reset_fences = nullptr;
    PFN_vkWaitForFences fn_wait_fences = nullptr;
    PFN_vkQueueSubmit fn_queue_submit = nullptr;

    void* sym(const char* name) const {
#if defined(_WIN32)
        return lib ? reinterpret_cast<void*>(GetProcAddress(lib, name)) : nullptr;
#else
        return lib ? dlsym(lib, name) : nullptr;
#endif
    }

    int32_t find_host_coherent_mem_type(uint32_t type_bits) const {
        constexpr uint32_t kHostVisibleCoherent = 0x02u | 0x04u;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount && i < 32; ++i) {
            if ((type_bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & kHostVisibleCoherent) == kHostVisibleCoherent)) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    }

    ~Impl() {
        if (device) {
            if (fence && fn_destroy_fence) fn_destroy_fence(device, fence, nullptr);
            if (cmd_pool && fn_destroy_cmd_pool) fn_destroy_cmd_pool(device, cmd_pool, nullptr);
            if (desc_pool && fn_destroy_desc_pool) fn_destroy_desc_pool(device, desc_pool, nullptr);
            for (auto pipeline : pipelines) if (pipeline && fn_destroy_pipeline) fn_destroy_pipeline(device, pipeline, nullptr);
            if (pipe_layout && fn_destroy_pipe_layout) fn_destroy_pipe_layout(device, pipe_layout, nullptr);
            if (dsl && fn_destroy_dsl) fn_destroy_dsl(device, dsl, nullptr);
            for (auto shader : shader_modules) if (shader && fn_destroy_shader) fn_destroy_shader(device, shader, nullptr);
            if (fn_destroy_device) fn_destroy_device(device, nullptr);
        }
        if (instance && fn_destroy_instance) fn_destroy_instance(instance, nullptr);
        if (lib) {
#if defined(_WIN32)
            FreeLibrary(lib);
#else
            dlclose(lib);
#endif
        }
    }
};

VulkanComputeEngine::VulkanComputeEngine() : impl_(std::make_unique<Impl>()) {}
VulkanComputeEngine::~VulkanComputeEngine() = default;

bool VulkanComputeEngine::is_ready() const noexcept {
    return impl_ && impl_->ready;
}

bool VulkanComputeEngine::initialize(const std::string& preferred_match, bool allow_fallback_device) {
    impl_ = std::make_unique<Impl>();
#if defined(_WIN32)
    impl_->lib = LoadLibraryA("vulkan-1.dll");
#else
    impl_->lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!impl_->lib) impl_->lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!impl_->lib) {
        report_.vulkan_loader_found = false;
        report_.diagnostic_message = "Vulkan loader not found.";
        return false;
    }

    const auto fn_create_inst = reinterpret_cast<PFN_vkCreateInstance>(impl_->sym("vkCreateInstance"));
    impl_->fn_destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(impl_->sym("vkDestroyInstance"));
    const auto fn_enum_devs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(impl_->sym("vkEnumeratePhysicalDevices"));
    const auto fn_dev_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(impl_->sym("vkGetPhysicalDeviceProperties"));
    const auto fn_mem_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(impl_->sym("vkGetPhysicalDeviceMemoryProperties"));
    const auto fn_q_props = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(impl_->sym("vkGetPhysicalDeviceQueueFamilyProperties"));
    const auto fn_create_dev = reinterpret_cast<PFN_vkCreateDevice>(impl_->sym("vkCreateDevice"));
    impl_->fn_destroy_device = reinterpret_cast<PFN_vkDestroyDevice>(impl_->sym("vkDestroyDevice"));
    const auto fn_get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(impl_->sym("vkGetDeviceQueue"));
    impl_->fn_create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(impl_->sym("vkCreateBuffer"));
    impl_->fn_destroy_buffer = reinterpret_cast<PFN_vkDestroyBuffer>(impl_->sym("vkDestroyBuffer"));
    impl_->fn_buf_mem_req = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(impl_->sym("vkGetBufferMemoryRequirements"));
    impl_->fn_alloc_mem = reinterpret_cast<PFN_vkAllocateMemory>(impl_->sym("vkAllocateMemory"));
    impl_->fn_free_mem = reinterpret_cast<PFN_vkFreeMemory>(impl_->sym("vkFreeMemory"));
    impl_->fn_bind_buf_mem = reinterpret_cast<PFN_vkBindBufferMemory>(impl_->sym("vkBindBufferMemory"));
    impl_->fn_map_mem = reinterpret_cast<PFN_vkMapMemory>(impl_->sym("vkMapMemory"));
    impl_->fn_unmap_mem = reinterpret_cast<PFN_vkUnmapMemory>(impl_->sym("vkUnmapMemory"));
    const auto fn_create_shader = reinterpret_cast<PFN_vkCreateShaderModule>(impl_->sym("vkCreateShaderModule"));
    impl_->fn_destroy_shader = reinterpret_cast<PFN_vkDestroyShaderModule>(impl_->sym("vkDestroyShaderModule"));
    const auto fn_create_dsl = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(impl_->sym("vkCreateDescriptorSetLayout"));
    impl_->fn_destroy_dsl = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(impl_->sym("vkDestroyDescriptorSetLayout"));
    const auto fn_create_pl = reinterpret_cast<PFN_vkCreatePipelineLayout>(impl_->sym("vkCreatePipelineLayout"));
    impl_->fn_destroy_pipe_layout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(impl_->sym("vkDestroyPipelineLayout"));
    const auto fn_create_pipe = reinterpret_cast<PFN_vkCreateComputePipelines>(impl_->sym("vkCreateComputePipelines"));
    impl_->fn_destroy_pipeline = reinterpret_cast<PFN_vkDestroyPipeline>(impl_->sym("vkDestroyPipeline"));
    const auto fn_create_dpool = reinterpret_cast<PFN_vkCreateDescriptorPool>(impl_->sym("vkCreateDescriptorPool"));
    impl_->fn_destroy_desc_pool = reinterpret_cast<PFN_vkDestroyDescriptorPool>(impl_->sym("vkDestroyDescriptorPool"));
    const auto fn_alloc_dset = reinterpret_cast<PFN_vkAllocateDescriptorSets>(impl_->sym("vkAllocateDescriptorSets"));
    impl_->fn_update_desc = reinterpret_cast<PFN_vkUpdateDescriptorSets>(impl_->sym("vkUpdateDescriptorSets"));
    const auto fn_create_cpool = reinterpret_cast<PFN_vkCreateCommandPool>(impl_->sym("vkCreateCommandPool"));
    impl_->fn_destroy_cmd_pool = reinterpret_cast<PFN_vkDestroyCommandPool>(impl_->sym("vkDestroyCommandPool"));
    const auto fn_alloc_cbuf = reinterpret_cast<PFN_vkAllocateCommandBuffers>(impl_->sym("vkAllocateCommandBuffers"));
    impl_->fn_reset_cmd = reinterpret_cast<PFN_vkResetCommandBuffer>(impl_->sym("vkResetCommandBuffer"));
    impl_->fn_begin_cmd = reinterpret_cast<PFN_vkBeginCommandBuffer>(impl_->sym("vkBeginCommandBuffer"));
    impl_->fn_end_cmd = reinterpret_cast<PFN_vkEndCommandBuffer>(impl_->sym("vkEndCommandBuffer"));
    impl_->fn_cmd_bind_pipe = reinterpret_cast<PFN_vkCmdBindPipeline>(impl_->sym("vkCmdBindPipeline"));
    impl_->fn_cmd_bind_desc = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(impl_->sym("vkCmdBindDescriptorSets"));
    impl_->fn_cmd_dispatch = reinterpret_cast<PFN_vkCmdDispatch>(impl_->sym("vkCmdDispatch"));
    const auto fn_create_fence = reinterpret_cast<PFN_vkCreateFence>(impl_->sym("vkCreateFence"));
    impl_->fn_destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(impl_->sym("vkDestroyFence"));
    impl_->fn_reset_fences = reinterpret_cast<PFN_vkResetFences>(impl_->sym("vkResetFences"));
    impl_->fn_wait_fences = reinterpret_cast<PFN_vkWaitForFences>(impl_->sym("vkWaitForFences"));
    impl_->fn_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(impl_->sym("vkQueueSubmit"));

    if (!fn_create_inst || !fn_enum_devs || !fn_create_dev || !fn_create_shader || !fn_create_pipe || !impl_->fn_queue_submit) {
        report_.diagnostic_message = "Missing required Vulkan 1.2 compute symbols.";
        return false;
    }

    VkApplicationInfoMin app{0, nullptr, "oath-runtime", 1, "octanon", 1, (1u << 22) | (2u << 12)};
    VkInstanceCreateInfoMin ci{1, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    if (fn_create_inst(&ci, nullptr, &impl_->instance) != 0 || !impl_->instance) {
        report_.diagnostic_message = "vkCreateInstance failed.";
        return false;
    }

    uint32_t dev_count = 0;
    fn_enum_devs(impl_->instance, &dev_count, nullptr);
    if (dev_count == 0) return false;
    std::vector<VkPhysicalDeviceH> devs(dev_count, nullptr);
    fn_enum_devs(impl_->instance, &dev_count, devs.data());

    std::vector<VulkanAdapterCandidate> cands;
    for (uint32_t i = 0; i < dev_count; ++i) {
        VkPhysicalDevicePropertiesMin p{};
        VkPhysicalDeviceMemoryPropertiesMin mp{};
        fn_dev_props(devs[i], &p);
        fn_mem_props(devs[i], &mp);
        uint64_t local_bytes = 0;
        for (uint32_t h = 0; h < mp.memoryHeapCount && h < 16; ++h) {
            if (mp.memoryHeaps[h].flags & 0x1u) local_bytes = std::max(local_bytes, mp.memoryHeaps[h].size);
        }
        cands.push_back(VulkanAdapterCandidate{
            std::string(p.deviceName), p.deviceType, static_cast<double>(local_bytes) / (1024.0 * 1024.0)
        });
    }

    report_ = evaluate_vulkan_adapter_guardrail(cands, preferred_match, allow_fallback_device);
    if (!report_.selected_ok || report_.selected_device_index < 0) {
        return false;
    }

    impl_->phys_dev = devs[static_cast<size_t>(report_.selected_device_index)];
    fn_mem_props(impl_->phys_dev, &impl_->mem_props);

    uint32_t qf_count = 0;
    fn_q_props(impl_->phys_dev, &qf_count, nullptr);
    if (qf_count == 0) return false;
    std::vector<VkQueueFamilyPropertiesMin> qfs(qf_count);
    fn_q_props(impl_->phys_dev, &qf_count, qfs.data());

    bool found_compute_q = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & 0x2u) {
            impl_->queue_family = i;
            found_compute_q = true;
            break;
        }
    }
    if (!found_compute_q) return false;

    const float q_prio = 1.0f;
    VkDeviceQueueCreateInfoMin qci{2, nullptr, 0, impl_->queue_family, 1, &q_prio};
    VkDeviceCreateInfoMin dci{3, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
    if (fn_create_dev(impl_->phys_dev, &dci, nullptr, &impl_->device) != 0 || !impl_->device) {
        return false;
    }
    fn_get_queue(impl_->device, impl_->queue_family, 0, &impl_->queue);

    VkDescriptorSetLayoutBindingMin bindings[4]{
        {0, 7u, 1u, 0x20u, nullptr},
        {1, 7u, 1u, 0x20u, nullptr},
        {2, 7u, 1u, 0x20u, nullptr},
        {3, 7u, 1u, 0x20u, nullptr},
    };
    VkDescriptorSetLayoutCreateInfoMin dslci{32, nullptr, 0, 4u, bindings};
    if (fn_create_dsl(impl_->device, &dslci, nullptr, &impl_->dsl) != 0) return false;

    VkPipelineLayoutCreateInfoMin plci{30, nullptr, 0, 1u, &impl_->dsl, 0, nullptr};
    if (fn_create_pl(impl_->device, &plci, nullptr, &impl_->pipe_layout) != 0) return false;

    using namespace runtime::spirv;
    const VkShaderModuleCreateInfoMin shaders[] = {
        {16, nullptr, 0, sizeof(kMatbatchF32Spirv), kMatbatchF32Spirv},
        {16, nullptr, 0, sizeof(kMatbatchQ40Spirv), kMatbatchQ40Spirv},
        {16, nullptr, 0, sizeof(kMatbatchQ4KSpirv), kMatbatchQ4KSpirv},
    };
    for (size_t i = 0; i < impl_->pipelines.size(); ++i) {
        if (fn_create_shader(impl_->device, &shaders[i], nullptr, &impl_->shader_modules[i]) != 0) return false;
        VkComputePipelineCreateInfoMin cpci{};
        cpci.sType = 29;
        cpci.stage = VkPipelineShaderStageCreateInfoMin{18, nullptr, 0, 0x20u, impl_->shader_modules[i], "main", nullptr};
        cpci.layout = impl_->pipe_layout;
        cpci.basePipelineIndex = -1;
        if (fn_create_pipe(impl_->device, 0, 1u, &cpci, nullptr, &impl_->pipelines[i]) != 0) return false;
    }

    VkDescriptorPoolSizeMin psize{7u, 4u};
    VkDescriptorPoolCreateInfoMin dpci{33, nullptr, 0, 1u, 1u, &psize};
    if (fn_create_dpool(impl_->device, &dpci, nullptr, &impl_->desc_pool) != 0) return false;

    VkDescriptorSetAllocateInfoMin dsai{34, nullptr, impl_->desc_pool, 1u, &impl_->dsl};
    if (fn_alloc_dset(impl_->device, &dsai, &impl_->desc_set) != 0) return false;

    VkCommandPoolCreateInfoMin cp_ci{39, nullptr, 0x2u, impl_->queue_family};
    if (fn_create_cpool(impl_->device, &cp_ci, nullptr, &impl_->cmd_pool) != 0) return false;

    VkCommandBufferAllocateInfoMin cb_ai{40, nullptr, impl_->cmd_pool, 0u, 1u};
    if (fn_alloc_cbuf(impl_->device, &cb_ai, &impl_->cmd_buf) != 0) return false;

    VkFenceCreateInfoMin fci{8, nullptr, 0};
    if (fn_create_fence(impl_->device, &fci, nullptr, &impl_->fence) != 0) return false;

    impl_->ready = true;
    return true;
}

bool VulkanComputeEngine::dispatch_matvec_f32(
    const float* weight_row_major,
    const float* x_vec,
    float* y_out,
    uint32_t rows,
    uint32_t cols
) {
    return dispatch_matbatch_f32(weight_row_major, x_vec, y_out, rows, cols, 1);
}

bool VulkanComputeEngine::dispatch_matbatch_f32(const float* w, const float* x, float* y,
                                                uint32_t rows, uint32_t cols, uint32_t batch) {
    const uint64_t elements = uint64_t{rows} * cols;
    if (elements > std::numeric_limits<size_t>::max() / sizeof(float)) return false;
    return dispatch_matrix(0, w, static_cast<size_t>(elements) * sizeof(float), x, y, rows, cols, batch);
}

bool VulkanComputeEngine::dispatch_matbatch_q4_0(const uint8_t* w, size_t bytes, const float* x, float* y,
                                                 uint32_t rows, uint32_t cols, uint32_t batch) {
    if (cols % 32 || bytes != uint64_t{rows} * (cols / 32) * 18) return false;
    return dispatch_matrix(1, w, bytes, x, y, rows, cols, batch);
}

bool VulkanComputeEngine::dispatch_matbatch_q4_k(const uint8_t* w, size_t bytes, const float* x, float* y,
                                                 uint32_t rows, uint32_t cols, uint32_t batch) {
    if (cols % 256 || bytes != uint64_t{rows} * (cols / 256) * 144) return false;
    return dispatch_matrix(2, w, bytes, x, y, rows, cols, batch);
}

bool VulkanComputeEngine::dispatch_matrix(uint32_t pipeline_index, const void* weights, size_t weight_bytes,
                                          const float* input, float* output, uint32_t rows, uint32_t cols,
                                          uint32_t batch) {
    if (!is_ready() || !weights || !input || !output || rows == 0 || cols == 0 || batch == 0) return false;
    constexpr uint64_t max_storage_range = 128ull * 1024 * 1024;
    if (weight_bytes > max_storage_range || uint64_t{cols} * batch > max_storage_range / sizeof(float)
        || uint64_t{rows} * batch > max_storage_range / sizeof(float) || (uint64_t{rows} + 63) / 64 > 65535) {
        return false;
    }

    struct ScopedBuf {
        Impl* im = nullptr;
        VkBufferH buf = 0;
        VkDeviceMemoryH mem = 0;
        ~ScopedBuf() {
            if (im && im->device) {
                if (buf) im->fn_destroy_buffer(im->device, buf, nullptr);
                if (mem) im->fn_free_mem(im->device, mem, nullptr);
            }
        }
    };

    auto create_upload_buf = [&](const void* src_bytes, uint64_t n_bytes, ScopedBuf& out) -> bool {
        out.im = impl_.get();
        const uint64_t padded_bytes = (n_bytes + 3u) & ~uint64_t{3};
        VkBufferCreateInfoMin bci{12, nullptr, 0, padded_bytes, 0x20u, 0, 0, nullptr};
        if (impl_->fn_create_buffer(impl_->device, &bci, nullptr, &out.buf) != 0) return false;
        VkMemoryRequirementsMin req{};
        impl_->fn_buf_mem_req(impl_->device, out.buf, &req);
        const int32_t mt = impl_->find_host_coherent_mem_type(req.memoryTypeBits);
        if (mt < 0) return false;
        VkMemoryAllocateInfoMin mai{5, nullptr, req.size, static_cast<uint32_t>(mt)};
        if (impl_->fn_alloc_mem(impl_->device, &mai, nullptr, &out.mem) != 0) return false;
        if (impl_->fn_bind_buf_mem(impl_->device, out.buf, out.mem, 0) != 0) return false;
        if (src_bytes) {
            void* mapped = nullptr;
            if (impl_->fn_map_mem(impl_->device, out.mem, 0, padded_bytes, 0, &mapped) != 0 || !mapped) return false;
            std::memcpy(mapped, src_bytes, static_cast<size_t>(n_bytes));
            std::memset(static_cast<uint8_t*>(mapped) + n_bytes, 0, static_cast<size_t>(padded_bytes - n_bytes));
            impl_->fn_unmap_mem(impl_->device, out.mem);
        }
        return true;
    };

    const uint64_t w_bytes = (uint64_t{weight_bytes} + 3u) & ~uint64_t{3};
    const uint64_t x_bytes = uint64_t{cols} * batch * sizeof(float);
    const uint64_t y_bytes = uint64_t{rows} * batch * sizeof(float);
    const uint32_t dims[3] = {rows, cols, batch};

    ScopedBuf bw, bx, by, bd;
    if (!create_upload_buf(weights, weight_bytes, bw)) return false;
    if (!create_upload_buf(input, x_bytes, bx)) return false;
    if (!create_upload_buf(nullptr, y_bytes, by)) return false;
    if (!create_upload_buf(dims, sizeof(dims), bd)) return false;

    VkDescriptorBufferInfoMin dbi[4]{
        {bw.buf, 0, w_bytes},
        {bx.buf, 0, x_bytes},
        {by.buf, 0, y_bytes},
        {bd.buf, 0, sizeof(dims)},
    };
    VkWriteDescriptorSetMin writes[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i] = VkWriteDescriptorSetMin{35, nullptr, impl_->desc_set, i, 0, 1u, 7u, nullptr, &dbi[i], nullptr};
    }
    impl_->fn_update_desc(impl_->device, 4u, writes, 0, nullptr);

    impl_->fn_reset_cmd(impl_->cmd_buf, 0);
    VkCommandBufferBeginInfoMin bi{42, nullptr, 0x1u, nullptr};
    if (impl_->fn_begin_cmd(impl_->cmd_buf, &bi) != 0) return false;
    impl_->fn_cmd_bind_pipe(impl_->cmd_buf, 1u /*VK_PIPELINE_BIND_POINT_COMPUTE*/, impl_->pipelines[pipeline_index]);
    impl_->fn_cmd_bind_desc(impl_->cmd_buf, 1u, impl_->pipe_layout, 0u, 1u, &impl_->desc_set, 0u, nullptr);
    const uint32_t group_x = (rows + 63u) / 64u;
    impl_->fn_cmd_dispatch(impl_->cmd_buf, group_x, 1u, 1u);
    if (impl_->fn_end_cmd(impl_->cmd_buf) != 0) return false;

    impl_->fn_reset_fences(impl_->device, 1u, &impl_->fence);
    VkSubmitInfoMin si{4, nullptr, 0, nullptr, nullptr, 1u, &impl_->cmd_buf, 0, nullptr};
    if (impl_->fn_queue_submit(impl_->queue, 1u, &si, impl_->fence) != 0) return false;
    if (impl_->fn_wait_fences(impl_->device, 1u, &impl_->fence, 1u, UINT64_MAX) != 0) return false;

    void* mapped_y = nullptr;
    if (impl_->fn_map_mem(impl_->device, by.mem, 0, y_bytes, 0, &mapped_y) != 0 || !mapped_y) return false;
    std::memcpy(output, mapped_y, static_cast<size_t>(y_bytes));
    impl_->fn_unmap_mem(impl_->device, by.mem);
    return true;
}

} // namespace oath
