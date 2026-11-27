// ============================================================================
// `ggml_oath_ops.cpp` — Exact Sinkhorn-Birkhoff mHC Core, Quantized Kernels,
// Embedded BPE Tokenizer, Trained ContractiveMHCLoop, Post-Loop Causal Commit,
// & Lossless Native `mtp.*` Speculative Verification for `oath-runtime`
// ============================================================================

#include "oath_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace oath {

namespace {

constexpr uint32_t GGUF_VALUE_UINT8   = 0;
constexpr uint32_t GGUF_VALUE_INT8    = 1;
constexpr uint32_t GGUF_VALUE_UINT16  = 2;
constexpr uint32_t GGUF_VALUE_INT16   = 3;
constexpr uint32_t GGUF_VALUE_UINT32  = 4;
constexpr uint32_t GGUF_VALUE_INT32   = 5;
constexpr uint32_t GGUF_VALUE_FLOAT32 = 6;
constexpr uint32_t GGUF_VALUE_BOOL    = 7;
constexpr uint32_t GGUF_VALUE_STRING  = 8;
constexpr uint32_t GGUF_VALUE_ARRAY   = 9;
constexpr uint32_t GGUF_VALUE_UINT64  = 10;
constexpr uint32_t GGUF_VALUE_INT64   = 11;
constexpr uint32_t GGUF_VALUE_FLOAT64 = 12;

inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float softplus(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

void rms_norm_weighted(
    const float* x,
    const float* weight,
    size_t dim,
    float eps,
    bool plus_one_weight,
    float* out
) noexcept {
    double sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
    for (size_t i = 0; i < dim; ++i) {
        const float w = weight ? (plus_one_weight ? (1.0f + weight[i]) : weight[i]) : 1.0f;
        out[i] = x[i] * inv_rms * w;
    }
}

float logsumexp4(float a, float b, float c, float d) noexcept {
    const float m = std::max({a, b, c, d});
    if (!std::isfinite(m)) return m;
    return m + std::log(
        std::exp(a - m) + std::exp(b - m) + std::exp(c - m) + std::exp(d - m)
    );
}

// Solve 4x4 linear system A * x = b via Gaussian elimination with partial pivoting
std::array<float, 4> solve_4x4(std::array<std::array<double, 5>, 4> aug) noexcept {
    for (size_t col = 0; col < 4; ++col) {
        size_t piv = col;
        double max_abs = std::abs(aug[col][col]);
        for (size_t r = col + 1; r < 4; ++r) {
            if (std::abs(aug[r][col]) > max_abs) {
                max_abs = std::abs(aug[r][col]);
                piv = r;
            }
        }
        if (piv != col) {
            std::swap(aug[col], aug[piv]);
        }
        const double diag = (std::abs(aug[col][col]) < 1e-12) ? 1e-12 : aug[col][col];
        for (size_t c = col; c < 5; ++c) {
            aug[col][c] /= diag;
        }
        for (size_t r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double factor = aug[r][col];
            for (size_t c = col; c < 5; ++c) {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }
    return {
        static_cast<float>(aug[0][4]),
        static_cast<float>(aug[1][4]),
        static_cast<float>(aug[2][4]),
        static_cast<float>(aug[3][4]),
    };
}

bool read_bytes(const std::vector<uint8_t>& buf, size_t& offset, void* dst, size_t n) {
    if (offset > buf.size() || n > buf.size() - offset) return false;
    std::memcpy(dst, buf.data() + offset, n);
    offset += n;
    return true;
}

bool skip_bytes(const std::vector<uint8_t>& buf, size_t& offset, size_t n) {
    if (offset > buf.size() || n > buf.size() - offset) return false;
    offset += n;
    return true;
}

bool read_gguf_string(const std::vector<uint8_t>& buf, size_t& offset, std::string& out) {
    uint64_t len = 0;
    if (!read_bytes(buf, offset, &len, sizeof(uint64_t))) return false;
    if (len > buf.size() - offset) return false;
    out.assign(reinterpret_cast<const char*>(buf.data() + offset), static_cast<size_t>(len));
    offset += static_cast<size_t>(len);
    return true;
}

bool skip_gguf_scalar(const std::vector<uint8_t>& buf, size_t& off, uint32_t elem_type) {
    switch (elem_type) {
        case GGUF_VALUE_UINT8:
        case GGUF_VALUE_INT8:
        case GGUF_VALUE_BOOL:    return skip_bytes(buf, off, 1);
        case GGUF_VALUE_UINT16:
        case GGUF_VALUE_INT16:   return skip_bytes(buf, off, 2);
        case GGUF_VALUE_UINT32:
        case GGUF_VALUE_INT32:
        case GGUF_VALUE_FLOAT32: return skip_bytes(buf, off, 4);
        case GGUF_VALUE_UINT64:
        case GGUF_VALUE_INT64:
        case GGUF_VALUE_FLOAT64: return skip_bytes(buf, off, 8);
        case GGUF_VALUE_STRING: {
            std::string tmp;
            return read_gguf_string(buf, off, tmp);
        }
        default: return false;
    }
}

} // namespace

ModeRuntimePolicy get_mode_policy(ThinkingMode mode) {
    switch (mode) {
        case ThinkingMode::NONE:
            return ModeRuntimePolicy{ThinkingMode::NONE, 1, 1, 1.0f, 0, "<|think_mode:none|>"};
        case ThinkingMode::LOW:
            return ModeRuntimePolicy{ThinkingMode::LOW, 2, 2, 0.08f, 384, "<|think_mode:low|>"};
        case ThinkingMode::HIGH:
            return ModeRuntimePolicy{ThinkingMode::HIGH, 2, 4, 0.03f, 32768, "<|think_mode:high|>"};
    }
    return ModeRuntimePolicy{ThinkingMode::LOW, 2, 2, 0.08f, 384, "<|think_mode:low|>"};
}

ThinkingMode parse_thinking_mode(const std::string& raw) {
    if (raw == "none" || raw == "NONE") return ThinkingMode::NONE;
    if (raw == "low" || raw == "LOW") return ThinkingMode::LOW;
    if (raw == "high" || raw == "HIGH") return ThinkingMode::HIGH;
    return ThinkingMode::LOW;
}

std::string thinking_mode_to_string(ThinkingMode mode) {
    switch (mode) {
        case ThinkingMode::NONE: return "none";
        case ThinkingMode::LOW:  return "low";
        case ThinkingMode::HIGH: return "high";
    }
    return "low";
}

// ----------------------------------------------------------------------------
// IEEE-754 Half-Precision Conversion
// ----------------------------------------------------------------------------
float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

// ----------------------------------------------------------------------------
// 1. Exact 4x4 Log-Domain + Damped Schur-Newton Sinkhorn Projection
//    Matches `sinkhorn_birkhoff_logspace` in `src/oath/model/sinkhorn_mhc.py`!
// ----------------------------------------------------------------------------
BirkhoffMatrix4x4 ggml_sinkhorn_birkhoff_4x4(
    const std::array<float, 16>& raw_logits,
    int num_iters,
    float logit_cap
) noexcept {
    // 1. Doubly-centered Birkhoff tangent gauge projection (preserves all 24 symmetric & cyclic permutations!)
    std::array<float, 4> r_mean{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> c_mean{0.0f, 0.0f, 0.0f, 0.0f};
    float grand_mean = 0.0f;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            const float v = raw_logits[static_cast<size_t>(r * 4 + c)];
            r_mean[r] += 0.25f * v;
            c_mean[c] += 0.25f * v;
            grand_mean += 0.0625f * v;
        }
    }

    const float cap = (logit_cap > 0.0f) ? logit_cap : 8.5f;
    std::array<float, 16> u{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            const float centered = raw_logits[static_cast<size_t>(r * 4 + c)] - r_mean[r] - c_mean[c] + grand_mean;
            u[static_cast<size_t>(r * 4 + c)] = cap * std::tanh(centered / cap);
        }
    }

    const int eff_iters = std::max(1, num_iters);
    const int n_sink = std::max(2, eff_iters / 3);
    const int n_newt = std::max(2, eff_iters - n_sink);

    for (int it = 0; it < n_sink; ++it) {
        for (int r = 0; r < 4; ++r) {
            const float lse = logsumexp4(u[r * 4 + 0], u[r * 4 + 1], u[r * 4 + 2], u[r * 4 + 3]);
            for (int c = 0; c < 4; ++c) u[r * 4 + c] -= lse;
        }
        for (int c = 0; c < 4; ++c) {
            const float lse = logsumexp4(u[0 * 4 + c], u[1 * 4 + c], u[2 * 4 + c], u[3 * 4 + c]);
            for (int r = 0; r < 4; ++r) u[r * 4 + c] -= lse;
        }
    }

    // Levenberg-Marquardt damped 4x4 Schur-Newton Sinkhorn steps (matching `sinkhorn_mhc.py`)
    for (int it = 0; it < n_newt; ++it) {
        std::array<float, 16> p{};
        std::array<float, 4> row_s{0.0f, 0.0f, 0.0f, 0.0f};
        float max_err = 0.0f;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                const float pv = std::exp(u[r * 4 + c]);
                p[r * 4 + c] = pv;
                row_s[r] += pv;
            }
            max_err = std::max(max_err, std::abs(row_s[r] - 1.0f));
        }
        const double lam = 1e-6 + 0.15 * static_cast<double>(max_err);
        std::array<std::array<double, 5>, 4> aug{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                double ppt = 0.0;
                for (int k = 0; k < 4; ++k) {
                    ppt += static_cast<double>(p[i * 4 + k]) * static_cast<double>(p[j * 4 + k]);
                }
                aug[i][j] = ((i == j) ? (static_cast<double>(row_s[i]) + lam) : 0.0) - ppt;
            }
            aug[i][4] = static_cast<double>(row_s[i] - 1.0f);
        }
        const std::array<float, 4> delta_r = solve_4x4(aug);
        for (int r = 0; r < 4; ++r) {
            const float dr = std::clamp(delta_r[r], -3.0f, 3.0f);
            for (int c = 0; c < 4; ++c) u[r * 4 + c] -= dr;
        }
        for (int c = 0; c < 4; ++c) {
            const float lse = logsumexp4(u[0 * 4 + c], u[1 * 4 + c], u[2 * 4 + c], u[3 * 4 + c]);
            for (int r = 0; r < 4; ++r) u[r * 4 + c] -= lse;
        }
    }

    for (int r = 0; r < 4; ++r) {
        const float half_lse = 0.5f * logsumexp4(u[r * 4 + 0], u[r * 4 + 1], u[r * 4 + 2], u[r * 4 + 3]);
        for (int c = 0; c < 4; ++c) u[r * 4 + c] -= half_lse;
    }
    for (int c = 0; c < 4; ++c) {
        const float lse = logsumexp4(u[0 * 4 + c], u[1 * 4 + c], u[2 * 4 + c], u[3 * 4 + c]);
        for (int r = 0; r < 4; ++r) u[r * 4 + c] -= lse;
    }
    for (int r = 0; r < 4; ++r) {
        const float lse = logsumexp4(u[r * 4 + 0], u[r * 4 + 1], u[r * 4 + 2], u[r * 4 + 3]);
        for (int c = 0; c < 4; ++c) u[r * 4 + c] -= lse;
    }

    BirkhoffMatrix4x4 result{};
    for (size_t i = 0; i < 16; ++i) {
        result.m[i] = std::exp(u[i]);
    }
    return result;
}

float compute_spectral_norm_4x4(const BirkhoffMatrix4x4& mat) noexcept {
    std::array<float, 4> v{0.5f, 0.5f, 0.5f, 0.5f};
    for (int it = 0; it < 24; ++it) {
        std::array<float, 4> mv{};
        for (int r = 0; r < 4; ++r) {
            mv[r] = mat.at(r, 0) * v[0] + mat.at(r, 1) * v[1] + mat.at(r, 2) * v[2] + mat.at(r, 3) * v[3];
        }
        std::array<float, 4> mtmv{};
        for (int c = 0; c < 4; ++c) {
            mtmv[c] = mat.at(0, c) * mv[0] + mat.at(1, c) * mv[1] + mat.at(2, c) * mv[2] + mat.at(3, c) * mv[3];
        }
        const float norm = std::sqrt(
            mtmv[0] * mtmv[0] + mtmv[1] * mtmv[1] + mtmv[2] * mtmv[2] + mtmv[3] * mtmv[3]
        );
        if (norm < 1e-12f) return 0.0f;
        for (int i = 0; i < 4; ++i) v[i] = mtmv[i] / norm;
    }
    std::array<float, 4> mv{};
    for (int r = 0; r < 4; ++r) {
        mv[r] = mat.at(r, 0) * v[0] + mat.at(r, 1) * v[1] + mat.at(r, 2) * v[2] + mat.at(r, 3) * v[3];
    }
    return std::sqrt(mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2] + mv[3] * mv[3]);
}

// ----------------------------------------------------------------------------
// 2. Quantized Block Kernels (`block_q4_0` & `block_q4_K`)
// ----------------------------------------------------------------------------
void dequantize_q4_0_row(const uint8_t* raw, size_t n_elems, float* out) noexcept {
    const size_t n_blocks = (n_elems + 31) / 32;
    size_t written = 0;
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = raw + b * 18;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(uint16_t));
        const float d = fp16_to_fp32(d_bits);
        const uint8_t* qs = blk + 2;
        for (size_t j = 0; j < 16 && (written + j) < n_elems; ++j) {
            const int8_t lo = static_cast<int8_t>(qs[j] & 0x0Fu) - 8;
            out[written + j] = static_cast<float>(lo) * d;
        }
        for (size_t j = 0; j < 16 && (written + 16 + j) < n_elems; ++j) {
            const int8_t hi = static_cast<int8_t>((qs[j] >> 4) & 0x0Fu) - 8;
            out[written + 16 + j] = static_cast<float>(hi) * d;
        }
        written += 32;
    }
}

float vec_dot_q4_0_f32(const uint8_t* q4_row, const float* x, size_t n_elems) noexcept {
    const size_t n_blocks = n_elems / 32;
    double acc = 0.0;
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = q4_row + b * 18;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(uint16_t));
        const float d = fp16_to_fp32(d_bits);
        const uint8_t* qs = blk + 2;
        const float* xb = x + b * 32;
        float block_sum = 0.0f;
        for (size_t j = 0; j < 16; ++j) {
            const int8_t lo = static_cast<int8_t>(qs[j] & 0x0Fu) - 8;
            const int8_t hi = static_cast<int8_t>((qs[j] >> 4) & 0x0Fu) - 8;
            block_sum += static_cast<float>(lo) * xb[j] + static_cast<float>(hi) * xb[j + 16];
        }
        acc += static_cast<double>(d) * static_cast<double>(block_sum);
    }
    return static_cast<float>(acc);
}

void dequantize_q4_k_row(const uint8_t* raw, size_t n_elems, float* out) noexcept {
    const size_t n_super = (n_elems + 255) / 256;
    size_t written = 0;
    for (size_t sb = 0; sb < n_super; ++sb) {
        const uint8_t* blk = raw + sb * 144;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d = fp16_to_fp32(d_bits);
        const float dmin = fp16_to_fp32(dmin_bits);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;

        uint8_t q_scales[8]{};
        uint8_t q_mins[8]{};
        for (int j = 0; j < 4; ++j) {
            q_scales[j] = sc[j] & 63u;
            q_mins[j] = sc[j + 4] & 63u;
            q_scales[j + 4] = static_cast<uint8_t>((sc[j + 8] & 0x0Fu) | ((sc[j] >> 6) << 4));
            q_mins[j + 4] = static_cast<uint8_t>(((sc[j + 8] >> 4) & 0x0Fu) | ((sc[j + 4] >> 6) << 4));
        }

        for (int pair = 0; pair < 4; ++pair) {
            const float s0 = d * static_cast<float>(q_scales[pair * 2]);
            const float m0 = dmin * static_cast<float>(q_mins[pair * 2]);
            const float s1 = d * static_cast<float>(q_scales[pair * 2 + 1]);
            const float m1 = dmin * static_cast<float>(q_mins[pair * 2 + 1]);
            const uint8_t* qpair = qs + pair * 32;
            for (size_t l = 0; l < 32; ++l) {
                if (written + l < n_elems) {
                    out[written + l] = s0 * static_cast<float>(qpair[l] & 0x0Fu) - m0;
                }
                if (written + 32 + l < n_elems) {
                    out[written + 32 + l] = s1 * static_cast<float>((qpair[l] >> 4) & 0x0Fu) - m1;
                }
            }
            written += 64;
        }
    }
}

float vec_dot_q4_k_f32(const uint8_t* q4k_row, const float* x, size_t n_elems) noexcept {
    const size_t n_super = n_elems / 256;
    double acc = 0.0;
    for (size_t sb = 0; sb < n_super; ++sb) {
        const uint8_t* blk = q4k_row + sb * 144;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d = fp16_to_fp32(d_bits);
        const float dmin = fp16_to_fp32(dmin_bits);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;

        uint8_t q_scales[8]{};
        uint8_t q_mins[8]{};
        for (int j = 0; j < 4; ++j) {
            q_scales[j] = sc[j] & 63u;
            q_mins[j] = sc[j + 4] & 63u;
            q_scales[j + 4] = static_cast<uint8_t>((sc[j + 8] & 0x0Fu) | ((sc[j] >> 6) << 4));
            q_mins[j + 4] = static_cast<uint8_t>(((sc[j + 8] >> 4) & 0x0Fu) | ((sc[j + 4] >> 6) << 4));
        }

        const float* xsb = x + sb * 256;
        for (int pair = 0; pair < 4; ++pair) {
            const float s0 = d * static_cast<float>(q_scales[pair * 2]);
            const float m0 = dmin * static_cast<float>(q_mins[pair * 2]);
            const float s1 = d * static_cast<float>(q_scales[pair * 2 + 1]);
            const float m1 = dmin * static_cast<float>(q_mins[pair * 2 + 1]);
            const uint8_t* qpair = qs + pair * 32;
            const float* xp0 = xsb + pair * 64;
            const float* xp1 = xp0 + 32;
            float sum0 = 0.0f, sum1 = 0.0f;
            for (size_t l = 0; l < 32; ++l) {
                sum0 += (s0 * static_cast<float>(qpair[l] & 0x0Fu) - m0) * xp0[l];
                sum1 += (s1 * static_cast<float>((qpair[l] >> 4) & 0x0Fu) - m1) * xp1[l];
            }
            acc += static_cast<double>(sum0 + sum1);
        }
    }
    return static_cast<float>(acc);
}

// ----------------------------------------------------------------------------
// 3. Binary `.oath` / GGUF v3 Model Loader + Embedded BPE Tokenizer
// ----------------------------------------------------------------------------
size_t GGUFTensorView::num_elements() const noexcept {
    if (shape.empty()) return 0;
    size_t prod = 1;
    for (uint64_t d : shape) prod *= static_cast<size_t>(d);
    return prod;
}

bool OathGGUFModel::load_from_file(const std::string& path, std::string* err_out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err_out) *err_out = "Cannot open file: " + path;
        return false;
    }
    const auto end_pos = ifs.tellg();
    if (end_pos < 24) {
        if (err_out) *err_out = "Truncated GGUF header";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    raw_bytes_.resize(static_cast<size_t>(end_pos));
    if (!ifs.read(reinterpret_cast<char*>(raw_bytes_.data()), end_pos)) {
        if (err_out) *err_out = "Failed reading file bytes: " + path;
        return false;
    }

    size_t off = 0;
    char magic[4]{};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_bytes(raw_bytes_, off, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        if (err_out) *err_out = "Invalid GGUF magic header";
        return false;
    }
    if (!read_bytes(raw_bytes_, off, &version, 4) || version != 3) {
        if (err_out) *err_out = "Unsupported GGUF version (expected v3)";
        return false;
    }
    if (!read_bytes(raw_bytes_, off, &n_tensors, 8) || !read_bytes(raw_bytes_, off, &n_kv, 8)) {
        return false;
    }

    str_meta_.clear();
    u64_meta_.clear();
    f32_meta_.clear();
    vocab_tokens_.clear();
    token_to_id_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();

    std::vector<std::string> raw_merges;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_gguf_string(raw_bytes_, off, key) || !read_bytes(raw_bytes_, off, &vtype, 4)) {
            return false;
        }
        if (vtype == GGUF_VALUE_UINT32) {
            uint32_t v = 0;
            if (!read_bytes(raw_bytes_, off, &v, 4)) return false;
            u64_meta_[key] = v;
        } else if (vtype == GGUF_VALUE_INT32) {
            int32_t v = 0;
            if (!read_bytes(raw_bytes_, off, &v, 4)) return false;
            u64_meta_[key] = static_cast<uint64_t>(std::max(0, v));
        } else if (vtype == GGUF_VALUE_UINT64 || vtype == GGUF_VALUE_INT64) {
            uint64_t v = 0;
            if (!read_bytes(raw_bytes_, off, &v, 8)) return false;
            u64_meta_[key] = v;
        } else if (vtype == GGUF_VALUE_FLOAT32) {
            float v = 0.0f;
            if (!read_bytes(raw_bytes_, off, &v, 4)) return false;
            f32_meta_[key] = v;
        } else if (vtype == GGUF_VALUE_BOOL) {
            uint8_t v = 0;
            if (!read_bytes(raw_bytes_, off, &v, 1)) return false;
            u64_meta_[key] = v ? 1 : 0;
        } else if (vtype == GGUF_VALUE_STRING) {
            std::string val;
            if (!read_gguf_string(raw_bytes_, off, val)) return false;
            str_meta_[key] = val;
        } else if (vtype == GGUF_VALUE_ARRAY) {
            uint32_t elem_type = 0;
            uint64_t arr_len = 0;
            if (!read_bytes(raw_bytes_, off, &elem_type, 4) || !read_bytes(raw_bytes_, off, &arr_len, 8)) {
                return false;
            }
            if (elem_type == GGUF_VALUE_STRING && key == "tokenizer.ggml.tokens") {
                vocab_tokens_.reserve(static_cast<size_t>(arr_len));
                for (uint64_t e = 0; e < arr_len; ++e) {
                    std::string tok;
                    if (!read_gguf_string(raw_bytes_, off, tok)) return false;
                    vocab_tokens_.push_back(std::move(tok));
                }
            } else if (elem_type == GGUF_VALUE_STRING && key == "tokenizer.ggml.merges") {
                raw_merges.reserve(static_cast<size_t>(arr_len));
                for (uint64_t e = 0; e < arr_len; ++e) {
                    std::string m;
                    if (!read_gguf_string(raw_bytes_, off, m)) return false;
                    raw_merges.push_back(std::move(m));
                }
            } else {
                for (uint64_t e = 0; e < arr_len; ++e) {
                    if (!skip_gguf_scalar(raw_bytes_, off, elem_type)) {
                        if (err_out) *err_out = "Unsupported GGUF array element type on key: " + key;
                        return false;
                    }
                }
            }
        } else {
            if (!skip_gguf_scalar(raw_bytes_, off, vtype)) {
                if (err_out) *err_out = "Unsupported GGUF metadata type on key: " + key;
                return false;
            }
        }
    }

    auto get_u32 = [&](const char* k, uint32_t fallback) -> uint32_t {
        auto it = u64_meta_.find(k);
        return (it != u64_meta_.end()) ? static_cast<uint32_t>(it->second) : fallback;
    };
    auto get_bool = [&](const char* k, bool fallback) -> bool {
        auto it = u64_meta_.find(k);
        return (it != u64_meta_.end()) ? (it->second != 0) : fallback;
    };
    auto get_f32 = [&](const char* k, float fallback) -> float {
        auto it = f32_meta_.find(k);
        return (it != f32_meta_.end()) ? it->second : fallback;
    };

    const auto arch = str_meta_.find("general.architecture");
    if (arch == str_meta_.end() || arch->second != "oath_1o") {
        if (err_out) *err_out = "This runtime requires an Oath GGUF export (oath_1o architecture)";
        return false;
    }
    hparams_ = OathArchHyperparams{};
    hparams_.vocab_size                       = get_u32("oath.vocab_size", hparams_.vocab_size);
    hparams_.hidden_size                      = get_u32("oath.hidden_size", hparams_.hidden_size);
    hparams_.intermediate_size                = get_u32("oath.intermediate_size", hparams_.intermediate_size);
    hparams_.num_hidden_layers                = get_u32("oath.num_hidden_layers", hparams_.num_hidden_layers);
    hparams_.prelude_end                      = get_u32("oath.prelude_end", hparams_.prelude_end);
    hparams_.core_end                         = get_u32("oath.core_end", hparams_.core_end);
    hparams_.num_streams                      = get_u32("oath.num_streams", hparams_.num_streams);
    hparams_.max_loop_steps                   = get_u32("oath.max_loop_steps", hparams_.max_loop_steps);
    hparams_.sinkhorn_iters                   = get_u32("oath.sinkhorn_iters", hparams_.sinkhorn_iters);
    hparams_.sinkhorn_logit_cap               = get_f32("oath.sinkhorn_logit_cap", hparams_.sinkhorn_logit_cap);
    hparams_.beta_max                         = get_f32("oath.beta_max", hparams_.beta_max);
    hparams_.alpha_scale                      = get_f32("oath.alpha_scale", hparams_.alpha_scale);
    hparams_.rms_norm_eps                     = get_f32("oath.rms_norm_eps", hparams_.rms_norm_eps);
    hparams_.zero_centered_rms_norm           = get_bool("oath.zero_centered_rms_norm", hparams_.zero_centered_rms_norm);
    hparams_.halting_hidden_dim               = get_u32("oath.halting_hidden_dim", hparams_.halting_hidden_dim);
    hparams_.halting_eps                      = get_f32("oath.halting_eps", hparams_.halting_eps);
    hparams_.num_attention_heads              = get_u32("oath.num_attention_heads", hparams_.num_attention_heads);
    hparams_.num_key_value_heads              = get_u32("oath.num_key_value_heads", hparams_.num_key_value_heads);
    hparams_.head_dim                         = get_u32("oath.head_dim", hparams_.head_dim);
    hparams_.partial_rotary_factor            = get_f32("oath.partial_rotary_factor", hparams_.partial_rotary_factor);
    hparams_.rope_theta                       = get_f32("oath.rope_theta", hparams_.rope_theta);
    hparams_.original_max_position_embeddings = get_u32("oath.original_max_position_embeddings", hparams_.original_max_position_embeddings);
    hparams_.linear_num_key_heads             = get_u32("oath.linear_num_key_heads", hparams_.linear_num_key_heads);
    hparams_.linear_num_value_heads           = get_u32("oath.linear_num_value_heads", hparams_.linear_num_value_heads);
    hparams_.linear_key_head_dim              = get_u32("oath.linear_key_head_dim", hparams_.linear_key_head_dim);
    hparams_.linear_value_head_dim            = get_u32("oath.linear_value_head_dim", hparams_.linear_value_head_dim);
    hparams_.linear_conv_kernel_dim           = get_u32("oath.linear_conv_kernel_dim", hparams_.linear_conv_kernel_dim);
    hparams_.context_length                   = get_u32("oath.context_length", hparams_.context_length);
    hparams_.yarn_enabled                     = get_bool("oath.yarn_enabled", hparams_.yarn_enabled);
    hparams_.yarn_factor                      = get_f32("oath.yarn_factor", hparams_.yarn_factor);
    hparams_.yarn_beta_fast                   = get_f32("oath.yarn_beta_fast", hparams_.yarn_beta_fast);
    hparams_.yarn_beta_slow                   = get_f32("oath.yarn_beta_slow", hparams_.yarn_beta_slow);
    hparams_.yarn_mscale                      = get_f32("oath.yarn_mscale", hparams_.yarn_mscale);
    hparams_.mtp_num_hidden_layers            = get_u32("oath.mtp_num_hidden_layers", hparams_.mtp_num_hidden_layers);
    hparams_.num_mtp_heads                    = get_u32("oath.num_mtp_heads", hparams_.num_mtp_heads);
    hparams_.pad_token_id                     = get_u32("oath.pad_token_id", hparams_.pad_token_id);
    hparams_.eos_token_id                     = get_u32("oath.eos_token_id", hparams_.eos_token_id);
    hparams_.eot_token_id                     = get_u32("oath.eot_token_id", hparams_.eot_token_id);
    hparams_.im_start_token_id                = get_u32("oath.im_start_token_id", hparams_.im_start_token_id);
    hparams_.im_end_token_id                  = get_u32("oath.im_end_token_id", hparams_.im_end_token_id);
    hparams_.mode_none_token_id               = get_u32("oath.mode_none_token_id", hparams_.mode_none_token_id);
    hparams_.mode_low_token_id                = get_u32("oath.mode_low_token_id", hparams_.mode_low_token_id);
    hparams_.mode_high_token_id               = get_u32("oath.mode_high_token_id", hparams_.mode_high_token_id);

    // Index BPE vocabulary & merge ranks
    for (uint32_t tid = 0; tid < vocab_tokens_.size(); ++tid) {
        const std::string& piece = vocab_tokens_[tid];
        if (!piece.empty()) {
            token_to_id_.emplace(piece, tid);
            if (piece.size() >= 4 && piece.front() == '<' && piece.back() == '>' && piece.rfind("<0x", 0) != 0 && piece.rfind("<|reserved_", 0) != 0 && piece.rfind("<|tok_", 0) != 0) {
                special_tokens_.emplace_back(piece, tid);
            }
        }
    }
    std::sort(
        special_tokens_.begin(),
        special_tokens_.end(),
        [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); }
    );
    for (uint32_t r = 0; r < raw_merges.size(); ++r) {
        merge_ranks_.emplace(raw_merges[r], r);
    }

    if (n_tensors == 0 || n_tensors > (raw_bytes_.size() - off) / 32) return false;
    std::vector<GGUFTensorView> parsed_views;
    parsed_views.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t t = 0; t < n_tensors; ++t) {
        GGUFTensorView view{};
        uint32_t n_dims = 0;
        if (!read_gguf_string(raw_bytes_, off, view.name)) return false;
        if (!read_bytes(raw_bytes_, off, &n_dims, 4) || n_dims == 0 || n_dims > 4) return false;
        std::vector<uint64_t> gguf_ne(n_dims);
        size_t size_product = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!read_bytes(raw_bytes_, off, &gguf_ne[d], 8) || gguf_ne[d] == 0
                || gguf_ne[d] > (std::numeric_limits<size_t>::max() / 4) / size_product) return false;
            size_product *= static_cast<size_t>(gguf_ne[d]);
        }
        view.shape.assign(gguf_ne.rbegin(), gguf_ne.rend());
        if (!read_bytes(raw_bytes_, off, &view.ggml_type, 4)) return false;
        if (!read_bytes(raw_bytes_, off, &view.data_offset, 8)) return false;

        const size_t elems = view.num_elements();
        if (view.ggml_type == GGML_TYPE_F32) {
            view.byte_length = elems * 4;
        } else if (view.ggml_type == GGML_TYPE_F16) {
            view.byte_length = elems * 2;
        } else if (view.ggml_type == GGML_TYPE_Q4_0) {
            view.byte_length = ((elems + 31) / 32) * 18;
        } else if (view.ggml_type == GGML_TYPE_Q4_K) {
            view.byte_length = ((elems + 255) / 256) * 144;
        } else {
            if (err_out) *err_out = "Unsupported tensor quant type in " + view.name;
            return false;
        }
        parsed_views.push_back(std::move(view));
    }

    const size_t align_pad = (32 - (off % 32)) % 32;
    const size_t data_base = off + align_pad;

    tensors_.clear();
    for (auto& v : parsed_views) {
        if (data_base > raw_bytes_.size() || v.data_offset > raw_bytes_.size() - data_base
            || v.byte_length > raw_bytes_.size() - data_base - static_cast<size_t>(v.data_offset)
            || v.data_offset % 32 != 0 || tensors_.contains(v.name)) {
            if (err_out) *err_out = "Tensor data out of bounds: " + v.name;
            return false;
        }
        v.data_ptr = raw_bytes_.data() + data_base + static_cast<size_t>(v.data_offset);
        tensors_.emplace(v.name, v);
    }
    const auto* embed = find_tensor("embed_tokens.weight");
    if (!embed || embed->shape != std::vector<uint64_t>{hparams_.vocab_size, hparams_.hidden_size}
        || vocab_tokens_.size() != hparams_.vocab_size || hparams_.head_dim < 2 || hparams_.head_dim > 256
        || hparams_.num_key_value_heads == 0 || hparams_.num_attention_heads == 0
        || hparams_.num_attention_heads % hparams_.num_key_value_heads != 0
        || hparams_.linear_num_key_heads == 0 || hparams_.linear_num_value_heads == 0
        || hparams_.linear_num_value_heads % hparams_.linear_num_key_heads != 0
        || hparams_.context_length == 0 || hparams_.core_end > hparams_.num_hidden_layers
        || hparams_.prelude_end > hparams_.core_end || hparams_.num_streams != 4 || hparams_.max_loop_steps != 4) {
        if (err_out) *err_out = "Missing embeddings or inconsistent Oath model dimensions/tokenizer";
        return false;
    }
    return true;
}

uint32_t OathGGUFModel::mode_token_id(ThinkingMode mode) const noexcept {
    switch (mode) {
        case ThinkingMode::NONE: return hparams_.mode_none_token_id % hparams_.vocab_size;
        case ThinkingMode::LOW:  return hparams_.mode_low_token_id % hparams_.vocab_size;
        case ThinkingMode::HIGH: return hparams_.mode_high_token_id % hparams_.vocab_size;
    }
    return hparams_.mode_low_token_id % hparams_.vocab_size;
}

std::vector<uint32_t> OathGGUFModel::encode_bpe(
    const std::string& text,
    std::optional<ThinkingMode> prepend_mode
) const {
    std::vector<uint32_t> out;
    if (prepend_mode.has_value()) {
        out.push_back(mode_token_id(*prepend_mode));
    }
    if (vocab_tokens_.empty()) {
        for (unsigned char b : text) {
            out.push_back(static_cast<uint32_t>(b) % hparams_.vocab_size);
        }
        if (out.empty()) out.push_back(1u);
        return out;
    }

    const bool has_gpt2_space = (token_to_id_.find("\xC4\xA0") != token_to_id_.end());

    auto encode_chunk = [&](const std::string& chunk) {
        if (chunk.empty()) return;
        std::vector<std::string> pieces;
        pieces.reserve(chunk.size());
        for (unsigned char b : chunk) {
            if (b == ' ' && has_gpt2_space) {
                pieces.emplace_back("\xC4\xA0");
            } else if (b == '\n' && token_to_id_.find("\xC4\x8A") != token_to_id_.end()) {
                pieces.emplace_back("\xC4\x8A");
            } else {
                const std::string single(1, static_cast<char>(b));
                if (token_to_id_.find(single) != token_to_id_.end()) {
                    pieces.push_back(single);
                } else {
                    char hex_buf[8]{};
                    std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", static_cast<unsigned int>(b));
                    pieces.emplace_back(hex_buf);
                }
            }
        }

        // Standard BPE rank-priority pair merging
        while (pieces.size() >= 2 && !merge_ranks_.empty()) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_pos = pieces.size();
            for (size_t i = 0; i + 1 < pieces.size(); ++i) {
                std::string key = pieces[i] + " " + pieces[i + 1];
                auto it = merge_ranks_.find(key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_pos >= pieces.size()) break;
            pieces[best_pos] += pieces[best_pos + 1];
            pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
        }

        for (const auto& p : pieces) {
            auto it = token_to_id_.find(p);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char b : p) {
                    char hex_buf[8]{};
                    std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", static_cast<unsigned int>(b));
                    auto hit = token_to_id_.find(hex_buf);
                    out.push_back((hit != token_to_id_.end()) ? hit->second : (static_cast<uint32_t>(b) % hparams_.vocab_size));
                }
            }
        }
    };

    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_sp_at = std::string::npos;
        size_t best_sp_idx = 0;
        for (size_t s = 0; s < special_tokens_.size(); ++s) {
            const size_t found = text.find(special_tokens_[s].first, pos);
            if (found != std::string::npos && (best_sp_at == std::string::npos || found < best_sp_at)) {
                best_sp_at = found;
                best_sp_idx = s;
            }
        }
        if (best_sp_at == std::string::npos) {
            encode_chunk(text.substr(pos));
            break;
        }
        if (best_sp_at > pos) {
            encode_chunk(text.substr(pos, best_sp_at - pos));
        }
        out.push_back(special_tokens_[best_sp_idx].second);
        pos = best_sp_at + special_tokens_[best_sp_idx].first.size();
    }

    if (out.empty()) out.push_back(1u % hparams_.vocab_size);
    return out;
}

std::string OathGGUFModel::decode_bpe(const std::vector<uint32_t>& token_ids, bool skip_special) const {
    if (vocab_tokens_.empty()) {
        std::string fallback;
        for (uint32_t tid : token_ids) {
            const char c = static_cast<char>(32 + (tid % 95));
            fallback.push_back(c);
        }
        return fallback;
    }

    std::string raw;
    for (uint32_t tid : token_ids) {
        if (tid >= vocab_tokens_.size()) continue;
        const std::string& p = vocab_tokens_[tid];
        if (skip_special && p.rfind("<|", 0) == 0 && p.size() >= 4 && p.substr(p.size() - 2) == "|>") {
            continue;
        }
        if (p.size() == 6 && p.rfind("<0x", 0) == 0 && p.back() == '>') {
            unsigned int byte_val = 0;
            if (std::sscanf(p.c_str(), "<0x%02X>", &byte_val) == 1) {
                raw.push_back(static_cast<char>(byte_val));
                continue;
            }
        }
        // Decode GPT-2 byte-level UTF-8 space (`Ġ` = 0xC4 0xA0) and newline (`Ċ` = 0xC4 0x8A)
        for (size_t i = 0; i < p.size(); ++i) {
            const unsigned char c0 = static_cast<unsigned char>(p[i]);
            if (c0 == 0xC4u && i + 1 < p.size()) {
                const unsigned char c1 = static_cast<unsigned char>(p[i + 1]);
                if (c1 == 0xA0u) {
                    raw.push_back(' ');
                    ++i;
                    continue;
                }
                if (c1 == 0x8Au) {
                    raw.push_back('\n');
                    ++i;
                    continue;
                }
            }
            raw.push_back(p[i]);
        }
    }
    return raw;
}

const GGUFTensorView* OathGGUFModel::find_tensor(const std::string& name) const noexcept {
    auto it = tensors_.find(name);
    return (it != tensors_.end()) ? &it->second : nullptr;
}

std::vector<float> OathGGUFModel::dequantize_tensor(const GGUFTensorView& t) const {
    const size_t n = t.num_elements();
    std::vector<float> out(n, 0.0f);
    if (t.ggml_type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t.data_ptr, n * sizeof(float));
    } else if (t.ggml_type == GGML_TYPE_F16) {
        const auto* hptr = reinterpret_cast<const uint16_t*>(t.data_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(hptr[i]);
    } else if (t.ggml_type == GGML_TYPE_Q4_0) {
        dequantize_q4_0_row(t.data_ptr, n, out.data());
    } else if (t.ggml_type == GGML_TYPE_Q4_K) {
        dequantize_q4_k_row(t.data_ptr, n, out.data());
    }
    return out;
}

void OathGGUFModel::matvec(const GGUFTensorView& weight, const float* x, float* y_out) const {
    matbatch(weight, x, y_out, 1);
}

void OathGGUFModel::matbatch(const GGUFTensorView& weight, const float* x, float* y, uint32_t batch) const {
    const size_t rows = static_cast<size_t>(weight.shape[0]);
    const size_t cols = static_cast<size_t>(weight.shape[1]);
    const auto type = weight.ggml_type;
    const size_t row_bytes = type == GGML_TYPE_F32 ? cols * sizeof(float)
        : type == GGML_TYPE_Q4_0 && cols % 32 == 0 ? cols / 32 * 18
        : type == GGML_TYPE_Q4_K && cols % 256 == 0 ? cols / 256 * 144 : 0;
    if (batch == 0 || rows == 0 || cols == 0) return;
    if (vk_engine_ && vk_engine_->is_ready() && row_bytes && rows * cols >= 4096u
        && rows <= UINT32_MAX && cols <= UINT32_MAX) {
        constexpr size_t upload_limit = 64 * 1024 * 1024;
        const size_t chunk_rows = std::max<size_t>(1, upload_limit / row_bytes);
        bool succeeded = true;
        for (size_t start = 0; start < rows && succeeded; start += chunk_rows) {
            const auto count = static_cast<uint32_t>(std::min(rows - start, chunk_rows));
            const auto cols_u32 = static_cast<uint32_t>(cols);
            const auto* data = weight.data_ptr + start * row_bytes;
            std::vector<float> chunk_output(batch > 1 && count != rows ? size_t{batch} * count : 0);
            auto* dst = chunk_output.empty() ? y + start : chunk_output.data();
            if (type == GGML_TYPE_F32) {
                succeeded = vk_engine_->dispatch_matbatch_f32(reinterpret_cast<const float*>(data), x, dst, count, cols_u32, batch);
            } else if (type == GGML_TYPE_Q4_0) {
                succeeded = vk_engine_->dispatch_matbatch_q4_0(data, count * row_bytes, x, dst, count, cols_u32, batch);
            } else {
                succeeded = vk_engine_->dispatch_matbatch_q4_k(data, count * row_bytes, x, dst, count, cols_u32, batch);
            }
            if (succeeded && !chunk_output.empty()) {
                for (uint32_t b = 0; b < batch; ++b) {
                    std::copy_n(dst + size_t{b} * count, count, y + size_t{b} * rows + start);
                }
            }
        }
        if (succeeded) return;
    }
    for (uint32_t b = 0; b < batch; ++b) {
        matvec_cpu(weight, x + size_t{b} * cols, y + size_t{b} * rows);
    }
}

void OathGGUFModel::matvec_cpu(const GGUFTensorView& weight, const float* x, float* y_out) const {
    const size_t rows = static_cast<size_t>(weight.shape[0]);
    const size_t cols = static_cast<size_t>(weight.shape[1]);
    if (weight.ggml_type == GGML_TYPE_F32) {
        const auto* w = reinterpret_cast<const float*>(weight.data_ptr);
        for (size_t r = 0; r < rows; ++r) {
            const float* wr = w + r * cols;
            double sum = 0.0;
            for (size_t c = 0; c < cols; ++c) sum += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
            y_out[r] = static_cast<float>(sum);
        }
        return;
    }
    if (weight.ggml_type == GGML_TYPE_Q4_0 && (cols % 32 == 0)) {
        const size_t row_bytes = (cols / 32) * 18;
        for (size_t r = 0; r < rows; ++r) {
            y_out[r] = vec_dot_q4_0_f32(weight.data_ptr + r * row_bytes, x, cols);
        }
        return;
    }
    if (weight.ggml_type == GGML_TYPE_Q4_K && (cols % 256 == 0)) {
        const size_t row_bytes = (cols / 256) * 144;
        for (size_t r = 0; r < rows; ++r) {
            y_out[r] = vec_dot_q4_k_f32(weight.data_ptr + r * row_bytes, x, cols);
        }
        return;
    }
    const std::vector<float> dense = dequantize_tensor(weight);
    for (size_t r = 0; r < rows; ++r) {
        const float* wr = dense.data() + r * cols;
        double sum = 0.0;
        for (size_t c = 0; c < cols; ++c) sum += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
        y_out[r] = static_cast<float>(sum);
    }
}

// ----------------------------------------------------------------------------
// 4. OathInferenceEngine — Exact Trained ContractiveMHCLoop + 2-Tier 512K SDPA
//    + Post-Loop Causal State Commit + Native `mtp.*` Speculative Verification
// ----------------------------------------------------------------------------
OathInferenceEngine::OathInferenceEngine(const OathGGUFModel& model, TwoTierPagedKVCache512K& kv_cache)
    : model_(model), kv_(kv_cache) {}

TokenStepResult OathInferenceEngine::step_token(
    uint32_t token_id,
    ThinkingMode mode,
    int mtp_draft_k
) {
    const auto& hp = model_.hparams();
    const size_t d = hp.hidden_size;
    const float eps = hp.rms_norm_eps;
    const bool zc_norm = hp.zero_centered_rms_norm;
    const ModeRuntimePolicy policy = get_mode_policy(mode);

    auto lookup_tok_emb = [&](uint32_t tid, std::vector<float>& dst) {
        dst.assign(d, 0.0f);
        if (const auto* emb = model_.find_tensor("embed_tokens.weight")) {
            const uint32_t safe_tok = tid % hp.vocab_size;
            if (emb->ggml_type == GGML_TYPE_F32) {
                std::memcpy(
                    dst.data(),
                    reinterpret_cast<const float*>(emb->data_ptr) + static_cast<size_t>(safe_tok) * d,
                    d * sizeof(float)
                );
            } else if (emb->ggml_type == GGML_TYPE_Q4_0 && (d % 32 == 0)) {
                dequantize_q4_0_row(
                    emb->data_ptr + static_cast<size_t>(safe_tok) * (d / 32) * 18,
                    d,
                    dst.data()
                );
            } else if (emb->ggml_type == GGML_TYPE_Q4_K && (d % 256 == 0)) {
                dequantize_q4_k_row(
                    emb->data_ptr + static_cast<size_t>(safe_tok) * (d / 256) * 144,
                    d,
                    dst.data()
                );
            } else {
                const std::vector<float> full_emb = model_.dequantize_tensor(*emb);
                std::memcpy(dst.data(), full_emb.data() + static_cast<size_t>(safe_tok) * d, d * sizeof(float));
            }
        }
    };

    std::vector<float> h(d, 0.0f);
    lookup_tok_emb(token_id, h);

    struct PendingCoreLayerCommit {
        bool is_full_attn = false;
        uint32_t slot = 0;
        std::vector<float> next_deltanet_s;
        std::vector<float> next_deltanet_conv;
        std::vector<float> attn_k;
        std::vector<float> attn_v;
    };

    auto run_hybrid_layer = [&](
        uint32_t l_idx,
        const std::vector<float>& x_in,
        bool commit_immediately,
        PendingCoreLayerCommit* deferred_out
    ) -> std::vector<float> {
        const std::string prefix = "layers." + std::to_string(l_idx) + ".";
        std::vector<float> normed(d, 0.0f);
        const auto* in_ln = model_.find_tensor(prefix + "input_layernorm.weight");
        const std::vector<float> ln_w = in_ln ? model_.dequantize_tensor(*in_ln) : std::vector<float>{};
        rms_norm_weighted(x_in.data(), ln_w.empty() ? nullptr : ln_w.data(), d, eps, zc_norm, normed.data());

        std::vector<float> mixer_out(d, 0.0f);
        const bool is_full_attn = ((l_idx + 1) % 4 == 0);
        const uint32_t attn_slot = l_idx / 4;
        const uint32_t deltanet_slot = l_idx - (l_idx / 4);

        if (!is_full_attn) {
            const auto* qkvz_t = model_.find_tensor(prefix + "linear_attn.in_proj_qkvz.weight");
            const auto* ba_t   = model_.find_tensor(prefix + "linear_attn.in_proj_ba.weight");
            const auto* qkv_t  = model_.find_tensor(prefix + "linear_attn.in_proj_qkv.weight");
            const auto* z_t    = model_.find_tensor(prefix + "linear_attn.in_proj_z.weight");
            const auto* b_t    = model_.find_tensor(prefix + "linear_attn.in_proj_b.weight");
            const auto* a_t    = model_.find_tensor(prefix + "linear_attn.in_proj_a.weight");
            const auto* out_t  = model_.find_tensor(prefix + "linear_attn.out_proj.weight");

            const bool have_fused = (qkvz_t && ba_t && out_t);
            const bool have_split = (qkv_t && z_t && b_t && a_t && out_t);
            if (have_fused || have_split) {
                const size_t n_kh = hp.linear_num_key_heads;
                const size_t n_vh = hp.linear_num_value_heads;
                const size_t dk = hp.linear_key_head_dim;
                const size_t dv = hp.linear_value_head_dim;
                const size_t key_dim = n_kh * dk;
                const size_t val_dim = n_vh * dv;
                const size_t conv_dim = 2 * key_dim + val_dim;

                std::vector<float> qkv_pre(conv_dim, 0.0f);
                std::vector<float> z_gate(val_dim, 0.0f);
                std::vector<float> b_proj(n_vh, 0.0f);
                std::vector<float> a_proj(n_vh, 0.0f);

                if (have_fused) {
                    std::vector<float> qkvz_buf(conv_dim + val_dim, 0.0f);
                    std::vector<float> ba_buf(2 * n_vh, 0.0f);
                    model_.matvec(*qkvz_t, normed.data(), qkvz_buf.data());
                    model_.matvec(*ba_t, normed.data(), ba_buf.data());
                    std::memcpy(qkv_pre.data(), qkvz_buf.data(), conv_dim * sizeof(float));
                    std::memcpy(z_gate.data(), qkvz_buf.data() + conv_dim, val_dim * sizeof(float));
                    std::memcpy(b_proj.data(), ba_buf.data(), n_vh * sizeof(float));
                    std::memcpy(a_proj.data(), ba_buf.data() + n_vh, n_vh * sizeof(float));
                } else {
                    model_.matvec(*qkv_t, normed.data(), qkv_pre.data());
                    model_.matvec(*z_t, normed.data(), z_gate.data());
                    model_.matvec(*b_t, normed.data(), b_proj.data());
                    model_.matvec(*a_t, normed.data(), a_proj.data());
                }

                // Causal depthwise `linear_attn.conv1d.weight` (`[conv_dim, 1, K]`) + SiLU
                const size_t k_conv = std::max<size_t>(1, hp.linear_conv_kernel_dim);
                const size_t pad_len = k_conv - 1;
                const auto* conv_t = model_.find_tensor(prefix + "linear_attn.conv1d.weight");
                const std::vector<float>& past_conv = kv_.deltanet_conv_state(deltanet_slot);
                std::vector<float> next_conv = past_conv;
                std::vector<float> qkv(conv_dim, 0.0f);

                if (conv_t && conv_t->num_elements() == conv_dim * k_conv) {
                    const std::vector<float> conv_w = model_.dequantize_tensor(*conv_t);
                    for (size_t ch = 0; ch < conv_dim; ++ch) {
                        float acc_c = qkv_pre[ch] * conv_w[ch * k_conv + pad_len];
                        if (pad_len > 0 && past_conv.size() == conv_dim * pad_len) {
                            for (size_t tap = 0; tap < pad_len; ++tap) {
                                acc_c += past_conv[ch * pad_len + tap] * conv_w[ch * k_conv + tap];
                            }
                        }
                        qkv[ch] = silu(acc_c);
                    }
                } else {
                    for (size_t ch = 0; ch < conv_dim; ++ch) qkv[ch] = silu(qkv_pre[ch]);
                }

                if (pad_len > 0 && next_conv.size() == conv_dim * pad_len) {
                    for (size_t ch = 0; ch < conv_dim; ++ch) {
                        for (size_t tap = 0; tap + 1 < pad_len; ++tap) {
                            next_conv[ch * pad_len + tap] = past_conv[ch * pad_len + tap + 1];
                        }
                        next_conv[ch * pad_len + (pad_len - 1)] = qkv_pre[ch];
                    }
                }

                const auto* alog_t = model_.find_tensor(prefix + "linear_attn.A_log");
                const auto* dtb_t  = model_.find_tensor(prefix + "linear_attn.dt_bias");
                const auto* gnorm_t = model_.find_tensor(prefix + "linear_attn.norm.weight");
                const std::vector<float> alog_w = alog_t ? model_.dequantize_tensor(*alog_t) : std::vector<float>{};
                const std::vector<float> dtb_w  = dtb_t  ? model_.dequantize_tensor(*dtb_t)  : std::vector<float>{};
                const std::vector<float> gnorm_w = gnorm_t ? model_.dequantize_tensor(*gnorm_t) : std::vector<float>{};

                const std::vector<float>& frozen_s = kv_.deltanet_state(deltanet_slot);
                std::vector<float> working_s = frozen_s;
                std::vector<float> y_heads(val_dim, 0.0f);
                const size_t repeat_kv = std::max<size_t>(1, n_vh / std::max<size_t>(1, n_kh));
                const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));

                for (size_t vh = 0; vh < n_vh; ++vh) {
                    const size_t kh = vh / repeat_kv;
                    const float* q_raw = qkv.data() + kh * dk;
                    const float* k_raw = qkv.data() + key_dim + kh * dk;
                    const float* v_h = qkv.data() + 2 * key_dim + vh * dv;

                    double q_norm2 = 0.0, k_norm2 = 0.0;
                    for (size_t i = 0; i < dk; ++i) {
                        q_norm2 += static_cast<double>(q_raw[i]) * static_cast<double>(q_raw[i]);
                        k_norm2 += static_cast<double>(k_raw[i]) * static_cast<double>(k_raw[i]);
                    }
                    const float q_inv = q_scale / std::sqrt(static_cast<float>(q_norm2) + 1e-6f);
                    const float k_inv = 1.0f / std::sqrt(static_cast<float>(k_norm2) + 1e-6f);

                    const float a_pos = (vh < alog_w.size()) ? std::exp(alog_w[vh]) : 1.0f;
                    const float dt_b  = (vh < dtb_w.size()) ? dtb_w[vh] : 1.0f;
                    const float beta = sigmoid(b_proj[vh]);
                    const float decay = std::exp(-a_pos * softplus(a_proj[vh] + dt_b));
                    float* s_mat = working_s.data() + vh * dk * dv;

                    for (size_t i = 0; i < dk * dv; ++i) s_mat[i] *= decay;
                    std::vector<float> head_out(dv, 0.0f);
                    for (size_t j = 0; j < dv; ++j) {
                        float pred_v = 0.0f;
                        for (size_t i = 0; i < dk; ++i) pred_v += s_mat[i * dv + j] * (k_raw[i] * k_inv);
                        const float delta_v = beta * (v_h[j] - pred_v);
                        float out_v = 0.0f;
                        for (size_t i = 0; i < dk; ++i) {
                            s_mat[i * dv + j] += (k_raw[i] * k_inv) * delta_v;
                            out_v += s_mat[i * dv + j] * (q_raw[i] * q_inv);
                        }
                        head_out[j] = out_v;
                    }
                    // `RMSNormGated` in Qwen3.5 is ones-centered (`plus_one_weight = false`)
                    rms_norm_weighted(
                        head_out.data(),
                        gnorm_w.size() == dv ? gnorm_w.data() : nullptr,
                        dv,
                        eps,
                        false,
                        y_heads.data() + vh * dv
                    );
                    for (size_t j = 0; j < dv; ++j) {
                        y_heads[vh * dv + j] *= silu(z_gate[vh * dv + j]);
                    }
                }
                model_.matvec(*out_t, y_heads.data(), mixer_out.data());
                if (commit_immediately) {
                    kv_.deltanet_state(deltanet_slot) = std::move(working_s);
                    kv_.deltanet_conv_state(deltanet_slot) = std::move(next_conv);
                } else if (deferred_out) {
                    deferred_out->is_full_attn = false;
                    deferred_out->slot = deltanet_slot;
                    deferred_out->next_deltanet_s = std::move(working_s);
                    deferred_out->next_deltanet_conv = std::move(next_conv);
                }
            }
        } else {
            // Gated Full Attention layer with QK-Norm + Partial YaRN RoPE + True 2-Tier 512K SDPA!
            const auto* q_t  = model_.find_tensor(prefix + "self_attn.q_proj.weight");
            const auto* k_t  = model_.find_tensor(prefix + "self_attn.k_proj.weight");
            const auto* v_t  = model_.find_tensor(prefix + "self_attn.v_proj.weight");
            const auto* o_t  = model_.find_tensor(prefix + "self_attn.o_proj.weight");
            const auto* qn_t = model_.find_tensor(prefix + "self_attn.q_norm.weight");
            const auto* kn_t = model_.find_tensor(prefix + "self_attn.k_norm.weight");

            if (q_t && k_t && v_t && o_t) {
                const size_t n_h = hp.num_attention_heads;
                const size_t n_kvh = hp.num_key_value_heads;
                const size_t hd = hp.head_dim;
                std::vector<float> q_gate(n_h * hd * 2, 0.0f);
                std::vector<float> k_vec(n_kvh * hd, 0.0f);
                std::vector<float> v_vec(n_kvh * hd, 0.0f);
                model_.matvec(*q_t, normed.data(), q_gate.data());
                model_.matvec(*k_t, normed.data(), k_vec.data());
                model_.matvec(*v_t, normed.data(), v_vec.data());

                const std::vector<float> qn_w = qn_t ? model_.dequantize_tensor(*qn_t) : std::vector<float>{};
                const std::vector<float> kn_w = kn_t ? model_.dequantize_tensor(*kn_t) : std::vector<float>{};
                const uint32_t cur_pos = kv_.committed_tokens();

                for (size_t kh_i = 0; kh_i < n_kvh; ++kh_i) {
                    float* k_h = k_vec.data() + kh_i * hd;
                    if (!kn_w.empty()) {
                        rms_norm_weighted(k_h, kn_w.data(), hd, eps, zc_norm, k_h);
                    }
                    kv_.apply_yarn_rope_inplace(k_h, cur_pos);
                }

                std::vector<float> attn_concat(n_h * hd, 0.0f);
                const size_t group = std::max<size_t>(1, n_h / std::max<size_t>(1, n_kvh));
                std::vector<float> head_attn_out(hd, 0.0f);

                for (size_t h_i = 0; h_i < n_h; ++h_i) {
                    float* q_h = q_gate.data() + h_i * (2 * hd);
                    const float* gate_h = q_h + hd;
                    if (!qn_w.empty()) {
                        rms_norm_weighted(q_h, qn_w.data(), hd, eps, zc_norm, q_h);
                    }
                    kv_.apply_yarn_rope_inplace(q_h, cur_pos);
                    const size_t kvh = h_i / group;

                    kv_.compute_sparse_paged_attention(
                        attn_slot,
                        static_cast<uint32_t>(kvh),
                        q_h,
                        k_vec.data() + kvh * hd,
                        v_vec.data() + kvh * hd,
                        head_attn_out.data()
                    );
                    for (size_t j = 0; j < hd; ++j) {
                        attn_concat[h_i * hd + j] = head_attn_out[j] * sigmoid(gate_h[j]);
                    }
                }

                model_.matvec(*o_t, attn_concat.data(), mixer_out.data());
                if (commit_immediately) {
                    kv_.commit_attention_kv(attn_slot, k_vec.data(), v_vec.data());
                } else if (deferred_out) {
                    deferred_out->is_full_attn = true;
                    deferred_out->slot = attn_slot;
                    deferred_out->attn_k = std::move(k_vec);
                    deferred_out->attn_v = std::move(v_vec);
                }
            }
        }

        std::vector<float> h_mid(d, 0.0f);
        for (size_t i = 0; i < d; ++i) h_mid[i] = x_in[i] + mixer_out[i];

        const auto* post_ln = model_.find_tensor(prefix + "post_attention_layernorm.weight");
        const std::vector<float> pln_w = post_ln ? model_.dequantize_tensor(*post_ln) : std::vector<float>{};
        rms_norm_weighted(h_mid.data(), pln_w.empty() ? nullptr : pln_w.data(), d, eps, zc_norm, normed.data());

        const auto* gate_t = model_.find_tensor(prefix + "mlp.gate_proj.weight");
        const auto* up_t   = model_.find_tensor(prefix + "mlp.up_proj.weight");
        const auto* down_t = model_.find_tensor(prefix + "mlp.down_proj.weight");
        std::vector<float> mlp_out(d, 0.0f);
        if (gate_t && up_t && down_t) {
            const size_t inter = hp.intermediate_size;
            std::vector<float> gate_v(inter, 0.0f), up_v(inter, 0.0f);
            model_.matvec(*gate_t, normed.data(), gate_v.data());
            model_.matvec(*up_t, normed.data(), up_v.data());
            for (size_t i = 0; i < inter; ++i) gate_v[i] = silu(gate_v[i]) * up_v[i];
            model_.matvec(*down_t, gate_v.data(), mlp_out.data());
        }
        std::vector<float> h_out(d, 0.0f);
        for (size_t i = 0; i < d; ++i) h_out[i] = h_mid[i] + mlp_out[i];
        return h_out;
    };

    // 2. Prelude layers [0 .. prelude_end) commit immediately
    for (uint32_t l = 0; l < hp.prelude_end; ++l) {
        h = run_hybrid_layer(l, h, /*commit_immediately=*/true, nullptr);
    }

    // 3. Exact Trained ContractiveMHCLoop (`mhc_loop.*`) matching `contractive_loop.py`!
    const size_t S = 4;
    std::array<std::vector<float>, 4> H0;
    H0[0] = h;
    {
        std::array<std::vector<float>, 3> aux_deltas;
        bool have_aux = true;
        for (int a = 0; a < 3; ++a) {
            const auto* aux_t = model_.find_tensor("mhc_loop.expansion.aux_projs." + std::to_string(a) + ".weight");
            if (!aux_t) {
                have_aux = false;
                break;
            }
            aux_deltas[a].assign(d, 0.0f);
            model_.matvec(*aux_t, h.data(), aux_deltas[a].data());
        }
        if (have_aux) {
            for (int s = 1; s < 4; ++s) {
                H0[s].assign(d, 0.0f);
                for (size_t i = 0; i < d; ++i) {
                    const float mean_d = (aux_deltas[0][i] + aux_deltas[1][i] + aux_deltas[2][i]) / 3.0f;
                    H0[s][i] = h[i] + (aux_deltas[s - 1][i] - mean_d);
                }
            }
        } else {
            for (int s = 1; s < 4; ++s) H0[s] = h;
        }
    }

    std::array<std::vector<float>, 4> streams = H0;
    std::vector<float> prev_collapsed = h;

    auto load_f32_or = [&](const std::string& name, const std::vector<float>& fallback) -> std::vector<float> {
        const auto* t = model_.find_tensor(name);
        return t ? model_.dequantize_tensor(*t) : fallback;
    };

    std::vector<float> def_w_read(hp.max_loop_steps * S, 0.0f);
    def_w_read[0] = 1.0f;
    for (uint32_t t = 1; t < hp.max_loop_steps; ++t) {
        def_w_read[t * S + 0] = 0.70f;
        for (size_t s = 1; s < S; ++s) def_w_read[t * S + s] = 0.10f;
    }
    std::vector<float> def_w_write(hp.max_loop_steps * S, 0.5f);
    for (uint32_t t = 0; t < hp.max_loop_steps; ++t) def_w_write[t * S + 0] = 1.0f;
    std::vector<float> def_w_collapse{1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> def_beta(hp.max_loop_steps, -2.0f);
    if (!def_beta.empty()) def_beta[0] = -10.0f;
    std::vector<float> def_static_logits(hp.max_loop_steps * 16, -16.0f);
    for (uint32_t t = 0; t < hp.max_loop_steps; ++t) {
        for (int r = 0; r < 4; ++r) def_static_logits[t * 16 + r * 4 + r] = 16.0f;
    }

    const std::vector<float> step_embs    = load_f32_or("mhc_loop.step_embeddings", std::vector<float>(hp.max_loop_steps * d, 0.0f));
    const std::vector<float> w_read       = load_f32_or("mhc_loop.w_read", def_w_read);
    const std::vector<float> w_write      = load_f32_or("mhc_loop.w_write", def_w_write);
    const std::vector<float> w_collapse   = load_f32_or("mhc_loop.w_collapse", def_w_collapse);
    const std::vector<float> beta_logits  = load_f32_or("mhc_loop.beta_logits", def_beta);
    const std::vector<float> alpha_logits = load_f32_or("mhc_loop.alpha_logits", std::vector<float>(hp.max_loop_steps * d, 0.0f));
    const std::vector<float> static_log   = load_f32_or("mhc_loop.router.static_logits", def_static_logits);
    const std::vector<float> pool_norm_w  = load_f32_or("mhc_loop.router.pool_norm_weight", std::vector<float>(d, 0.0f));
    const std::vector<float> dyn_gate     = load_f32_or("mhc_loop.router.dyn_gate", std::vector<float>(hp.max_loop_steps, 0.10f));
    const auto* dyn_down_t = model_.find_tensor("mhc_loop.router.dyn_down.weight");
    const auto* dyn_up_t   = model_.find_tensor("mhc_loop.router.dyn_up.weight");

    const auto* halt_norm_t = model_.find_tensor("mhc_loop.halting_head.norm.weight");
    const auto* halt_fc1_w  = model_.find_tensor("mhc_loop.halting_head.fc1.weight");
    const auto* halt_fc1_b  = model_.find_tensor("mhc_loop.halting_head.fc1.bias");
    const auto* halt_fc2_w  = model_.find_tensor("mhc_loop.halting_head.fc2.weight");
    const auto* halt_fc2_b  = model_.find_tensor("mhc_loop.halting_head.fc2.bias");
    const std::vector<float> halt_norm_w = halt_norm_t ? model_.dequantize_tensor(*halt_norm_t) : std::vector<float>{};
    const std::vector<float> h_b1 = halt_fc1_b ? model_.dequantize_tensor(*halt_fc1_b) : std::vector<float>{};
    const std::vector<float> h_b2 = halt_fc2_b ? model_.dequantize_tensor(*halt_fc2_b) : std::vector<float>{};

    const uint32_t core_count = (hp.core_end > hp.prelude_end) ? (hp.core_end - hp.prelude_end) : 0u;
    std::vector<PendingCoreLayerCommit> final_commits(core_count);

    BirkhoffMatrix4x4 last_M{};
    int executed_steps = 0;
    float final_delta = 0.0f;
    float halt_prob = 0.0f;
    std::vector<float> curr_collapsed = h;

    const int eff_t_max = std::max(1, std::min<int>(policy.t_max, static_cast<int>(hp.max_loop_steps)));
    const int eff_t_min = std::max(1, std::min<int>(policy.t_min, eff_t_max));

    for (int step_idx = 0; step_idx < eff_t_max; ++step_idx) {
        executed_steps = step_idx + 1;
        const float* e_t = step_embs.data() + static_cast<size_t>(step_idx) * d;

        // 3.1 Readout u_t = sum_s w_read[t, s] * streams[s] + e_t
        std::vector<float> u_t(d, 0.0f);
        for (size_t i = 0; i < d; ++i) {
            float acc = e_t[i];
            for (size_t s = 0; s < S; ++s) {
                acc += w_read[static_cast<size_t>(step_idx) * S + s] * streams[s][i];
            }
            u_t[i] = acc;
        }

        // 3.2 Run Core layers [prelude_end .. core_end) WITHOUT mutating `kv_`!
        // Every loop step writes its provisional commit into `final_commits`; upon halt/exit,
        // `final_commits` holds the final halted iteration's causal state.
        std::vector<float> y_t = u_t;
        for (uint32_t l = hp.prelude_end; l < hp.core_end; ++l) {
            PendingCoreLayerCommit* slot_ptr = &final_commits[l - hp.prelude_end];
            y_t = run_hybrid_layer(l, y_t, /*commit_immediately=*/false, slot_ptr);
        }

        std::vector<float> delta_core(d, 0.0f);
        for (size_t i = 0; i < d; ++i) delta_core[i] = y_t[i] - u_t[i];

        // 3.3 Dynamic + Static BirkhoffStreamRouter (`sinkhorn_mhc.py`)
        std::array<float, 16> raw_l{};
        for (size_t k = 0; k < 16; ++k) {
            raw_l[k] = static_log[static_cast<size_t>(step_idx) * 16 + k];
        }
        if (dyn_down_t && dyn_up_t) {
            std::vector<float> pooled(d, 0.0f), pooled_norm(d, 0.0f);
            for (size_t i = 0; i < d; ++i) {
                pooled[i] = 0.25f * (streams[0][i] + streams[1][i] + streams[2][i] + streams[3][i]) + e_t[i];
            }
            rms_norm_weighted(pooled.data(), pool_norm_w.data(), d, eps, /*plus_one_weight=*/true, pooled_norm.data());
            const size_t bneck = static_cast<size_t>(dyn_down_t->shape[0]);
            std::vector<float> mid(bneck, 0.0f), dyn_out(16, 0.0f);
            model_.matvec(*dyn_down_t, pooled_norm.data(), mid.data());
            for (float& mv : mid) mv = silu(mv);
            model_.matvec(*dyn_up_t, mid.data(), dyn_out.data());
            const float g_scale = std::tanh(dyn_gate[static_cast<size_t>(step_idx)]);
            for (size_t k = 0; k < 16; ++k) raw_l[k] += g_scale * dyn_out[k];
        }
        last_M = ggml_sinkhorn_birkhoff_4x4(raw_l, static_cast<int>(hp.sinkhorn_iters), hp.sinkhorn_logit_cap);

        // 3.4 Input-Anchored Contractive Update
        const float beta_t = hp.beta_max * sigmoid(beta_logits[static_cast<size_t>(step_idx)]);
        const auto* wn_t = model_.find_tensor("mhc_loop.write_norms." + std::to_string(step_idx) + ".weight");
        const std::vector<float> wn_w = wn_t ? model_.dequantize_tensor(*wn_t) : std::vector<float>{};
        std::vector<float> normed_write(d, 0.0f);
        rms_norm_weighted(delta_core.data(), wn_w.empty() ? nullptr : wn_w.data(), d, eps, /*plus_one_weight=*/false, normed_write.data());

        std::vector<float> core_term(d, 0.0f);
        const float* a_row = alpha_logits.data() + static_cast<size_t>(step_idx) * d;
        for (size_t i = 0; i < d; ++i) {
            const float alpha_i = hp.alpha_scale * std::tanh(a_row[i]);
            const float damped = alpha_i * normed_write[i];
            core_term[i] = (step_idx == 0) ? (delta_core[i] + damped) : damped;
        }

        std::array<std::vector<float>, 4> next_streams;
        for (size_t s = 0; s < S; ++s) {
            next_streams[s].assign(d, 0.0f);
            const float ww_s = w_write[static_cast<size_t>(step_idx) * S + s];
            for (size_t i = 0; i < d; ++i) {
                const float mixed =
                    last_M.at(static_cast<int>(s), 0) * streams[0][i] +
                    last_M.at(static_cast<int>(s), 1) * streams[1][i] +
                    last_M.at(static_cast<int>(s), 2) * streams[2][i] +
                    last_M.at(static_cast<int>(s), 3) * streams[3][i];
                next_streams[s][i] = (1.0f - beta_t) * mixed + beta_t * H0[s][i] + ww_s * core_term[i];
            }
        }
        streams = std::move(next_streams);

        // 3.5 Collapse streams & evaluate trained `HaltingHead`
        curr_collapsed.assign(d, 0.0f);
        for (size_t i = 0; i < d; ++i) {
            curr_collapsed[i] =
                w_collapse[0] * streams[0][i] +
                w_collapse[1] * streams[1][i] +
                w_collapse[2] * streams[2][i] +
                w_collapse[3] * streams[3][i];
        }

        double diff_sq = 0.0, cur_sq = 0.0;
        for (size_t i = 0; i < d; ++i) {
            const double df = static_cast<double>(curr_collapsed[i]) - static_cast<double>(prev_collapsed[i]);
            diff_sq += df * df;
            cur_sq += static_cast<double>(curr_collapsed[i]) * static_cast<double>(curr_collapsed[i]);
        }
        final_delta = static_cast<float>(std::sqrt(diff_sq) / (std::sqrt(cur_sq) + static_cast<double>(hp.halting_eps)));

        if (halt_fc1_w && halt_fc2_w && halt_fc1_w->shape.size() == 2 && halt_fc1_w->shape[1] == d + 1) {
            std::vector<float> h_normed(d, 0.0f);
            rms_norm_weighted(
                curr_collapsed.data(),
                halt_norm_w.empty() ? nullptr : halt_norm_w.data(),
                d,
                hp.halting_eps,
                /*plus_one_weight=*/false,
                h_normed.data()
            );
            std::vector<float> feat(d + 1, 0.0f);
            std::memcpy(feat.data(), h_normed.data(), d * sizeof(float));
            feat[d] = final_delta;
            const size_t h_dim = static_cast<size_t>(halt_fc1_w->shape[0]);
            std::vector<float> hid(h_dim, 0.0f);
            model_.matvec(*halt_fc1_w, feat.data(), hid.data());
            for (size_t i = 0; i < h_dim; ++i) {
                hid[i] = silu(hid[i] + (i < h_b1.size() ? h_b1[i] : 0.0f));
            }
            float out_logit = 0.0f;
            model_.matvec(*halt_fc2_w, hid.data(), &out_logit);
            if (!h_b2.empty()) out_logit += h_b2[0];
            halt_prob = sigmoid(out_logit);
        } else {
            halt_prob = sigmoid(4.0f * (policy.halting_epsilon - final_delta));
        }

        prev_collapsed = curr_collapsed;
        if (executed_steps >= eff_t_min && executed_steps < eff_t_max) {
            if (final_delta < policy.halting_epsilon || halt_prob > 0.85f) {
                break;
            }
        }
    }

    // POST-LOOP CAUSAL STATE COMMIT: Commit final halted iteration's Core layer states once per token!
    for (auto& pending : final_commits) {
        if (!pending.is_full_attn) {
            if (!pending.next_deltanet_s.empty()) {
                kv_.deltanet_state(pending.slot) = std::move(pending.next_deltanet_s);
            }
            if (!pending.next_deltanet_conv.empty()) {
                kv_.deltanet_conv_state(pending.slot) = std::move(pending.next_deltanet_conv);
            }
        } else {
            if (!pending.attn_k.empty() && !pending.attn_v.empty()) {
                kv_.commit_attention_kv(pending.slot, pending.attn_k.data(), pending.attn_v.data());
            }
        }
    }
    h = std::move(curr_collapsed);

    // 4. Coda layers [core_end .. num_hidden_layers) commit once per token
    for (uint32_t l = hp.core_end; l < hp.num_hidden_layers; ++l) {
        h = run_hybrid_layer(l, h, /*commit_immediately=*/true, nullptr);
    }

    // Final RMSNorm + tied LM Head argmax (`h_final` == `coda_hidden_states` in `OathForCausalLM`)
    const auto* final_ln = model_.find_tensor("norm.weight");
    const std::vector<float> fln_w = final_ln ? model_.dequantize_tensor(*final_ln) : std::vector<float>{};
    std::vector<float> h_final(d, 0.0f);
    rms_norm_weighted(h.data(), fln_w.empty() ? nullptr : fln_w.data(), d, eps, zc_norm, h_final.data());

    const auto* lm_head_t = model_.find_tensor("lm_head.weight");
    if (!lm_head_t) lm_head_t = model_.find_tensor("embed_tokens.weight");

    uint32_t best_tok = 0;
    std::vector<uint32_t> drafts;

    if (lm_head_t) {
        std::vector<float> logits(hp.vocab_size, -1e30f);
        model_.matvec(*lm_head_t, h_final.data(), logits.data());
        best_tok = static_cast<uint32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()))
        );

        // 5. Exact Native Qwen3.5 15-Tensor `mtp.*` Speculative Multi-Token Predictor
        const int max_drafts = std::min<int>(mtp_draft_k, static_cast<int>(hp.num_mtp_heads));
        const auto* mtp_fc = model_.find_tensor("mtp.fc.weight");
        if (max_drafts > 0 && mtp_fc && mtp_fc->shape.size() == 2 && mtp_fc->shape[1] == 2 * d) {
            const auto* pre_e_t = model_.find_tensor("mtp.pre_fc_norm_embedding.weight");
            const auto* pre_h_t = model_.find_tensor("mtp.pre_fc_norm_hidden.weight");
            const auto* mtp_ln_t = model_.find_tensor("mtp.norm.weight");
            const std::vector<float> pre_e_w = pre_e_t ? model_.dequantize_tensor(*pre_e_t) : std::vector<float>{};
            const std::vector<float> pre_h_w = pre_h_t ? model_.dequantize_tensor(*pre_h_t) : std::vector<float>{};
            const std::vector<float> mtp_ln_w = mtp_ln_t ? model_.dequantize_tensor(*mtp_ln_t) : std::vector<float>{};

            const size_t n_h = hp.num_attention_heads;
            const size_t n_kvh = hp.num_key_value_heads;
            const size_t hd = hp.head_dim;
            const size_t group = std::max<size_t>(1, n_h / std::max<size_t>(1, n_kvh));

            // Local causal MTP KV cache across draft steps k = 0 .. max_drafts - 1
            std::vector<std::vector<float>> mtp_past_k;
            std::vector<std::vector<float>> mtp_past_v;

            std::vector<float> mtp_state = h_final;
            uint32_t prev_pred_tok = best_tok;
            const uint32_t base_pos = kv_.committed_tokens();

            for (int k = 0; k < max_drafts; ++k) {
                std::vector<float> tok_emb(d, 0.0f), e_norm(d, 0.0f), h_norm(d, 0.0f);
                lookup_tok_emb(prev_pred_tok, tok_emb);
                rms_norm_weighted(tok_emb.data(), pre_e_w.empty() ? nullptr : pre_e_w.data(), d, eps, zc_norm, e_norm.data());
                rms_norm_weighted(mtp_state.data(), pre_h_w.empty() ? nullptr : pre_h_w.data(), d, eps, zc_norm, h_norm.data());

                std::vector<float> cat_eh(2 * d, 0.0f);
                std::memcpy(cat_eh.data(), e_norm.data(), d * sizeof(float));
                std::memcpy(cat_eh.data() + d, h_norm.data(), d * sizeof(float));

                std::vector<float> fused(d, 0.0f);
                model_.matvec(*mtp_fc, cat_eh.data(), fused.data());

                const uint32_t m_layer = static_cast<uint32_t>(k) % std::max<uint32_t>(1u, hp.mtp_num_hidden_layers);
                const std::string mpref = "mtp.layers." + std::to_string(m_layer) + ".";
                const auto* m_in_ln = model_.find_tensor(mpref + "input_layernorm.weight");
                const auto* m_q = model_.find_tensor(mpref + "self_attn.q_proj.weight");
                const auto* m_k = model_.find_tensor(mpref + "self_attn.k_proj.weight");
                const auto* m_v = model_.find_tensor(mpref + "self_attn.v_proj.weight");
                const auto* m_o = model_.find_tensor(mpref + "self_attn.o_proj.weight");
                const auto* m_qn = model_.find_tensor(mpref + "self_attn.q_norm.weight");
                const auto* m_kn = model_.find_tensor(mpref + "self_attn.k_norm.weight");

                std::vector<float> h_layer = fused;
                if (m_q && m_k && m_v && m_o) {
                    const std::vector<float> miln_w = m_in_ln ? model_.dequantize_tensor(*m_in_ln) : std::vector<float>{};
                    std::vector<float> m_normed(d, 0.0f);
                    rms_norm_weighted(fused.data(), miln_w.empty() ? nullptr : miln_w.data(), d, eps, zc_norm, m_normed.data());

                    std::vector<float> qg(n_h * hd * 2, 0.0f), kv_k(n_kvh * hd, 0.0f), kv_v(n_kvh * hd, 0.0f);
                    model_.matvec(*m_q, m_normed.data(), qg.data());
                    model_.matvec(*m_k, m_normed.data(), kv_k.data());
                    model_.matvec(*m_v, m_normed.data(), kv_v.data());

                    const std::vector<float> mqn_w = m_qn ? model_.dequantize_tensor(*m_qn) : std::vector<float>{};
                    const std::vector<float> mkn_w = m_kn ? model_.dequantize_tensor(*m_kn) : std::vector<float>{};
                    const uint32_t pos_k = base_pos + static_cast<uint32_t>(k + 1);

                    for (size_t kh_i = 0; kh_i < n_kvh; ++kh_i) {
                        float* kp = kv_k.data() + kh_i * hd;
                        if (!mkn_w.empty()) rms_norm_weighted(kp, mkn_w.data(), hd, eps, zc_norm, kp);
                        kv_.apply_yarn_rope_inplace(kp, pos_k);
                    }
                    mtp_past_k.push_back(kv_k);
                    mtp_past_v.push_back(kv_v);

                    std::vector<float> m_attn_cat(n_h * hd, 0.0f);
                    const float inv_sq = 1.0f / std::sqrt(static_cast<float>(hd));
                    for (size_t h_i = 0; h_i < n_h; ++h_i) {
                        float* qp = qg.data() + h_i * (2 * hd);
                        const float* gp = qp + hd;
                        if (!mqn_w.empty()) rms_norm_weighted(qp, mqn_w.data(), hd, eps, zc_norm, qp);
                        kv_.apply_yarn_rope_inplace(qp, pos_k);
                        const size_t kvh = h_i / group;

                        std::vector<float> scores(mtp_past_k.size(), 0.0f);
                        float max_sc = -1e30f;
                        for (size_t t_p = 0; t_p < mtp_past_k.size(); ++t_p) {
                            const float* kt = mtp_past_k[t_p].data() + kvh * hd;
                            double dot = 0.0;
                            for (size_t j = 0; j < hd; ++j) dot += static_cast<double>(qp[j]) * static_cast<double>(kt[j]);
                            scores[t_p] = static_cast<float>(dot) * inv_sq;
                            max_sc = std::max(max_sc, scores[t_p]);
                        }
                        float sum_e = 0.0f;
                        for (float& sc : scores) {
                            sc = std::exp(sc - max_sc);
                            sum_e += sc;
                        }
                        for (size_t j = 0; j < hd; ++j) {
                            float v_acc = 0.0f;
                            for (size_t t_p = 0; t_p < mtp_past_v.size(); ++t_p) {
                                v_acc += (scores[t_p] / std::max(sum_e, 1e-12f)) * mtp_past_v[t_p][kvh * hd + j];
                            }
                            m_attn_cat[h_i * hd + j] = v_acc * sigmoid(gp[j]);
                        }
                    }
                    std::vector<float> m_o_out(d, 0.0f);
                    model_.matvec(*m_o, m_attn_cat.data(), m_o_out.data());
                    for (size_t i = 0; i < d; ++i) h_layer[i] += m_o_out[i];

                    const auto* m_pln = model_.find_tensor(mpref + "post_attention_layernorm.weight");
                    const auto* m_gate = model_.find_tensor(mpref + "mlp.gate_proj.weight");
                    const auto* m_up   = model_.find_tensor(mpref + "mlp.up_proj.weight");
                    const auto* m_down = model_.find_tensor(mpref + "mlp.down_proj.weight");
                    if (m_gate && m_up && m_down) {
                        const std::vector<float> mpln_w = m_pln ? model_.dequantize_tensor(*m_pln) : std::vector<float>{};
                        rms_norm_weighted(h_layer.data(), mpln_w.empty() ? nullptr : mpln_w.data(), d, eps, zc_norm, m_normed.data());
                        const size_t inter = hp.intermediate_size;
                        std::vector<float> gv(inter, 0.0f), uv(inter, 0.0f), dv_out(d, 0.0f);
                        model_.matvec(*m_gate, m_normed.data(), gv.data());
                        model_.matvec(*m_up, m_normed.data(), uv.data());
                        for (size_t i = 0; i < inter; ++i) gv[i] = silu(gv[i]) * uv[i];
                        model_.matvec(*m_down, gv.data(), dv_out.data());
                        for (size_t i = 0; i < d; ++i) h_layer[i] += dv_out[i];
                    }
                }

                rms_norm_weighted(h_layer.data(), mtp_ln_w.empty() ? nullptr : mtp_ln_w.data(), d, eps, zc_norm, mtp_state.data());
                std::vector<float> mtp_logits(hp.vocab_size, -1e30f);
                model_.matvec(*lm_head_t, mtp_state.data(), mtp_logits.data());
                const uint32_t d_tok = static_cast<uint32_t>(
                    std::distance(mtp_logits.begin(), std::max_element(mtp_logits.begin(), mtp_logits.end()))
                );
                drafts.push_back(d_tok);
                prev_pred_tok = d_tok;
            }
        }
    }

    kv_.finalize_token_commit();
    return TokenStepResult{best_tok, std::move(drafts), executed_steps, final_delta, halt_prob, last_M};
}

std::vector<uint32_t> OathInferenceEngine::generate(
    const std::vector<uint32_t>& prompt_tokens,
    uint32_t max_new_tokens,
    ThinkingMode mode,
    int mtp_draft_k,
    RuntimeTelemetry* telemetry_out,
    bool stop_on_eos
) {
    const uint32_t remaining = kv_.config().max_context_tokens - kv_.committed_tokens();
    if (prompt_tokens.empty() || prompt_tokens.size() > remaining) {
        throw std::invalid_argument("Prompt is empty or exceeds the remaining context window");
    }
    max_new_tokens = std::min(max_new_tokens, remaining - static_cast<uint32_t>(prompt_tokens.size()));
    last_finish_reason_ = "length";
    const auto& hp = model_.hparams();
    const auto t_prefill_start = std::chrono::steady_clock::now();
    TokenStepResult last_res{};
    double total_loops = 0.0;
    uint64_t total_steps = 0;

    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        const bool is_last = (i + 1 == prompt_tokens.size());
        last_res = step_token(prompt_tokens[i], mode, is_last ? mtp_draft_k : 0);
        total_loops += last_res.executed_loop_steps;
        ++total_steps;
    }
    const auto t_prefill_end = std::chrono::steady_clock::now();

    std::vector<uint32_t> generated;
    generated.reserve(max_new_tokens);
    uint64_t mtp_proposed = 0, mtp_accepted = 0;

    const auto t_decode_start = std::chrono::steady_clock::now();
    auto emit = [&](uint32_t token) {
        if (stop_on_eos && (token == hp.eos_token_id || token == hp.eot_token_id || token == hp.im_end_token_id)) {
            last_finish_reason_ = "stop";
        } else {
            generated.push_back(token);
        }
    };
    if (max_new_tokens > 0) emit(last_res.next_token_id);

    while (last_finish_reason_ != "stop" && generated.size() < max_new_tokens) {
        const auto drafts = std::move(last_res.mtp_draft_tokens);
        size_t draft_index = 0;
        do {
            // Evaluate only already verified inputs, never an unverified draft or suffix.
            const bool has_draft = draft_index < drafts.size();
            const bool can_draft = generated.size() + 1 < max_new_tokens;
            last_res = step_token(generated.back(), mode, can_draft ? mtp_draft_k : 0);
            total_loops += last_res.executed_loop_steps;
            ++total_steps;
            const bool accepted = has_draft && drafts[draft_index] == last_res.next_token_id;
            mtp_proposed += has_draft;
            mtp_accepted += accepted;
            emit(last_res.next_token_id);
            if (!accepted) break;
            ++draft_index;
        } while (last_finish_reason_ != "stop" && generated.size() < max_new_tokens);
    }
    const auto t_decode_end = std::chrono::steady_clock::now();

    if (telemetry_out) {
        const double prefill_s = std::max(
            1e-6, std::chrono::duration<double>(t_prefill_end - t_prefill_start).count()
        );
        const double decode_s = std::max(
            1e-6, std::chrono::duration<double>(t_decode_end - t_decode_start).count()
        );
        const KVMemoryTelemetry mem = kv_.memory_telemetry();
        telemetry_out->vram_used_mb = mem.total_vram_used_mb;
        telemetry_out->ram_kv_mb = mem.cold_ram_kv_mb;
        telemetry_out->deltanet_state_mb = mem.deltanet_state_vram_mb;
        telemetry_out->avg_loop_depth_T = total_loops / static_cast<double>(std::max<uint64_t>(1, total_steps));
        telemetry_out->mtp_accept_rate = (mtp_proposed > 0)
            ? (static_cast<double>(mtp_accepted) / static_cast<double>(mtp_proposed))
            : 0.0;
        telemetry_out->prefill_tok_s = static_cast<double>(prompt_tokens.size()) / prefill_s;
        telemetry_out->decode_tok_s = static_cast<double>(generated.size()) / decode_s;
        telemetry_out->total_generated_tokens = generated.size();
    }
    return generated;
}

} // namespace oath
