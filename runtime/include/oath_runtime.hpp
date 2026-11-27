#pragma once
// ============================================================================
// Oath 1.o Local Runtime (`oath-runtime`) — Octanon Labs (Apache-2.0)
// Target Hardware: Windows 11 Lenovo LOQ (i5-12450HX, 16 GB RAM, Arc A530M 4GB)
// ============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace oath {

// Exact GGML quantization type IDs matching Python `merge_and_quantize.py`
constexpr uint32_t GGML_TYPE_F32  = 0;
constexpr uint32_t GGML_TYPE_F16  = 1;
constexpr uint32_t GGML_TYPE_Q4_0 = 2;
constexpr uint32_t GGML_TYPE_Q4_K = 12;

enum class ThinkingMode : uint8_t {
    NONE = 0, // Fixed T=1, 0 explicit <think> tokens
    LOW  = 1, // Embedded latent T=2, <= 384 explicit <think> tokens
    HIGH = 2  // Adaptive latent T=2..4 (tau=0.03), up to 131,072 output tokens
};

struct ModeRuntimePolicy {
    ThinkingMode mode;
    int t_min;
    int t_max;
    float halting_epsilon;
    int max_explicit_think_tokens;
    const char* special_token;
};

ModeRuntimePolicy get_mode_policy(ThinkingMode mode);
ThinkingMode parse_thinking_mode(const std::string& raw);
std::string thinking_mode_to_string(ThinkingMode mode);

// ----------------------------------------------------------------------------
// 1. Exact 4x4 Log-Domain + Damped Schur-Newton Sinkhorn Birkhoff Projection
// ----------------------------------------------------------------------------
struct BirkhoffMatrix4x4 {
    std::array<float, 16> m{}; // Row-major 4x4 doubly stochastic matrix in B_4

    float at(int r, int c) const noexcept { return m[static_cast<size_t>(r * 4 + c)]; }
    float& at(int r, int c) noexcept { return m[static_cast<size_t>(r * 4 + c)]; }
};

BirkhoffMatrix4x4 ggml_sinkhorn_birkhoff_4x4(
    const std::array<float, 16>& raw_logits,
    int num_iters = 10,
    float logit_cap = 8.5f
) noexcept;

float compute_spectral_norm_4x4(const BirkhoffMatrix4x4& mat) noexcept;

// ----------------------------------------------------------------------------
// 2. Binary `.oath` / GGUF v3 Reader, Embedded BPE Tokenizer & Quant Kernels
// ----------------------------------------------------------------------------
struct GGUFTensorView {
    std::string name;
    std::vector<uint64_t> shape; // Stored in PyTorch row-major order [rows, cols, ...]
    uint32_t ggml_type = GGML_TYPE_F32;
    uint64_t data_offset = 0;
    uint64_t byte_length = 0;
    const uint8_t* data_ptr = nullptr;

    size_t num_elements() const noexcept;
};

struct OathArchHyperparams {
    uint32_t vocab_size = 248320;
    uint32_t hidden_size = 2560;
    uint32_t intermediate_size = 9216;
    uint32_t num_hidden_layers = 32;
    uint32_t prelude_end = 8;
    uint32_t core_end = 24;
    uint32_t num_streams = 4;
    uint32_t max_loop_steps = 4;
    uint32_t sinkhorn_iters = 10;
    float sinkhorn_logit_cap = 8.5f;
    float beta_max = 0.35f;
    float alpha_scale = 0.25f;
    float rms_norm_eps = 1e-6f;
    bool zero_centered_rms_norm = true;
    uint32_t halting_hidden_dim = 256;
    float halting_eps = 1e-6f;
    uint32_t num_attention_heads = 16;
    uint32_t num_key_value_heads = 4;
    uint32_t head_dim = 256;
    float partial_rotary_factor = 0.25f;
    float rope_theta = 10000000.0f;
    uint32_t original_max_position_embeddings = 262144;
    uint32_t linear_num_key_heads = 16;
    uint32_t linear_num_value_heads = 32;
    uint32_t linear_key_head_dim = 128;
    uint32_t linear_value_head_dim = 128;
    uint32_t linear_conv_kernel_dim = 4;
    uint32_t context_length = 524288;
    bool yarn_enabled = true;
    float yarn_factor = 2.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_mscale = 1.07f;
    uint32_t mtp_num_hidden_layers = 1;
    uint32_t num_mtp_heads = 2;
    uint32_t pad_token_id = 248044;
    uint32_t eos_token_id = 248046;
    uint32_t eot_token_id = 248044;
    uint32_t im_start_token_id = 248045;
    uint32_t im_end_token_id = 248046;
    uint32_t mode_none_token_id = 248315;
    uint32_t mode_low_token_id = 248316;
    uint32_t mode_high_token_id = 248317;
    bool is_static_qwen35_gguf = false;
};

class VulkanComputeEngine;

class OathGGUFModel {
public:
    bool load_from_file(const std::string& path, std::string* err_out = nullptr);

    const OathArchHyperparams& hparams() const noexcept { return hparams_; }
    const std::unordered_map<std::string, std::string>& str_meta() const noexcept { return str_meta_; }
    const std::vector<std::string>& vocab_tokens() const noexcept { return vocab_tokens_; }
    const GGUFTensorView* find_tensor(const std::string& name) const noexcept;
    const GGUFTensorView* find_model_tensor(const std::string& oath_name, const std::string& gguf_name) const noexcept;
    const GGUFTensorView* find_layer_tensor(
        uint32_t l_idx,
        const std::string& oath_suffix,
        const std::string& gguf_suffix
    ) const noexcept;
    size_t tensor_count() const noexcept { return tensors_.size(); }
    size_t file_size_bytes() const noexcept { return raw_bytes_.size(); }

    void attach_vulkan_engine(VulkanComputeEngine* vk_engine) noexcept { vk_engine_ = vk_engine; }

    // Embedded BPE tokenizer & detokenizer from `tokenizer.ggml.tokens` & `tokenizer.ggml.merges`
    std::vector<uint32_t> encode_bpe(const std::string& text, std::optional<ThinkingMode> prepend_mode = std::nullopt) const;
    std::string decode_bpe(const std::vector<uint32_t>& token_ids, bool skip_special = true) const;
    uint32_t mode_token_id(ThinkingMode mode) const noexcept;

    // Dequantize any tensor into contiguous FP32 buffer
    std::vector<float> dequantize_tensor(const GGUFTensorView& t) const;

    // Fused quantized or Vulkan-accelerated matrix-vector & batched matrix-matrix product
    // y_batch[b * rows + r] = sum_c W[r, c] * x_batch[b * cols + c]
    void matvec(const GGUFTensorView& weight, const float* x, float* y_out) const;
    void matbatch(const GGUFTensorView& weight, const float* x_batch, float* y_batch, uint32_t batch) const;

private:
    void matvec_cpu(const GGUFTensorView& weight, const float* x, float* y) const;
    OathArchHyperparams hparams_{};
    std::unordered_map<std::string, std::string> str_meta_;
    std::unordered_map<std::string, uint64_t> u64_meta_;
    std::unordered_map<std::string, float> f32_meta_;
    std::unordered_map<std::string, GGUFTensorView> tensors_;
    std::vector<std::string> vocab_tokens_;
    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;
    bool is_gpt2_byte_bpe_ = false;
    std::vector<uint8_t> raw_bytes_;
    VulkanComputeEngine* vk_engine_ = nullptr;
};

float fp16_to_fp32(uint16_t h) noexcept;
uint16_t fp32_to_fp16(float f) noexcept;
void dequantize_q4_0_row(const uint8_t* raw, size_t n_elems, float* out) noexcept;
void dequantize_q4_k_row(const uint8_t* raw, size_t n_elems, float* out) noexcept;
float vec_dot_q4_0_f32(const uint8_t* q4_row, const float* x, size_t n_elems) noexcept;
float vec_dot_q4_k_f32(const uint8_t* q4k_row, const float* x, size_t n_elems) noexcept;

// ----------------------------------------------------------------------------
// 3. Two-Tier 512K Context Engine (4 GB VRAM Hot Tier + 16 GB RAM Cold Pages)
//    + Partial YaRN RoPE + True Sparse Paged SDPA + Constant O(1) DeltaNet State
// ----------------------------------------------------------------------------
struct PagedKVConfig {
    uint32_t num_attn_layers = 8;          // Only the 8 Gated Attention layers use KV cache!
    uint32_t num_deltanet_layers = 24;     // 24 Gated DeltaNet layers use constant O(1) state
    uint32_t num_kv_heads = 4;
    uint32_t head_dim = 256;
    float partial_rotary_factor = 0.25f;
    float rope_theta = 10000000.0f;
    uint32_t orig_max_pos = 262144;
    bool yarn_enabled = true;
    float yarn_factor = 2.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_mscale = 1.07f;
    uint32_t linear_num_key_heads = 16;
    uint32_t linear_num_value_heads = 32;
    uint32_t linear_key_head_dim = 128;
    uint32_t linear_value_head_dim = 128;
    uint32_t linear_conv_kernel_dim = 4;
    uint32_t sink_tokens = 128;            // First 128 Attention Sink tokens pinned in VRAM
    uint32_t hot_window_tokens = 32768;    // 32K-64K sliding window pinned in Arc A530M VRAM
    uint32_t page_size_tokens = 256;       // 256-token compressed Q4_0 cold RAM pages
    uint32_t top_b_cold_pages = 32;        // Fetch top-32 pages (8,192 tokens) per decode step
    uint32_t max_context_tokens = 524288;
    float vram_limit_mb = 4096.0f;
    float model_weights_vram_mb = 2100.0f;
    float runtime_scratch_vram_mb = 350.0f;
};

struct KVMemoryTelemetry {
    double weights_vram_mb = 0.0;
    double deltanet_state_vram_mb = 0.0;
    double hot_kv_vram_mb = 0.0;
    double total_vram_used_mb = 0.0;
    double cold_ram_kv_mb = 0.0;
    uint32_t total_committed_tokens = 0;
    uint32_t cold_pages_allocated = 0;
    bool fits_4gb_vram = true;
};

class TwoTierPagedKVCache512K {
public:
    struct TokenQ4Entry {
        uint32_t token_pos = 0;
        std::vector<uint8_t> k_q4; // Q4_0 compressed per-head [num_kv_heads * q4_bytes_per_head_]
        std::vector<uint8_t> v_q4;
    };

    struct ColdRAMPage256 {
        uint32_t start_token_pos = 0;
        uint32_t num_tokens = 0;
        std::vector<uint8_t> k_q4_blob; // 256 * q4_bytes_per_vec_
        std::vector<uint8_t> v_q4_blob;
        // Per-KV-head bounding box: [num_kv_heads * head_dim] min and max for Quest upper-bound scoring
        std::vector<float> k_min;
        std::vector<float> k_max;
    };

    struct LayerTierStorage {
        std::vector<TokenQ4Entry> sink_vram; // <= 128 tokens
        std::vector<TokenQ4Entry> hot_vram;  // <= hot_window_tokens + page_size_tokens
        std::vector<ColdRAMPage256> cold_ram_pages;
    };

    struct CacheSnapshot {
        uint32_t committed_tokens = 0;
        std::vector<LayerTierStorage> attn_layers;
        std::vector<std::vector<float>> deltanet_states;
        std::vector<std::vector<float>> deltanet_conv_states;
    };

    // O(1) sequence-length-independent rollback point (copies ZERO cold pages & ZERO hot KV entries!)
    struct LightRollbackPoint {
        uint32_t committed_tokens = 0;
        std::vector<size_t> sink_sizes;
        std::vector<size_t> hot_sizes;
        std::vector<size_t> cold_sizes;
        std::vector<std::vector<float>> deltanet_states;
        std::vector<std::vector<float>> deltanet_conv_states;
    };

    explicit TwoTierPagedKVCache512K(const PagedKVConfig& cfg = PagedKVConfig{});

    // Apply partial YaRN-scaled RoPE (`_rotate_half` on leading `rotary_dim` channels) matching `layers.py`
    void apply_yarn_rope_inplace(
        float* head_vec,
        uint32_t token_pos,
        float yarn_factor = -1.0f,
        uint32_t orig_max_pos = 0,
        float rope_theta = -1.0f
    ) const noexcept;

    // Append a committed token's K and V [num_kv_heads * head_dim] for `attn_layer_idx` in [0..num_attn_layers)
    void commit_attention_kv(
        uint32_t attn_layer_idx,
        const float* k_fp32,
        const float* v_fp32,
        bool allow_cold_seal = true
    );
    void flush_pending_cold_seals();

    // True 2-Tier 512K Online-Softmax Scaled Dot-Product Attention over:
    //   1) Pinned Sink VRAM [0..127]
    //   2) Quest Top-B Cold Host RAM Pages (each 256 Q4_0 tokens)
    //   3) Hot Sliding Window VRAM (32K-64K Q4_0 tokens)
    //   4) Current token `(cur_k_head, cur_v_head)` (exact diagonal substitution on loop steps t=1..T!)
    void compute_sparse_paged_attention(
        uint32_t attn_layer_idx,
        uint32_t kv_head_idx,
        const float* query_head_fp32,
        const float* cur_k_head_fp32,
        const float* cur_v_head_fp32,
        float* out_head_fp32
    ) const;

    // Advance committed sequence counter after all 8 attention layers commit token `n`
    void finalize_token_commit();

    // Quest hypercube bounding-box scorer: returns top-B cold page indices for `query_head`
    std::vector<uint32_t> select_top_b_cold_pages(
        uint32_t attn_layer_idx,
        uint32_t kv_head_idx,
        const float* query_head_fp32
    ) const;

    // Access DeltaNet persistent recurrent state S [num_v_heads * d_k * d_v] + causal conv1d state
    std::vector<float>& deltanet_state(uint32_t deltanet_layer_idx);
    const std::vector<float>& deltanet_state(uint32_t deltanet_layer_idx) const;
    std::vector<float>& deltanet_conv_state(uint32_t deltanet_layer_idx);
    const std::vector<float>& deltanet_conv_state(uint32_t deltanet_layer_idx) const;

    CacheSnapshot capture_snapshot() const;
    void restore_snapshot(CacheSnapshot snap);

    LightRollbackPoint capture_light_rollback() const;
    void restore_light_rollback(LightRollbackPoint rb);

    uint32_t committed_tokens() const noexcept { return committed_tokens_; }
    uint32_t cold_page_count(uint32_t attn_layer_idx) const noexcept;
    KVMemoryTelemetry memory_telemetry() const noexcept;
    const PagedKVConfig& config() const noexcept { return cfg_; }

private:
    void seal_oldest_256_to_cold_ram(uint32_t attn_layer_idx);

    PagedKVConfig cfg_;
    uint32_t rotary_dim_ = 64;
    std::vector<float> yarn_inv_freq_;
    float eff_mscale_ = 1.0f;
    size_t kv_dim_ = 0;
    size_t q4_bytes_per_head_ = 0;
    size_t q4_bytes_per_vec_ = 0;
    uint32_t committed_tokens_ = 0;
    std::vector<LayerTierStorage> attn_layers_;
    std::vector<std::vector<float>> deltanet_states_;
    std::vector<std::vector<float>> deltanet_conv_states_;
};

// ----------------------------------------------------------------------------
// 4. Intel Arc A530M Vulkan Device Discovery, Guardrail & SPIR-V Compute Engine
// ----------------------------------------------------------------------------
struct VulkanAdapterCandidate {
    std::string name;
    uint32_t device_type = 0; // 1 = INTEGRATED_GPU, 2 = DISCRETE_GPU, 4 = CPU
    double dedicated_vram_mb = 0.0;
};

struct VulkanDeviceReport {
    bool vulkan_loader_found = false;
    bool selected_ok = false;
    int selected_device_index = -1;
    std::string selected_device_name;
    double dedicated_vram_mb = 0.0;
    bool is_discrete_or_arc = false;
    std::vector<std::string> enumerated_devices;
    std::string diagnostic_message;
};

VulkanDeviceReport evaluate_vulkan_adapter_guardrail(
    const std::vector<VulkanAdapterCandidate>& candidates,
    const std::string& preferred_match = "Arc",
    bool allow_igpu_fallback = false
);

VulkanDeviceReport select_intel_arc_vulkan_device(
    const std::string& preferred_match = "Arc",
    bool allow_igpu_fallback = false
);

class VulkanComputeEngine {
public:
    VulkanComputeEngine();
    ~VulkanComputeEngine();

    VulkanComputeEngine(const VulkanComputeEngine&) = delete;
    VulkanComputeEngine& operator=(const VulkanComputeEngine&) = delete;

    // Initialize Vulkan 1.2 device, compute queue, & embedded SPIR-V F32 / Q4_0 / Q4_K compute pipelines
    bool initialize(const std::string& preferred_match = "Arc", bool allow_fallback_device = true);
    bool is_ready() const noexcept;
    const VulkanDeviceReport& report() const noexcept { return report_; }

    // Execute real GPU/ICD SPIR-V compute shaders across `batch >= 1` vectors
    bool dispatch_matvec_f32(
        const float* weight_row_major,
        const float* x_vec,
        float* y_out,
        uint32_t rows,
        uint32_t cols
    );

    bool dispatch_matbatch_f32(
        const float* weight_row_major,
        const float* x_batch,
        float* y_batch,
        uint32_t rows,
        uint32_t cols,
        uint32_t batch
    );

    bool dispatch_matbatch_q4_0(
        const uint8_t* weight_q4_0,
        size_t weight_bytes,
        const float* x_batch,
        float* y_batch,
        uint32_t rows,
        uint32_t cols,
        uint32_t batch
    );

    bool dispatch_matbatch_q4_k(
        const uint8_t* weight_q4_k,
        size_t weight_bytes,
        const float* x_batch,
        float* y_batch,
        uint32_t rows,
        uint32_t cols,
        uint32_t batch
    );

private:
    bool dispatch_matrix(uint32_t pipeline_index, const void* weights, size_t weight_bytes,
                         const float* input, float* output, uint32_t rows, uint32_t cols, uint32_t batch);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    VulkanDeviceReport report_{};
};

// ----------------------------------------------------------------------------
// 5. Contractive mHC Core Engine + Post-Loop Commit + MTP Self-Drafting
// ----------------------------------------------------------------------------
struct TokenStepResult {
    uint32_t next_token_id = 0;
    std::vector<uint32_t> mtp_draft_tokens;
    int executed_loop_steps = 1;
    float final_delta = 0.0f;
    float halt_probability = 1.0f;
    BirkhoffMatrix4x4 last_birkhoff{};
};

struct RuntimeTelemetry {
    double vram_used_mb = 0.0;
    double ram_kv_mb = 0.0;
    double deltanet_state_mb = 0.0;
    double avg_loop_depth_T = 0.0;
    double mtp_accept_rate = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    uint64_t total_generated_tokens = 0;
};

class OathInferenceEngine {
public:
    OathInferenceEngine(const OathGGUFModel& model, TwoTierPagedKVCache512K& kv_cache);

    // Forward single token at `pos` with post-loop-only DeltaNet/KV commit & native `mtp.*` drafting!
    TokenStepResult step_token(uint32_t token_id, ThinkingMode mode, int mtp_draft_k = 2);

    // Drafts are verified in causal order; a rejected draft is never committed.
    std::vector<uint32_t> generate(
        const std::vector<uint32_t>& prompt_tokens,
        uint32_t max_new_tokens,
        ThinkingMode mode,
        int mtp_draft_k,
        RuntimeTelemetry* telemetry_out = nullptr,
        bool stop_on_eos = false
    );

    const std::string& last_finish_reason() const noexcept { return last_finish_reason_; }

private:
    const OathGGUFModel& model_;
    TwoTierPagedKVCache512K& kv_;
    std::string last_finish_reason_ = "length";
};

} // namespace oath
