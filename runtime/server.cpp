// ============================================================================
// `server.cpp` — OpenAI-Compatible HTTP Server + CLI for `oath-runtime`
// Executes embedded BPE tokenization/detokenization from `.oath` GGUF v3,
// Vulkan SPIR-V compute acceleration, `thinking_mode: "none" | "low" | "high"`,
// `--ctx-size 524288`, `--max-tokens 131072`, `--mtp-draft 2`, & telemetry.
// ============================================================================

#include "oath_runtime.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
using socket_handle_t = SOCKET;
constexpr socket_handle_t INVALID_SOCK = INVALID_SOCKET;
inline void close_sock(socket_handle_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using socket_handle_t = int;
constexpr socket_handle_t INVALID_SOCK = -1;
inline void close_sock(socket_handle_t s) { close(s); }
#endif

namespace {

std::string extract_json_string_field(const std::string& body, const std::string& key, const std::string& def_val) {
    const std::string needle = "\"" + key + "\"";
    size_t search_from = 0;
    size_t last_found = std::string::npos;
    while (true) {
        const size_t p = body.find(needle, search_from);
        if (p == std::string::npos) break;
        last_found = p;
        search_from = p + needle.size();
    }
    if (last_found == std::string::npos) return def_val;
    const size_t colon = body.find(':', last_found + needle.size());
    if (colon == std::string::npos) return def_val;
    const size_t q1 = body.find('"', colon + 1);
    if (q1 == std::string::npos) return def_val;
    std::string out;
    for (size_t i = q1 + 1; i < body.size(); ++i) {
        if (body[i] == '\\' && i + 1 < body.size()) {
            const char nx = body[++i];
            if (nx == 'n') out.push_back('\n');
            else if (nx == 't') out.push_back('\t');
            else if (nx == 'r') out.push_back('\r');
            else out.push_back(nx);
        } else if (body[i] == '"') {
            return out;
        } else {
            out.push_back(body[i]);
        }
    }
    return def_val;
}

uint32_t extract_json_uint_field(const std::string& body, const std::string& key, uint32_t def_val) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = body.find(needle);
    if (pos == std::string::npos) return def_val;
    const size_t colon = body.find(':', pos + needle.size());
    if (colon == std::string::npos) return def_val;
    size_t p = colon + 1;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    if (p >= body.size() || body[p] < '0' || body[p] > '9') return def_val;
    return static_cast<uint32_t>(std::strtoul(body.c_str() + p, nullptr, 10));
}

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        if (c == '"') oss << "\\\"";
        else if (c == '\\') oss << "\\\\";
        else if (c == '\n') oss << "\\n";
        else if (c == '\r') oss << "\\r";
        else if (c == '\t') oss << "\\t";
        else if (c < 0x20u) {
            oss << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c) << std::dec;
        } else {
            oss << static_cast<char>(c);
        }
    }
    return oss.str();
}

bool read_http_request(socket_handle_t client, std::string& request) {
    constexpr size_t max_header = 16384;
    constexpr size_t max_body = 8 * 1024 * 1024;
    char buffer[8192];
    auto receive = [&]() {
        const int received = recv(client, buffer, sizeof(buffer), 0);
        if (received <= 0) return false;
        request.append(buffer, static_cast<size_t>(received));
        return true;
    };
    size_t header_end = request.find("\r\n\r\n");
    while (header_end == std::string::npos) {
        if (request.size() >= max_header || !receive()) return false;
        header_end = request.find("\r\n\r\n");
    }
    if (header_end >= max_header) return false;
    size_t length = 0;
    bool has_length = false;
    std::istringstream headers(request.substr(0, header_end));
    std::string line;
    std::getline(headers, line);
    const bool is_post = line.starts_with("POST ");
    while (std::getline(headers, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) return false;
        std::string name = line.substr(0, colon);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (name == "transfer-encoding") return false;
        if (name != "content-length") continue;
        if (has_length) return false;
        has_length = true;
        const auto first = line.find_first_not_of(" \t\r", colon + 1);
        const auto last = line.find_last_not_of(" \t\r");
        if (first == std::string::npos) return false;
        const auto* end = line.data() + last + 1;
        const auto parsed = std::from_chars(line.data() + first, end, length);
        if (parsed.ec != std::errc{} || parsed.ptr != end || length > max_body) return false;
    }
    if (is_post && !has_length) return false;
    const size_t expected = header_end + 4 + length;
    while (request.size() < expected) if (!receive()) return false;
    request.resize(expected);
    return true;
}

oath::PagedKVConfig build_kv_config_from_model(
    const oath::OathGGUFModel& model,
    uint32_t hot_tokens,
    uint32_t ctx_size
) {
    const auto& hp = model.hparams();
    oath::PagedKVConfig kv_cfg{};
    kv_cfg.num_attn_layers = hp.num_hidden_layers / 4u;
    kv_cfg.num_deltanet_layers = hp.num_hidden_layers - kv_cfg.num_attn_layers;
    kv_cfg.num_kv_heads = hp.num_key_value_heads;
    kv_cfg.head_dim = hp.head_dim;
    kv_cfg.partial_rotary_factor = hp.partial_rotary_factor;
    kv_cfg.rope_theta = hp.rope_theta;
    kv_cfg.orig_max_pos = hp.original_max_position_embeddings;
    kv_cfg.yarn_enabled = hp.yarn_enabled;
    kv_cfg.yarn_factor = hp.yarn_factor;
    kv_cfg.yarn_beta_fast = hp.yarn_beta_fast;
    kv_cfg.yarn_beta_slow = hp.yarn_beta_slow;
    kv_cfg.yarn_mscale = hp.yarn_mscale;
    kv_cfg.linear_num_key_heads = hp.linear_num_key_heads;
    kv_cfg.linear_num_value_heads = hp.linear_num_value_heads;
    kv_cfg.linear_key_head_dim = hp.linear_key_head_dim;
    kv_cfg.linear_value_head_dim = hp.linear_value_head_dim;
    kv_cfg.linear_conv_kernel_dim = hp.linear_conv_kernel_dim;
    kv_cfg.hot_window_tokens = hot_tokens;
    kv_cfg.max_context_tokens = ctx_size;
    kv_cfg.model_weights_vram_mb = static_cast<float>(model.file_size_bytes()) / (1024.0f * 1024.0f);
    return kv_cfg;
}

void print_telemetry_banner(const oath::RuntimeTelemetry& tel, oath::ThinkingMode mode) {
    std::cout << std::fixed << std::setprecision(2)
              << "[oath-runtime telemetry] "
              << "mode=" << oath::thinking_mode_to_string(mode)
              << " | estimated_vram_mb=" << tel.vram_used_mb
              << " | estimated_deltanet_mb=" << tel.deltanet_state_mb
              << " | cold_kv_payload_mb=" << tel.ram_kv_mb
              << " | avg_loop_depth_T=" << tel.avg_loop_depth_T
              << " | mtp_accept_rate=" << tel.mtp_accept_rate
              << " | prefill_tok_s=" << tel.prefill_tok_s
              << " | decode_tok_s=" << tel.decode_tok_s
              << std::endl;
}

int run_http_server(
    const oath::OathGGUFModel& model,
    const oath::PagedKVConfig& kv_cfg,
    oath::ThinkingMode default_mode,
    int mtp_draft_k,
    uint16_t port
) {
#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "WSAStartup failed\n";
        return 1;
    }
#endif
    socket_handle_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == INVALID_SOCK) {
        std::cerr << "Failed creating TCP socket\n";
        return 1;
    }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 16) != 0) {
        std::cerr << "Failed binding 127.0.0.1:" << port << "\n";
        close_sock(srv);
        return 1;
    }

    std::cout << "[oath-runtime] Listening on http://127.0.0.1:" << port
              << " (endpoints: GET /health, GET /v1/models, GET /v1/telemetry, POST /v1/chat/completions)\n";

    oath::RuntimeTelemetry last_tel{};
    for (;;) {
        socket_handle_t client = accept(srv, nullptr, nullptr);
        if (client == INVALID_SOCK) continue;

#if defined(_WIN32)
        const DWORD socket_timeout = 5000;
#else
        const timeval socket_timeout{5, 0};
#endif
        setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&socket_timeout), sizeof(socket_timeout));
        setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&socket_timeout), sizeof(socket_timeout));
        std::string req;
        const bool valid = read_http_request(client, req);
        std::string status = "200 OK";
        std::string resp_json;

        if (!valid) {
            status = "400 Bad Request";
            resp_json = "{\"error\":\"Malformed or oversized HTTP request\"}";
        } else if (req.starts_with("GET /health ")) {
            resp_json = "{\"status\":\"ok\",\"engine\":\"oath-runtime\",\"context_max\":"
                        + std::to_string(kv_cfg.max_context_tokens) + ",\"max_output_tokens\":131072,\"vocab_tokens\":"
                        + std::to_string(model.vocab_tokens().size()) + "}";
        } else if (req.starts_with("GET /v1/models ")) {
            resp_json = "{\"object\":\"list\",\"data\":[{\"id\":\"oath-1o\",\"owned_by\":\"octanon-labs\",\"modes\":[\"none\",\"low\",\"high\"]}]}";
        } else if (req.starts_with("GET /v1/telemetry ")) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3)
                << "{\"estimated_vram_mb\":" << last_tel.vram_used_mb
                << ",\"ram_kv_mb\":" << last_tel.ram_kv_mb
                << ",\"deltanet_state_mb\":" << last_tel.deltanet_state_mb
                << ",\"avg_loop_depth_T\":" << last_tel.avg_loop_depth_T
                << ",\"mtp_accept_rate\":" << last_tel.mtp_accept_rate
                << ",\"decode_tok_s\":" << last_tel.decode_tok_s << "}";
            resp_json = oss.str();
        } else if (req.starts_with("POST /v1/chat/completions ")) {
            const size_t body_pos = req.find("\r\n\r\n");
            const std::string body = (body_pos != std::string::npos) ? req.substr(body_pos + 4) : "";
            const std::string mode_str = extract_json_string_field(
                body, "thinking_mode", oath::thinking_mode_to_string(default_mode)
            );
            const oath::ThinkingMode req_mode = oath::parse_thinking_mode(mode_str);
            const uint32_t max_toks = std::min<uint32_t>(
                131072u, extract_json_uint_field(body, "max_tokens", 32u)
            );
            const std::string user_content = extract_json_string_field(body, "content", "hello");
            const std::string chatml_prompt =
                "<|im_start|>user\n" + user_content + "<|im_end|>\n<|im_start|>assistant\n";

            oath::TwoTierPagedKVCache512K session_kv(kv_cfg);
            oath::OathInferenceEngine engine(model, session_kv);
            const auto prompt_ids = model.encode_bpe(chatml_prompt, req_mode);
            if (uint64_t{prompt_ids.size()} + max_toks > kv_cfg.max_context_tokens) {
                status = "400 Bad Request";
                resp_json = "{\"error\":\"Prompt plus output budget exceeds the context limit\"}";
            } else {
            const auto out_ids = engine.generate(prompt_ids, max_toks, req_mode, mtp_draft_k, &last_tel, true);
            const std::string decoded_reply = model.decode_bpe(out_ids, /*skip_special=*/true);
            print_telemetry_banner(last_tel, req_mode);

            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3)
                << "{\"id\":\"chatcmpl-oath1o\",\"object\":\"chat.completion\",\"model\":\"oath-1o\","
                << "\"thinking_mode\":\"" << oath::thinking_mode_to_string(req_mode) << "\","
                << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                << json_escape(decoded_reply) << "\"},\"finish_reason\":\"" << engine.last_finish_reason() << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                << ",\"completion_tokens\":" << out_ids.size()
                << ",\"total_tokens\":" << (prompt_ids.size() + out_ids.size()) << "},"
                << "\"telemetry\":{\"estimated_vram_mb\":" << last_tel.vram_used_mb
                << ",\"ram_kv_mb\":" << last_tel.ram_kv_mb
                << ",\"avg_loop_depth_T\":" << last_tel.avg_loop_depth_T
                << ",\"mtp_accept_rate\":" << last_tel.mtp_accept_rate << "}}";
            resp_json = oss.str();
            }
        } else {
            status = "404 Not Found";
            resp_json = "{\"error\":\"not_found\"}";
        }

        std::ostringstream http;
        http << "HTTP/1.1 " << status << "\r\n"
             << "Content-Type: application/json\r\n"
             << "Content-Length: " << resp_json.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << resp_json;
        const std::string wire = http.str();
#if defined(MSG_NOSIGNAL)
        constexpr int send_flags = MSG_NOSIGNAL;
#else
        constexpr int send_flags = 0;
#endif
        for (size_t sent = 0; sent < wire.size();) {
            const int n = send(client, wire.data() + sent, static_cast<int>(std::min<size_t>(65536, wire.size() - sent)), send_flags);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
        close_sock(client);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string mode_str = "low";
    std::string prompt = "Verify ContractiveMHCLoop invariants.";
    std::string prompt_file;
    std::string needle_file;
    uint32_t benchmark_prompt_tokens = 0;
    std::string device_match = "Arc";
    uint32_t ctx_size = 524288;
    uint32_t hot_tokens = 32768;
    uint32_t max_tokens = 16;
    int mtp_draft = 2;
    uint16_t serve_port = 0;
    bool allow_igpu_fallback = false;
    bool disable_ram_paging = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : "";
        };
        if (arg == "--model") model_path = next_val();
        else if (arg == "--thinking") mode_str = next_val();
        else if (arg == "--prompt") prompt = next_val();
        else if (arg == "--prompt-file") prompt_file = next_val();
        else if (arg == "--needle-file") needle_file = next_val();
        else if (arg == "--benchmark-prompt-tokens") benchmark_prompt_tokens = static_cast<uint32_t>(std::strtoul(next_val().c_str(), nullptr, 10));
        else if (arg == "--device") device_match = next_val();
        else if (arg == "--ctx-size") ctx_size = static_cast<uint32_t>(std::strtoul(next_val().c_str(), nullptr, 10));
        else if (arg == "--hot-vram-tokens") hot_tokens = static_cast<uint32_t>(std::strtoul(next_val().c_str(), nullptr, 10));
        else if (arg == "--max-tokens") max_tokens = static_cast<uint32_t>(std::strtoul(next_val().c_str(), nullptr, 10));
        else if (arg == "--mtp-draft") mtp_draft = std::atoi(next_val().c_str());
        else if (arg == "--port") serve_port = static_cast<uint16_t>(std::atoi(next_val().c_str()));
        else if (arg == "--allow-igpu-fallback") allow_igpu_fallback = true;
        else if (arg == "--no-ram-paging") disable_ram_paging = true;
        else if (arg == "--help" || arg == "-h") {
            std::cout << "oath-runtime (Octanon Labs)\n"
                      << "  --model <path.oath>      Path to an oath_1o GGUF export\n"
                      << "  --thinking none|low|high Thinking mode (default: low)\n"
                      << "  --prompt-file <path>    Read a UTF-8 prompt from disk\n"
                      << "  --benchmark-prompt-tokens <N>  Repeat encoded code from --prompt-file up to N tokens\n"
                      << "  --needle-file <path>   Insert a needle into the prefix; use --prompt for the trailing question\n"
                      << "  --ctx-size <N>           Max context up to 524288 (default: 524288)\n"
                      << "  --hot-vram-tokens <N>    Pinned VRAM sliding window (default: 32768)\n"
                      << "  --max-tokens <N>         Max output tokens up to 131072\n"
                      << "  --mtp-draft <K>          MTP speculative draft tokens (default: 2)\n"
                      << "  --device <Match>         Vulkan GPU substring match (default: Arc)\n"
                      << "  --port <PORT>            Start OpenAI-compatible HTTP server\n";
            return 0;
        }
    }

    if (max_tokens > 131072u) {
        std::cerr << "[oath-runtime] Capping --max-tokens to specification limit 131072.\n";
        max_tokens = 131072u;
    }

    if (ctx_size == 0 || ctx_size > 524288u || (mode_str != "none" && mode_str != "low" && mode_str != "high")) {
        std::cerr << "Invalid context size or thinking mode.\n";
        return 1;
    }
    oath::VulkanComputeEngine vk_engine;
    if (vk_engine.initialize(device_match, allow_igpu_fallback)) {
        std::cout << "[oath-runtime backend] vulkan: " << vk_engine.report().selected_device_name << std::endl;
    } else if (!allow_igpu_fallback) {
        std::cerr << "[oath-runtime error] Required Vulkan device or compute pipelines are unavailable: "
                  << vk_engine.report().diagnostic_message << "\n";
        return 2;
    } else {
        std::cout << "[oath-runtime backend] CPU fallback" << std::endl;
    }

    // 2. Check 4 GB VRAM Paging Guardrail
    if (disable_ram_paging && ctx_size > 65536u) {
        std::cerr << "[oath-runtime WARNING] --no-ram-paging with ctx_size=" << ctx_size
                  << " exceeds 4.0 GB VRAM budget on Intel Arc A530M! Re-enabling 2-tier RAM paging.\n";
        disable_ram_paging = false;
    }

    if (model_path.empty()) {
        std::cerr << "Specify --model <path.oath> (or run `oath_runtime_tests` for unit verification).\n";
        return 1;
    }

    oath::OathGGUFModel model;
    std::string err;
    if (!model.load_from_file(model_path, &err)) {
        std::cerr << "[oath-runtime] Model load failed: " << err << "\n";
        return 1;
    }
    if (vk_engine.is_ready()) {
        model.attach_vulkan_engine(&vk_engine);
    }

    auto kv_cfg = build_kv_config_from_model(model, hot_tokens, std::min(ctx_size, model.hparams().context_length));
    if (disable_ram_paging) kv_cfg.page_size_tokens = 0;
    const oath::ThinkingMode mode = oath::parse_thinking_mode(mode_str);
    if (serve_port > 0) {
        return run_http_server(model, kv_cfg, mode, mtp_draft, serve_port);
    }

    oath::TwoTierPagedKVCache512K kv_cache(kv_cfg);
    oath::OathInferenceEngine engine(model, kv_cache);
    oath::RuntimeTelemetry tel{};
    try {
        auto read_prompt = [](const std::string& path) {
            std::ifstream input(path, std::ios::binary | std::ios::ate);
            if (!input || input.tellg() <= 0 || input.tellg() > 8 * 1024 * 1024) {
                throw std::runtime_error("Prompt file must contain 1 to 8 MiB or less: " + path);
            }
            std::string text(static_cast<size_t>(input.tellg()), '\0');
            input.seekg(0);
            if (!input.read(text.data(), static_cast<std::streamsize>(text.size()))) {
                throw std::runtime_error("Unable to read prompt file: " + path);
            }
            return text;
        };
        auto prompt_ids = model.encode_bpe(prompt_file.empty() || benchmark_prompt_tokens ? prompt : read_prompt(prompt_file), mode);
        if (benchmark_prompt_tokens) {
            if (prompt_file.empty() || needle_file.empty() || uint64_t{benchmark_prompt_tokens} + max_tokens > kv_cfg.max_context_tokens) {
                throw std::invalid_argument("Benchmark requires prompt and needle files and enough context for generation");
            }
            const auto code = model.encode_bpe(read_prompt(prompt_file));
            const auto needle = model.encode_bpe(read_prompt(needle_file));
            if (benchmark_prompt_tokens <= prompt_ids.size() + needle.size()) {
                throw std::invalid_argument("Benchmark prompt is shorter than its fixed inputs");
            }
            const auto filler_count = benchmark_prompt_tokens - prompt_ids.size() - needle.size();
            std::vector<uint32_t> padded{prompt_ids.front()};
            padded.reserve(benchmark_prompt_tokens);
            for (size_t i = 0; i < filler_count; ++i) {
                if (i == filler_count / 4) padded.insert(padded.end(), needle.begin(), needle.end());
                padded.push_back(code[i % code.size()]);
            }
            padded.insert(padded.end(), prompt_ids.begin() + 1, prompt_ids.end());
            prompt_ids = std::move(padded);
        }
        const auto out_ids = engine.generate(prompt_ids, max_tokens, mode, mtp_draft, &tel, true);
        const std::string decoded_text = model.decode_bpe(out_ids, /*skip_special=*/true);
        std::cout << "[oath-runtime usage] prompt_tokens=" << prompt_ids.size()
                  << " completion_tokens=" << out_ids.size() << " finish_reason=" << engine.last_finish_reason() << '\n';
        print_telemetry_banner(tel, mode);
        std::cout << "[oath-runtime decoded_output (" << out_ids.size() << " tokens)] "
                  << decoded_text << std::endl;
    } catch (const std::exception& error) {
        std::cerr << "[oath-runtime error] " << error.what() << '\n';
        return 1;
    }
    return 0;
}
