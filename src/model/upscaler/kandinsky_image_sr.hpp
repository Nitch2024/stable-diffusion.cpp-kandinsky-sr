#ifndef __SD_MODEL_UPSCALER_KANDINSKY_IMAGE_SR_HPP__
#define __SD_MODEL_UPSCALER_KANDINSKY_IMAGE_SR_HPP__

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_graph_cut.h"
#include "core/ggml_runner.h"
#include "core/tensor.hpp"
#include "core/util.h"
#include "model/common/ggml_block.hpp"
#include "model/common/rope.hpp"
#include "model_loader.h"

// Ported from kandinskylab/kandinsky-image-sr (MIT): the prompt-free one-step Kandinsky ImageSR 2.0 transformer
// (src/kandinsky_image_sr/baked_transformer.py, pipeline.py) built from the Diffusers Kandinsky 5 visual blocks.
// Text conditioning and timestep modulation are baked into per-timestep tables of the checkpoint.

namespace KandinskySR {
    constexpr int GRAPH_SIZE         = 16384;
    constexpr int LATENT_CHANNELS    = 16;
    constexpr int TILE_LATENT        = 128;  // baked_latent_size: the transformer only runs on 128x128 latent tiles
    constexpr float TILE_OVERLAP     = 0.25f;
    constexpr float FLUX_VAE_SCALE   = 0.3611f;
    constexpr float LAYER_NORM_EPS   = 1e-5f;
    constexpr float QK_NORM_EPS      = 1.1920929e-07f;  // nn.RMSNorm default: finfo(float32).eps
    constexpr float ROPE_MAX_PERIOD  = 10000.f;

    // Calibrated creativity levels 0..8 per upscale factor (pipeline.CREATIVITY_TIMESTEPS); level 4 is the default.
    static const float CREATIVITY_TIMESTEPS[3][9] = {
        {0.005f, 0.015f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f, 0.10f, 0.118f},   // x1
        {0.07f, 0.086f, 0.118f, 0.134f, 0.15f, 0.18f, 0.21f, 0.27f, 0.30f},      // x2
        {0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f, 0.278f, 0.312f, 0.346f, 0.38f}  // x4
    };

    static const float BAKED_TIMESTEPS[] = {0.005f, 0.01f, 0.015f, 0.02f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f,
                                            0.1f, 0.118f, 0.134f, 0.15f, 0.17f, 0.18f, 0.1885f, 0.207f, 0.21f,
                                            0.2255f, 0.244f, 0.27f, 0.278f, 0.3f, 0.312f, 0.346f, 0.38f};

    // Returns the flow timestep for an upscale factor (1, 2, 4) and creativity level (0..8), or -1.
    static float creativity_timestep(int upscale_factor, int creativity) {
        const int row = upscale_factor == 1 ? 0 : (upscale_factor == 2 ? 1 : (upscale_factor == 4 ? 2 : -1));
        if (row < 0 || creativity < 0 || creativity > 8)
            return -1.f;
        return CREATIVITY_TIMESTEPS[row][creativity];
    }

    struct Settings {
        float timestep = 0.244f;  // flow timestep in (0, 1); must be one of the baked timesteps
    };

    struct Config {
        int64_t model_dim  = 2560;
        int64_t ff_dim     = 10240;
        int64_t time_dim   = 512;
        int depth          = 50;
        int64_t head_dim   = 128;
        int num_timesteps  = 26;
        std::vector<int> axes_dims{32, 48, 48};
        bool valid = false;

        static Config detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix) {
            Config config;
            const std::string base = prefix.empty() ? "" : prefix + ".";
            auto find              = [&](const std::string& name) -> const TensorStorage* {
                auto iter = tensors.find(base + name);
                return iter == tensors.end() ? nullptr : &iter->second;
            };
            const auto* embed  = find("visual_embeddings.in_layer.bias");
            const auto* ff     = find("visual_transformer_blocks.0.feed_forward.in_layer.weight");
            const auto* time   = find("time_embed_table");
            const auto* q_norm = find("visual_transformer_blocks.0.self_attention.query_norm.weight");
            const auto* table  = find("visual_transformer_blocks.0.visual_modulation_table");
            if (!embed || !ff || !time || !q_norm || !table) {
                LOG_ERROR("kandinsky image sr: checkpoint is not a baked Kandinsky ImageSR transformer");
                return config;
            }
            config.model_dim     = embed->ne[0];
            config.ff_dim        = ff->ne[1];
            config.time_dim      = time->ne[0];
            config.num_timesteps = static_cast<int>(time->ne[1]);
            config.head_dim      = q_norm->ne[0];
            int depth = 0;
            while (find("visual_transformer_blocks." + std::to_string(depth) + ".self_attention.to_query.weight"))
                ++depth;
            config.depth = depth;
            if (config.num_timesteps != static_cast<int>(sizeof(BAKED_TIMESTEPS) / sizeof(float)) || config.head_dim != 128 ||
                config.model_dim % config.head_dim != 0 || table->ne[0] != 6 * config.model_dim) {
                LOG_ERROR("kandinsky image sr: unsupported checkpoint layout");
                return config;
            }
            config.valid = true;
            LOG_VERBOSE("kandinsky image sr: dim=%" PRId64 " ff=%" PRId64 " depth=%d heads=%" PRId64,
                        config.model_dim, config.ff_dim, config.depth, config.model_dim / config.head_dim);
            return config;
        }
    };

    // One row of a per-timestep table [width, rows] as F32 [width].
    static ggml_tensor* table_row(GGMLRunnerContext* ctx, ggml_tensor* table, int index) {
        auto view = ggml_view_1d(ctx->ggml_ctx, table, table->ne[0], static_cast<size_t>(index) * table->nb[1]);
        return ggml_cont(ctx->ggml_ctx, view);
    }

    class Attention : public GGMLBlock {
    protected:
        int64_t dim;
        int64_t head_dim;

    public:
        Attention(int64_t dim, int64_t head_dim) : dim(dim), head_dim(head_dim) {
            blocks["to_query"]   = std::make_shared<Linear>(dim, dim, true);
            blocks["to_key"]     = std::make_shared<Linear>(dim, dim, true);
            blocks["to_value"]   = std::make_shared<Linear>(dim, dim, true);
            blocks["query_norm"] = std::make_shared<RMSNorm>(head_dim, QK_NORM_EPS);
            blocks["key_norm"]   = std::make_shared<RMSNorm>(head_dim, QK_NORM_EPS);
            blocks["out_layer"]  = std::make_shared<Linear>(dim, dim, true);
        }

        // x: [dim, L, 1]; pe: [L, head_dim / 2, 2, 2]
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe) {
            auto c          = ctx->ggml_ctx;
            const int64_t L = x->ne[1], heads = dim / head_dim;
            auto project    = [&](const char* name) {
                auto y = std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, x);
                return ggml_reshape_4d(c, y, head_dim, heads, L, 1);  // [N, L, heads, head_dim]
            };
            auto q = std::dynamic_pointer_cast<RMSNorm>(blocks["query_norm"])->forward(ctx, project("to_query"));
            auto k = std::dynamic_pointer_cast<RMSNorm>(blocks["key_norm"])->forward(ctx, project("to_key"));
            auto v = project("to_value");
            auto h = Rope::attention(ctx, q, k, v, pe, nullptr);  // [N, L, dim]
            return std::dynamic_pointer_cast<Linear>(blocks["out_layer"])->forward(ctx, h);
        }
    };

    class Block : public GGMLBlock {
    protected:
        Config config;

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
            params["visual_modulation_table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6 * config.model_dim, config.num_timesteps);
            params["xattn_bias_table"]        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.model_dim, config.num_timesteps);
        }

    public:
        explicit Block(const Config& config) : config(config) {
            blocks["self_attention"]          = std::make_shared<Attention>(config.model_dim, config.head_dim);
            blocks["feed_forward.in_layer"]   = std::make_shared<Linear>(config.model_dim, config.ff_dim, false);
            blocks["feed_forward.out_layer"]  = std::make_shared<Linear>(config.ff_dim, config.model_dim, false);
        }

        // x: [dim, L, 1]
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, int timestep_index) {
            auto c          = ctx->ggml_ctx;
            const int64_t D = config.model_dim;
            auto modulation = table_row(ctx, params["visual_modulation_table"], timestep_index);
            auto chunk      = [&](int index) { return ggml_view_1d(c, modulation, D, static_cast<size_t>(index) * D * sizeof(float)); };
            auto modulate   = [&](ggml_tensor* h, int index) {
                h = ggml_norm(c, h, LAYER_NORM_EPS);
                h = ggml_mul(c, h, ggml_scale_bias(c, chunk(index + 1), 1.f, 1.f));
                return ggml_add(c, h, chunk(index));
            };
            // Table row: attention (shift, scale, gate), feed-forward (shift, scale, gate).
            auto attention = std::dynamic_pointer_cast<Attention>(blocks["self_attention"])->forward(ctx, modulate(x, 0), pe);
            x              = ggml_add(c, x, ggml_mul(c, attention, chunk(2)));
            x              = ggml_add(c, x, table_row(ctx, params["xattn_bias_table"], timestep_index));
            auto h         = std::dynamic_pointer_cast<Linear>(blocks["feed_forward.in_layer"])->forward(ctx, modulate(x, 3));
            h              = std::dynamic_pointer_cast<Linear>(blocks["feed_forward.out_layer"])->forward(ctx, ggml_gelu_erf(c, h));
            return ggml_add(c, x, ggml_mul(c, h, chunk(5)));
        }
    };

    class Transformer : public GGMLBlock {
    protected:
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
            params["time_embed_table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.time_dim, config.num_timesteps);
        }

    public:
        Config config;

        explicit Transformer(const Config& config) : config(config) {
            blocks["visual_embeddings.in_layer"] = std::make_shared<Linear>(4 * LATENT_CHANNELS, config.model_dim, true);
            for (int i = 0; i < config.depth; ++i)
                blocks["visual_transformer_blocks." + std::to_string(i)] = std::make_shared<Block>(config);
            blocks["out_layer.modulation.out_layer"] = std::make_shared<Linear>(config.time_dim, 2 * config.model_dim, true);
            blocks["out_layer.out_layer"]            = std::make_shared<Linear>(config.model_dim, 4 * LATENT_CHANNELS, true);
        }

        // patches: [64, L] with channel order (ph, pw, c); returns the velocity patches [64, L] with channel order
        // (c, ph, pw).
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* patches, ggml_tensor* pe, int timestep_index) {
            auto c          = ctx->ggml_ctx;
            const int64_t D = config.model_dim;
            auto x          = std::dynamic_pointer_cast<Linear>(blocks["visual_embeddings.in_layer"])->forward(ctx, patches);
            x               = ggml_reshape_3d(c, x, D, patches->ne[1], 1);
            for (int i = 0; i < config.depth; ++i) {
                auto block = std::dynamic_pointer_cast<Block>(blocks["visual_transformer_blocks." + std::to_string(i)]);
                x          = block->forward(ctx, x, pe, timestep_index);
                sd::ggml_graph_cut::mark_graph_cut(x, "kandinsky_image_sr.blocks." + std::to_string(i), "x");
            }
            auto time       = table_row(ctx, params["time_embed_table"], timestep_index);
            auto modulation = std::dynamic_pointer_cast<Linear>(blocks["out_layer.modulation.out_layer"])->forward(ctx, ggml_silu(c, time));
            auto shift      = ggml_view_1d(c, modulation, D, 0);
            auto scale      = ggml_view_1d(c, modulation, D, D * sizeof(float));
            x               = ggml_norm(c, x, LAYER_NORM_EPS);
            x               = ggml_add(c, ggml_mul(c, x, ggml_scale_bias(c, scale, 1.f, 1.f)), shift);
            x               = std::dynamic_pointer_cast<Linear>(blocks["out_layer.out_layer"])->forward(ctx, x);
            return ggml_reshape_2d(c, x, 4 * LATENT_CHANNELS, patches->ne[1]);
        }
    };

    struct KandinskyImageSRRunner : public GGMLRunner {
        Config config;
        std::unique_ptr<Transformer> model;
        std::string weight_prefix;

        KandinskyImageSRRunner(ggml_backend_t backend,
                               const String2TensorStorage& tensor_storage_map,
                               const std::string& prefix                           = "",
                               std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : GGMLRunner(backend, weight_manager),
              config(Config::detect_from_weights(tensor_storage_map, prefix)),
              weight_prefix(prefix) {
            if (!config.valid)
                return;
            model = std::make_unique<Transformer>(config);
            model->init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return "kandinsky_image_sr";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
            if (model)
                model->get_param_tensors(tensors, weight_prefix);
        }

        static int timestep_index(float timestep) {
            for (int i = 0; i < static_cast<int>(sizeof(BAKED_TIMESTEPS) / sizeof(float)); ++i)
                if (std::abs(BAKED_TIMESTEPS[i] - timestep) <= 1e-6f)
                    return i;
            return -1;
        }

        // RoPE rotations of a 64x64 token grid in Rope::attention's layout [L, head_dim / 2, 2, 2]; axes (t, h, w).
        sd::Tensor<float> rope_table(int64_t gh, int64_t gw) const {
            const int64_t half = config.head_dim / 2;
            sd::Tensor<float> pe({2, 2, half, gh * gw});
            std::vector<float> freqs;
            std::vector<int> axis_of;
            for (int axis = 0; axis < 3; ++axis) {
                const int n = config.axes_dims[axis] / 2;
                for (int k = 0; k < n; ++k) {
                    freqs.push_back(std::exp(-std::log(ROPE_MAX_PERIOD) * static_cast<float>(k) / static_cast<float>(n)));
                    axis_of.push_back(axis);
                }
            }
            for (int64_t y = 0; y < gh; ++y)
                for (int64_t x = 0; x < gw; ++x) {
                    float* p = pe.data() + (y * gw + x) * half * 4;
                    for (int64_t j = 0; j < half; ++j) {
                        const float position = axis_of[j] == 0 ? 0.f : static_cast<float>(axis_of[j] == 1 ? y : x);
                        const float angle    = position * freqs[j];
                        const float cs = std::cos(angle), sn = std::sin(angle);
                        p[j * 4 + 0] = cs;
                        p[j * 4 + 1] = -sn;
                        p[j * 4 + 2] = sn;
                        p[j * 4 + 3] = cs;
                    }
                }
            return pe;
        }

        // Boundary aware Hanning window of tiling.boundary_aware_window, on one axis.
        static std::vector<float> window(int64_t size, bool lead_edge, bool trail_edge) {
            std::vector<float> w(static_cast<size_t>(size));
            for (int64_t i = 0; i < size; ++i) {
                w[i] = 0.5f - 0.5f * std::cos(2.f * 3.14159265358979f * static_cast<float>(i) / static_cast<float>(size));
                if ((lead_edge && i < size / 2) || (trail_edge && i >= size / 2))
                    w[i] = 1.f;
            }
            return w;
        }

        static std::vector<int64_t> tile_positions(int64_t length, int64_t tile, int64_t stride) {
            std::vector<int64_t> positions;
            if (length <= tile)
                return {0};
            for (int64_t p = 0; p < length - tile; p += stride)
                positions.push_back(p);
            if (positions.back() + tile < length)
                positions.push_back(length - tile);
            return positions;
        }

        // latent: FLUX.1 VAE latent [W, H, 16] or [W, H, 16, 1] as vae_encode returns it (unscaled, mode); the
        // pipeline encodes the bicubic upscaled image, so the latent is already at the output size. Returns the
        // corrected latent in the same layout, ready for vae_decode.
        sd::Tensor<float> compute(const int n_threads, const sd::Tensor<float>& latent, const Settings& settings) {
            if (model == nullptr) {
                LOG_ERROR("Kandinsky ImageSR transformer is not loaded");
                return {};
            }
            const auto& s = latent.shape();
            if (latent.dim() < 3 || s[2] != LATENT_CHANNELS || (latent.dim() == 4 && s[3] != 1) || latent.dim() > 4) {
                LOG_ERROR("Kandinsky ImageSR expects a FLUX.1 VAE image latent [W, H, 16]");
                return {};
            }
            const int index = timestep_index(settings.timestep);
            if (index < 0) {
                LOG_ERROR("Kandinsky ImageSR: timestep %.4f is not baked into this model", settings.timestep);
                return {};
            }
            const float t    = settings.timestep;
            const int64_t w0 = s[0], h0 = s[1];
            // Replicate pad up to one tile, as pad_to_min_tile does for the image.
            const int64_t W = std::max<int64_t>(w0, TILE_LATENT), H = std::max<int64_t>(h0, TILE_LATENT);
            std::vector<float> lq(static_cast<size_t>(W * H * LATENT_CHANNELS));
            for (int64_t c = 0; c < LATENT_CHANNELS; ++c)
                for (int64_t y = 0; y < H; ++y)
                    for (int64_t x = 0; x < W; ++x)
                        lq[(c * H + y) * W + x] = FLUX_VAE_SCALE * latent.data()[(c * h0 + std::min(y, h0 - 1)) * w0 + std::min(x, w0 - 1)];

            const int64_t stride = std::max<int64_t>(1, static_cast<int64_t>(TILE_LATENT * (1.f - TILE_OVERLAP)));
            const auto xs = tile_positions(W, TILE_LATENT, stride), ys = tile_positions(H, TILE_LATENT, stride);
            if (xs.size() * ys.size() > 1)
                LOG_INFO("kandinsky image sr: %zu x %zu tiles of %d latent cells", xs.size(), ys.size(), TILE_LATENT);

            const int64_t gt = TILE_LATENT / 2, L = gt * gt;
            const auto pe    = rope_table(gt, gt);
            std::vector<float> velocity_sum(lq.size(), 0.f), weight_sum(static_cast<size_t>(W * H), 0.f);
            for (size_t row = 0; row < ys.size(); ++row)
                for (size_t col = 0; col < xs.size(); ++col) {
                    const int64_t ty = ys[row], tx = xs[col];
                    // Patches [64, L]: token (gy, gx), channel (ph * 2 + pw) * 16 + c.
                    sd::Tensor<float> patches({4 * LATENT_CHANNELS, L});
                    for (int64_t gy = 0; gy < gt; ++gy)
                        for (int64_t gx = 0; gx < gt; ++gx)
                            for (int64_t ph = 0; ph < 2; ++ph)
                                for (int64_t pw = 0; pw < 2; ++pw)
                                    for (int64_t c = 0; c < LATENT_CHANNELS; ++c)
                                        patches.data()[(gy * gt + gx) * 64 + (ph * 2 + pw) * LATENT_CHANNELS + c] =
                                            lq[(c * H + ty + 2 * gy + ph) * W + tx + 2 * gx + pw];
                    auto get_graph = [&]() -> ggml_cgraph* {
                        ggml_cgraph* gf = new_graph_custom(GRAPH_SIZE);
                        auto runner_ctx = get_context(gf);
                        auto out        = model->forward(&runner_ctx, make_input(patches), make_input(pe), index);
                        ggml_build_forward_expand(gf, out);
                        return gf;
                    };
                    auto out = GGMLRunner::compute(get_graph, n_threads, false, false);
                    if (!out.has_value() || out->empty()) {
                        runner_end();
                        LOG_ERROR("Kandinsky ImageSR transformer graph failed");
                        return {};
                    }
                    const auto wy = window(TILE_LATENT, row == 0, row + 1 == ys.size());
                    const auto wx = window(TILE_LATENT, col == 0, col + 1 == xs.size());
                    for (int64_t gy = 0; gy < gt; ++gy)
                        for (int64_t gx = 0; gx < gt; ++gx)
                            for (int64_t c = 0; c < LATENT_CHANNELS; ++c)
                                for (int64_t ph = 0; ph < 2; ++ph)
                                    for (int64_t pw = 0; pw < 2; ++pw) {
                                        const int64_t y = 2 * gy + ph, x = 2 * gx + pw;
                                        const float w   = wy[y] * wx[x];
                                        const float v   = out->data()[(gy * gt + gx) * 64 + c * 4 + ph * 2 + pw];
                                        velocity_sum[(c * H + ty + y) * W + tx + x] += w * v;
                                        if (c == 0)
                                            weight_sum[(ty + y) * W + tx + x] += w;
                                    }
                }
            runner_end();

            sd::Tensor<float> result(s);
            for (int64_t c = 0; c < LATENT_CHANNELS; ++c)
                for (int64_t y = 0; y < h0; ++y)
                    for (int64_t x = 0; x < w0; ++x) {
                        const int64_t i  = (c * H + y) * W + x;
                        const float v    = velocity_sum[i] / std::max(weight_sum[y * W + x], 1e-6f);
                        result.data()[(c * h0 + y) * w0 + x] = (lq[i] - t * v) / FLUX_VAE_SCALE;
                    }
            return result;
        }
    };
}  // namespace KandinskySR

#endif  // __SD_MODEL_UPSCALER_KANDINSKY_IMAGE_SR_HPP__
