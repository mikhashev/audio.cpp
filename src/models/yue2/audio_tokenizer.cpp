// Audio to YuE2 semantic codes. Ported from yue2.cpp src/audio-tokenizer.h.
// Copyright (c) 2023-2026 The yue2.cpp authors. MIT License.
// MERT is the SheetSage2 encoder runtime, returning one layer's state.

#include "engine/models/yue2/audio_tokenizer.h"

#include "audio_tokenizer_windowing.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/models/sheetsage/runtime.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::yue2 {
namespace {

namespace modules = engine::modules;
using Clock = std::chrono::steady_clock;

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct GallocrDeleter {
    void operator()(ggml_gallocr_t gallocr) const noexcept {
        if (gallocr != nullptr) {
            ggml_gallocr_free(gallocr);
        }
    }
};

struct MertFrontend {
    sheetsage::SheetSage2DecoderConfig config;
    engine::audio::SparseMelFilterbank mel_filterbank;
    std::vector<float> mel_mean;
    std::vector<float> mel_std;
    std::vector<float> stft_window;
};

sheetsage::SheetSage2DecoderConfig parse_mert_config(const std::string & json) {
    namespace json_io = engine::io::json;
    const auto root = json_io::parse(json);
    sheetsage::SheetSage2DecoderConfig config;
    config.encoder_hidden_size = json_io::require_i64(root, "hidden_size");
    config.encoder_intermediate_size = json_io::require_i64(root, "intermediate_size");
    config.encoder_layers = json_io::require_i64(root, "num_hidden_layers");
    config.encoder_attention_heads = json_io::require_i64(root, "num_attention_heads");
    config.sampling_rate = json_io::require_i64(root, "sampling_rate");
    config.n_fft = json_io::require_i64(root, "n_fft");
    config.win_length = json_io::require_i64(root, "win_length");
    config.hop_length = json_io::require_i64(root, "hop_length");
    config.mel_bins = json_io::require_i64(root, "num_mel_bins");
    config.encoder_layer_norm_eps = json_io::optional_f32(root, "layer_norm_eps", config.encoder_layer_norm_eps);
    config.subsampling_layer_norm_eps =
        json_io::optional_f32(root, "subsampling_layer_norm_eps", config.subsampling_layer_norm_eps);
    config.rotary_embedding_base = json_io::optional_f32(root, "rotary_embedding_base", config.rotary_embedding_base);
    config.conformer_conv_kernel_size =
        json_io::optional_i64(root, "conv_depthwise_kernel_size", config.conformer_conv_kernel_size);
    // The SheetSage2 encoder builds this subsampling stack and no other.
    if (json_io::require_i64_array(root, "subsampling_channels") != std::vector<int64_t>{128, 512, 1024} ||
        json_io::require_i64_array(root, "subsampling_depths") != std::vector<int64_t>{3, 4, 5} ||
        config.encoder_hidden_size != 1024 || config.mel_bins != 128) {
        throw std::runtime_error("Yue2 audio tokenizer supports only the MERT-v2 subsampling stack 128/512/1024");
    }
    if (config.sampling_rate != Yue2AudioTokenizer::kSampleRate) {
        throw std::runtime_error("Yue2 audio tokenizer MERT must read 24 kHz audio");
    }
    return config;
}

engine::audio::AudioTensor mel_filterbank(const assets::TensorSource & source, int64_t n_fft, int64_t mel_bins) {
    const int64_t freq_bins = n_fft / 2 + 1;
    const auto values = source.require_f32("feature_extractor.mel_scale.fb", {freq_bins, mel_bins});
    engine::audio::AudioTensor filterbank;
    filterbank.shape = {mel_bins, freq_bins};
    filterbank.values.assign(static_cast<size_t>(mel_bins * freq_bins), 0.0F);
    for (int64_t f = 0; f < freq_bins; ++f) {
        for (int64_t m = 0; m < mel_bins; ++m) {
            filterbank.values[static_cast<size_t>(m * freq_bins + f)] = values[static_cast<size_t>(f * mel_bins + m)];
        }
    }
    return filterbank;
}

// The SheetSage2 frontend: centered reflect-padded STFT, power mel, dB, the
// last frame dropped, per-bin normalization. [mel_frames, mel_bins] time major.
std::vector<float> normalized_mel(
    const MertFrontend & frontend,
    const float * samples,
    int64_t count,
    int threads,
    int64_t & mel_frames_out) {
    const auto & config = frontend.config;
    if (count <= config.n_fft) {
        throw std::runtime_error("Yue2 audio tokenizer chunk is too short for the MERT frontend");
    }
    const std::vector<float> waveform(samples, samples + count);
    const engine::audio::STFTConfig stft_config{
        config.n_fft,
        config.hop_length,
        config.win_length,
        true,
        engine::audio::STFTPadMode::Reflect,
        engine::audio::STFTFamily::Default,
    };
    auto magnitude = engine::audio::STFT().compute_magnitude(
        waveform, frontend.stft_window, 1, count, stft_config, static_cast<size_t>(std::max(1, threads)));
    const int64_t freq_bins = config.n_fft / 2 + 1;
    const int64_t stft_frames = magnitude.shape.at(2);
    const int64_t mel_frames = stft_frames - 1;
    auto mel = engine::audio::MelFilterbank().compute_custom_sparse_from_magnitude(
        magnitude.values, 1, freq_bins, stft_frames, mel_frames, frontend.mel_filterbank);
    if (mel.shape.size() != 3 || mel.shape[1] != config.mel_bins || mel.shape[2] != mel_frames) {
        throw std::runtime_error("Yue2 audio tokenizer mel frontend produced an invalid shape");
    }
    std::vector<float> out(static_cast<size_t>(mel_frames * config.mel_bins));
    for (int64_t t = 0; t < mel_frames; ++t) {
        for (int64_t m = 0; m < config.mel_bins; ++m) {
            const float power = std::max(mel.values[static_cast<size_t>(m * mel.shape[2] + t)], 1.0e-10F);
            const float db = 10.0F * std::log10(power);
            const float stdv = std::max(frontend.mel_std[static_cast<size_t>(m)], 1.0e-5F);
            out[static_cast<size_t>(t * config.mel_bins + m)] = (db - frontend.mel_mean[static_cast<size_t>(m)]) / stdv;
        }
    }
    mel_frames_out = mel_frames;
    return out;
}

struct HeadLayerWeights {
    modules::NormWeights norm1;
    modules::LinearWeights in_proj;
    modules::LinearWeights out_proj;
    modules::NormWeights norm2;
    modules::LinearWeights linear1;
    modules::LinearWeights linear2;
};

struct HeadWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    modules::LinearWeights inp;
    core::TensorValue pos;
    std::vector<HeadLayerWeights> layers;
    modules::NormWeights norm;
    modules::LinearWeights head;
};

modules::LinearWeights load_linear(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & weight,
    const std::string & bias,
    int64_t out_features,
    int64_t in_features) {
    modules::LinearWeights out;
    out.weight = store.load_tensor(source, weight, assets::TensorStorageType::Native, {out_features, in_features});
    out.bias = store.load_f32_tensor(source, bias, {out_features});
    return out;
}

modules::NormWeights load_norm(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t hidden) {
    return {
        store.load_f32_tensor(source, prefix + ".weight", {hidden}),
        store.load_f32_tensor(source, prefix + ".bias", {hidden}),
    };
}

HeadWeights load_head_weights(
    const assets::TensorSource & source,
    const Yue2AudioTokenizerConfig & config,
    int64_t mert_hidden,
    ggml_backend_t backend,
    core::BackendType backend_type) {
    HeadWeights weights;
    weights.store = std::make_shared<core::BackendWeightStore>(
        backend, backend_type, "models.yue2.audio_tokenizer.weights", 4ull * 1024ull * 1024ull);
    const int64_t d = config.hidden_size;
    weights.inp = load_linear(*weights.store, source, "inp.weight", "inp.bias", d, mert_hidden);
    weights.pos = weights.store->load_f32_tensor(source, "pos", {config.window, d});
    for (int64_t i = 0; i < config.layers; ++i) {
        const std::string p = "enc.layers." + std::to_string(i);
        HeadLayerWeights layer;
        layer.norm1 = load_norm(*weights.store, source, p + ".norm1", d);
        layer.in_proj = load_linear(
            *weights.store, source, p + ".self_attn.in_proj_weight", p + ".self_attn.in_proj_bias", 3 * d, d);
        layer.out_proj = load_linear(
            *weights.store, source, p + ".self_attn.out_proj.weight", p + ".self_attn.out_proj.bias", d, d);
        layer.norm2 = load_norm(*weights.store, source, p + ".norm2", d);
        layer.linear1 = load_linear(
            *weights.store, source, p + ".linear1.weight", p + ".linear1.bias", config.intermediate_size, d);
        layer.linear2 = load_linear(
            *weights.store, source, p + ".linear2.weight", p + ".linear2.bias", d, config.intermediate_size);
        weights.layers.push_back(std::move(layer));
    }
    weights.norm = load_norm(*weights.store, source, "norm", d);
    weights.head = load_linear(*weights.store, source, "head.weight", "head.bias", config.vocab_size, d);
    weights.store->upload();
    return weights;
}

core::TensorValue split_heads(core::ModuleBuildContext & ctx, const core::TensorValue & input, int64_t heads, int64_t head_dim) {
    auto shaped = core::reshape_tensor(
        ctx,
        core::ensure_backend_addressable_layout(ctx, input),
        core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, head_dim}));
    return modules::TransposeModule({{0, 2, 1, 3}, shaped.shape.rank}).build(ctx, shaped);
}

// The pre-norm transformer head over one window of normalized MERT frames:
// the argmax code of every frame.
class HeadGraph {
public:
    HeadGraph(
        core::ExecutionContext & execution,
        const Yue2AudioTokenizerConfig & config,
        const HeadWeights & weights,
        int64_t mert_hidden)
        : backend_(execution.backend()),
          backend_type_(execution.backend_type()),
          threads_(std::max(1, execution.config().threads)),
          config_(config),
          weights_(weights),
          mert_hidden_(mert_hidden) {
        build();
    }

    ~HeadGraph() {
        if (backend_ != nullptr && graph_ != nullptr) {
            core::release_backend_graph_resources(backend_type_, backend_, graph_);
        }
    }

    HeadGraph(const HeadGraph &) = delete;
    HeadGraph & operator=(const HeadGraph &) = delete;

    std::vector<int32_t> run(const std::vector<float> & window) const {
        core::write_tensor_f32(input_, window);
        core::set_backend_threads(backend_, threads_);
        if (core::compute_backend_graph(backend_, graph_, nullptr, "models.yue2.audio_tokenizer.head") !=
            GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Yue2 audio tokenizer head graph compute failed");
        }
        return core::read_tensor_i32(picks_);
    }

private:
    void build() {
        constexpr size_t kNodes = 16384;
        ggml_init_params params{
            ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false), nullptr, true};
        ctx_.reset(ggml_init(params));
        if (ctx_ == nullptr) {
            throw std::runtime_error("Yue2 audio tokenizer ggml context initialization failed");
        }
        const int64_t d = config_.hidden_size;
        const int64_t w = config_.window;
        const int64_t head_dim = d / config_.attention_heads;
        core::ModuleBuildContext input_ctx{ctx_.get(), "models.yue2.audio_tokenizer.inputs", backend_type_};
        input_ = core::make_tensor(input_ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, w, mert_hidden_}));
        ggml_set_input(input_.tensor);

        core::ModuleBuildContext ctx{ctx_.get(), "models.yue2.audio_tokenizer", backend_type_};
        auto x = modules::LinearModule({mert_hidden_, d, true}).build(ctx, input_, weights_.inp);
        x = core::wrap_tensor(ggml_add(ctx.ggml, x.tensor, weights_.pos.tensor), x.shape, GGML_TYPE_F32);
        const modules::ScaledDotProductAttentionModule attention({
            head_dim,
            modules::ScaledDotProductAttentionLowering::Explicit,
            GGML_PREC_F32,
            modules::AttentionCausality::NonCausal,
        });
        for (const auto & layer : weights_.layers) {
            auto h = modules::LayerNormModule({d, config_.layer_norm_eps, true, true}).build(ctx, x, layer.norm1);
            auto qkv = modules::LinearModule({d, 3 * d, true}).build(ctx, h, layer.in_proj);
            auto q = split_heads(ctx, modules::SliceModule({2, 0, d}).build(ctx, qkv), config_.attention_heads, head_dim);
            auto k = split_heads(ctx, modules::SliceModule({2, d, d}).build(ctx, qkv), config_.attention_heads, head_dim);
            auto v = split_heads(ctx, modules::SliceModule({2, 2 * d, d}).build(ctx, qkv), config_.attention_heads, head_dim);
            auto context = attention.build(ctx, q, k, v);
            context = core::reshape_tensor(
                ctx, core::ensure_backend_addressable_layout(ctx, context), core::TensorShape::from_dims({1, w, d}));
            auto attended = modules::LinearModule({d, d, true}).build(ctx, context, layer.out_proj);
            x = modules::ResidualAddModule().build(ctx, attended, x);
            h = modules::LayerNormModule({d, config_.layer_norm_eps, true, true}).build(ctx, x, layer.norm2);
            h = modules::LinearModule({d, config_.intermediate_size, true}).build(ctx, h, layer.linear1);
            h = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, h);
            h = modules::LinearModule({config_.intermediate_size, d, true}).build(ctx, h, layer.linear2);
            x = modules::ResidualAddModule().build(ctx, h, x);
        }
        x = modules::LayerNormModule({d, config_.layer_norm_eps, true, true}).build(ctx, x, weights_.norm);
        auto logits = modules::LinearModule({d, config_.vocab_size, true}).build(ctx, x, weights_.head);
        logits = core::ensure_backend_addressable_layout(ctx, logits);
        picks_ = ggml_argmax(ctx.ggml, ggml_reshape_2d(ctx.ggml, logits.tensor, config_.vocab_size, w));
        ggml_set_output(picks_);
        graph_ = ggml_new_graph_custom(ctx_.get(), kNodes, false);
        ggml_build_forward_expand(graph_, picks_);
        gallocr_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)));
        if (gallocr_ == nullptr || !ggml_gallocr_reserve(gallocr_.get(), graph_) ||
            !ggml_gallocr_alloc_graph(gallocr_.get(), graph_)) {
            throw std::runtime_error("Yue2 audio tokenizer head buffer allocation failed");
        }
    }

    ggml_backend_t backend_ = nullptr;
    core::BackendType backend_type_ = core::BackendType::Cpu;
    int threads_ = 1;
    Yue2AudioTokenizerConfig config_;
    const HeadWeights & weights_;
    int64_t mert_hidden_ = 0;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    core::TensorValue input_;
    ggml_tensor * picks_ = nullptr;
    ggml_cgraph * graph_ = nullptr;
    std::unique_ptr<ggml_gallocr, GallocrDeleter> gallocr_;
};

}  // namespace

Yue2AudioTokenizerConfig parse_yue2_audio_tokenizer_config(const std::string & json) {
    namespace json_io = engine::io::json;
    const auto root = json_io::parse(json);
    Yue2AudioTokenizerConfig config;
    config.base_model = json_io::optional_string(root, "base_model_name_or_path", "");
    config.mert_layer = json_io::require_i64(root, "mert_layer");
    config.chunk_seconds = json_io::require_i64(root, "chunk_seconds");
    config.frame_rate = json_io::require_i64(root, "frame_rate");
    config.window = json_io::require_i64(root, "window");
    config.hidden_size = json_io::require_i64(root, "hidden_size");
    config.layers = json_io::require_i64(root, "num_hidden_layers");
    config.attention_heads = json_io::require_i64(root, "num_attention_heads");
    config.intermediate_size = json_io::require_i64(root, "intermediate_size");
    config.vocab_size = json_io::require_i64(root, "vocab_size");
    config.layer_norm_eps = json_io::optional_f32(root, "layer_norm_eps", config.layer_norm_eps);
    config.instance_norm_eps = json_io::optional_f32(root, "instance_norm_eps", config.instance_norm_eps);
    if (config.mert_layer < 0 || config.chunk_seconds < 1 || config.frame_rate < 1 || config.window < 4 ||
        config.hidden_size < 1 || config.layers < 1 || config.attention_heads < 1 ||
        config.hidden_size % config.attention_heads != 0 || config.intermediate_size < 1 || config.vocab_size < 1) {
        throw std::runtime_error("Yue2 audio tokenizer config is invalid");
    }
    return config;
}

std::filesystem::path yue2_audio_tokenizer_mert_beside(
    const std::filesystem::path & head_gguf,
    const std::string & base_model) {
    const std::string name = head_gguf.filename().string();
    const auto dash = name.find_last_of('-');
    if (dash == std::string::npos || base_model.empty()) {
        throw std::runtime_error("Yue2 audio tokenizer cannot name the MERT GGUF beside " + head_gguf.string() +
                                 "; set yue2.mert_gguf");
    }
    const auto slash = base_model.find_last_of('/');
    const std::string repository = slash == std::string::npos ? base_model : base_model.substr(slash + 1);
    return head_gguf.parent_path() / (repository + name.substr(dash));
}

std::vector<float> load_yue2_audio_tokenizer_input(const std::filesystem::path & wav) {
    // The reader's own errors may name the file; a server caller learns only the option.
    engine::audio::WavData data;
    try {
        data = engine::audio::read_wav_f32(wav);
    } catch (const std::exception &) {
        throw std::runtime_error("Yue2 semantic_prefix_audio is not a readable WAV file");
    }
    if (data.channels < 1 || data.sample_rate <= 0 || data.samples.empty()) {
        throw std::runtime_error("Yue2 semantic_prefix_audio holds no audio");
    }
    auto mono = engine::audio::mixdown_interleaved_to_mono_average(data.samples, data.channels);
    if (data.sample_rate != Yue2AudioTokenizer::kSampleRate) {
        mono = engine::audio::resample_mono_torchaudio_sinc_hann(mono, data.sample_rate, Yue2AudioTokenizer::kSampleRate);
    }
    detail::require_audio_tokenizer_samples(static_cast<int64_t>(mono.size()), Yue2AudioTokenizer::kSampleRate);
    return mono;
}

struct Yue2AudioTokenizer::Impl {
    Impl(const std::filesystem::path & head_gguf, const std::filesystem::path & mert_gguf, core::ExecutionContext & execution)
        : execution(&execution) {
        config = parse_yue2_audio_tokenizer_config(
            assets::GgufMetadata(head_gguf).require_string("yue2-tokenizer.config_json"));
        frontend.config = parse_mert_config(assets::GgufMetadata(mert_gguf).require_string("mert2.config_json"));
        if (config.mert_layer >= frontend.config.encoder_layers) {
            throw std::runtime_error("Yue2 audio tokenizer reads a MERT layer the encoder does not have");
        }
        auto mert_source = assets::open_tensor_source(mert_gguf);
        frontend.mel_mean = mert_source->require_f32("feature_extractor.mel_mean", {frontend.config.mel_bins});
        frontend.mel_std = mert_source->require_f32("feature_extractor.mel_std", {frontend.config.mel_bins});
        frontend.stft_window =
            mert_source->require_f32("feature_extractor.spectrogram.window", {frontend.config.win_length});
        frontend.mel_filterbank = engine::audio::MelFilterbank().prepare_sparse(
            mel_filterbank(*mert_source, frontend.config.n_fft, frontend.config.mel_bins));
        sheetsage::SheetSage2DecoderRuntimeOptions mert_options;
        mert_options.encoder_output_layer = config.mert_layer;
        mert = std::make_unique<sheetsage::Mert2EncoderRuntime>(
            std::move(mert_source), execution, frontend.config, mert_options);
        const auto head_source = assets::open_tensor_source(head_gguf);
        head_weights = load_head_weights(
            *head_source, config, frontend.config.encoder_hidden_size, execution.backend(), execution.backend_type());
    }

    // The MERT state of every chunk, time major [frames, hidden].
    std::vector<float> mert_frames(const std::vector<float> & audio) {
        const int threads = std::max(1, execution->config().threads);
        // The chunk graphs are released however the loop ends.
        struct ReleaseGraphs {
            sheetsage::Mert2EncoderRuntime & runtime;
            ~ReleaseGraphs() {
                try {
                    runtime.release_runtime_graphs();
                } catch (...) {
                }
            }
        } release{*mert};
        std::vector<float> frames;
        const auto chunks = detail::audio_tokenizer_chunks(
            static_cast<int64_t>(audio.size()), config.chunk_seconds * Yue2AudioTokenizer::kSampleRate,
            Yue2AudioTokenizer::kSampleRate);
        for (const auto & [begin, length] : chunks) {
            int64_t mel_frames = 0;
            const auto mel = normalized_mel(frontend, audio.data() + begin, length, threads, mel_frames);
            const auto state = mert->encode_mel(mel, mel_frames);
            frames.insert(frames.end(), state.begin(), state.end());
        }
        return frames;
    }

    core::ExecutionContext * execution = nullptr;
    Yue2AudioTokenizerConfig config;
    MertFrontend frontend;
    std::unique_ptr<sheetsage::Mert2EncoderRuntime> mert;
    HeadWeights head_weights;
};

Yue2AudioTokenizer::Yue2AudioTokenizer(
    const std::filesystem::path & head_gguf,
    const std::filesystem::path & mert_gguf,
    core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(head_gguf, mert_gguf, execution)) {}

Yue2AudioTokenizer::~Yue2AudioTokenizer() = default;

const Yue2AudioTokenizerConfig & Yue2AudioTokenizer::config() const noexcept {
    return impl_->config;
}

std::vector<int32_t> Yue2AudioTokenizer::tokenize(const std::vector<float> & audio) {
    const auto & config = impl_->config;
    detail::require_audio_tokenizer_samples(static_cast<int64_t>(audio.size()), Yue2AudioTokenizer::kSampleRate);
    const int64_t channels = impl_->frontend.config.encoder_hidden_size;
    const auto mert_start = Clock::now();
    const auto frames = impl_->mert_frames(audio);
    const int64_t frames_in = static_cast<int64_t>(frames.size()) / channels;
    const int64_t frames_out = detail::audio_tokenizer_frames(
        static_cast<int64_t>(audio.size()), config.frame_rate, Yue2AudioTokenizer::kSampleRate);
    if (frames_in < 1 || frames_out < 1) {
        throw std::runtime_error("Yue2 semantic_prefix_audio is shorter than one second");
    }
    engine::debug::timing_log_scalar("yue2.audio_tokenizer.mert_ms", engine::debug::elapsed_ms(mert_start, Clock::now()));

    const auto head_start = Clock::now();
    auto features = detail::resample_frames_linear(frames, frames_in, channels, frames_out);
    detail::normalize_channels(features, frames_out, channels, config.instance_norm_eps);
    std::vector<int32_t> codes(static_cast<size_t>(frames_out), 0);
    HeadGraph head(*impl_->execution, config, impl_->head_weights, channels);
    std::vector<float> window(static_cast<size_t>(config.window * channels));
    for (const auto & w : detail::audio_tokenizer_windows(frames_out, config.window)) {
        std::fill(window.begin(), window.end(), 0.0F);
        std::copy(
            features.begin() + static_cast<std::ptrdiff_t>(w.start * channels),
            features.begin() + static_cast<std::ptrdiff_t>((w.start + w.frames) * channels),
            window.begin());
        const auto picks = head.run(window);
        for (int64_t t = w.keep_begin; t < w.keep_end; ++t) {
            codes[static_cast<size_t>(t)] = picks[static_cast<size_t>(t - w.start)];
        }
    }
    engine::debug::timing_log_scalar("yue2.audio_tokenizer.head_ms", engine::debug::elapsed_ms(head_start, Clock::now()));
    engine::debug::timing_log_scalar("yue2.audio_tokenizer.frames", frames_out);
    return codes;
}

}  // namespace engine::models::yue2
