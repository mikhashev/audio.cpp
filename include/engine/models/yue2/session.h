#pragma once

#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/models/yue2/assets.h"
#include "engine/models/yue2/audio_tokenizer.h"
#include "engine/models/yue2/pipeline.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::yue2 {

class Yue2Session final
    : public runtime::RuntimeSessionBase
    , public runtime::IOfflineVoiceTaskSession {
public:
    Yue2Session(
        runtime::TaskSpec task,
        runtime::SessionOptions options,
        std::shared_ptr<const Yue2Assets> assets);
    ~Yue2Session() override;

    std::string family() const override;
    runtime::VoiceTaskKind task_kind() const override;
    runtime::RunMode run_mode() const override;
    void prepare(const runtime::SessionPreparationRequest & request) override;
    runtime::TaskResult run(const runtime::TaskRequest & request) override;

private:
    std::vector<int32_t> tokenize_audio(const std::string & path);

    runtime::TaskSpec task_;
    std::shared_ptr<const Yue2Assets> assets_;
    std::unique_ptr<Yue2PipelineRuntime> pipeline_;
    std::filesystem::path audio_tokenizer_gguf_;
    std::filesystem::path mert_gguf_;
    std::unique_ptr<Yue2AudioTokenizer> audio_tokenizer_;
    bool mem_saver_ = true;
};

std::shared_ptr<runtime::IVoiceModelLoader> make_yue2_loader();

}  // namespace engine::models::yue2
