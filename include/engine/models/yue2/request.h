#pragma once

#include "engine/framework/runtime/session.h"
#include "engine/models/yue2/types.h"

namespace engine::models::yue2 {

Yue2Request parse_yue2_request(const runtime::TaskRequest & request, const Yue2GenerationConfig & defaults);
// Throws when the semantic prefix is longer than semantic_max_tokens.
void check_yue2_semantic_prefix(const Yue2Request & request);
Yue2Request parse_yue2_preparation_request(
    const runtime::SessionPreparationRequest & request,
    const Yue2GenerationConfig & defaults);

}  // namespace engine::models::yue2
