#pragma once

#include <atomic>

namespace engine::runtime {

// Whether a request option may name a file on this machine, for the options
// that take one beside their inline form (such as ACE Music's score_file). A
// command line runs as its user and allows it; a server sets it off at start,
// because the path is then chosen by whoever reaches the port.
inline std::atomic<bool> & request_local_files_flag() {
    static std::atomic<bool> allowed{true};
    return allowed;
}

inline bool request_local_files_allowed() {
    return request_local_files_flag().load(std::memory_order_relaxed);
}

inline void set_request_local_files_allowed(bool allowed) {
    request_local_files_flag().store(allowed, std::memory_order_relaxed);
}

}  // namespace engine::runtime
