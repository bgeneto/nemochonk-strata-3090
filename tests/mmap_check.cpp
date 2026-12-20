#include "nc_safetensors.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using strata::nemochonk::SafetensorsDir;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: mmap_check CHECKPOINT_DIRECTORY\n");
        return 2;
    }
    SafetensorsDir checkpoint;
    std::string error;
    if (!checkpoint.open(argv[1], error) || !checkpoint.map_shards(error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }

    std::vector<std::string> names;
    for (const auto& [name, tensor] : checkpoint.tensors) {
        if (name.find(".experts.") != std::string::npos && name.ends_with(".w1.weight")) {
            names.push_back(name);
        }
    }
    std::sort(names.begin(), names.end());
    std::vector<bool> checked(checkpoint.shard_paths.size());
    int expert_count = 0;
    for (const auto& name : names) {
        const auto* tensor = checkpoint.find(name);
        if (checked.at(tensor->shard_idx)) continue;
        const auto prefix = name.substr(0, name.size() - std::string(".w1.weight").size());
        for (const char* suffix : {".w1.weight", ".w1.weight_scale", ".w2.weight", ".w2.weight_scale"}) {
            const auto key = prefix + suffix;
            const auto* location = checkpoint.find(key);
            if (!location) {
                std::fprintf(stderr, "Missing tensor %s\n", key.c_str());
                return 1;
            }
            std::vector<uint8_t> reference(location->nbytes);
            const auto* mapped = checkpoint.mapped_tensor(key, reference.size(), error);
            if (!mapped || !checkpoint.read_named_raw(key, reference.data(), reference.size(), error) ||
                !std::equal(reference.begin(), reference.end(), mapped)) {
                std::fprintf(stderr, "Mapped tensor differs from checkpoint read: %s (%s)\n", key.c_str(), error.c_str());
                return 1;
            }
        }
        checked[tensor->shard_idx] = true;
        ++expert_count;
        std::printf("Identical MXFP4 payloads and scales for %s\n", prefix.c_str());
    }
    if (!expert_count || checkpoint.mapped_tensor("missing-tensor", 1, error)) return 1;
    std::printf("Mapped %zu official shards and checked %d expert groups\n", checkpoint.shard_paths.size(), expert_count);
    return 0;
}
