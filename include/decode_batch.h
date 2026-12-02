#pragma once

#include <cstdint>
#include <vector>

#include "ggml.h"

namespace nano_llm_infer {

struct DecodeBatchInputData {
    std::vector<int32_t> positions;
    std::vector<int32_t> kv_write_rows;
    std::vector<int32_t> kv_read_rows;
    std::vector<ggml_fp16_t> attention_mask;
    int attention_length = 0;
};

int decode_attention_bucket_length(int required_length, int context_capacity, int bucket_tokens);

// Zero padding requests the exact required length; a nonzero length must cover
// every sequence without exceeding KV capacity. Positions and writes stay exact.
DecodeBatchInputData make_decode_batch_input_data(
    const std::vector<int>& positions,
    const std::vector<int>& kv_slots,
    int n_kv_heads,
    int kv_capacity,
    int kv_slot_capacity,
    int padded_attention_length = 0);

}  // namespace nano_llm_infer
