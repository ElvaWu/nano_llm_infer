#include "decode_batch.h"

#include <cmath>
#include <limits>
#include <vector>

#include "test_util.h"

using namespace nano_llm_infer;

namespace {

void test_exact_attention_length() {
    const DecodeBatchInputData data =
        make_decode_batch_input_data({32}, {0}, 1, 128, 1);
    EXPECT_EQ(data.attention_length, 33);
    EXPECT_EQ(data.kv_read_rows.size(), static_cast<size_t>(33));
    EXPECT_EQ(data.attention_mask.size(), static_cast<size_t>(33));
}

void test_sparse_kv_rows_and_mask() {
    const DecodeBatchInputData data = make_decode_batch_input_data(
        std::vector<int>{1, 3},
        std::vector<int>{2, 0},
        2,
        8,
        3);

    EXPECT_EQ(data.attention_length, 4);
    EXPECT_EQ(data.positions.size(), static_cast<size_t>(2));
    EXPECT_EQ(data.positions[0], 1);
    EXPECT_EQ(data.positions[1], 3);
    EXPECT_EQ(data.kv_write_rows, (std::vector<int32_t>{34, 35, 6, 7}));
    EXPECT_EQ(
        data.kv_read_rows,
        (std::vector<int32_t>{32, 34, 32, 32, 33, 35, 33, 33, 0, 2, 4, 6, 1, 3, 5, 7}));
    EXPECT_EQ(data.attention_mask.size(), static_cast<size_t>(8));
    EXPECT_TRUE(!std::isinf(ggml_fp16_to_fp32(data.attention_mask[0])));
    EXPECT_TRUE(!std::isinf(ggml_fp16_to_fp32(data.attention_mask[1])));
    EXPECT_TRUE(std::isinf(ggml_fp16_to_fp32(data.attention_mask[2])));
    EXPECT_TRUE(!std::isinf(ggml_fp16_to_fp32(data.attention_mask[7])));
}

void test_capacity_validation() {
    EXPECT_THROW(make_decode_batch_input_data({8}, {0}, 1, 8, 1));
    EXPECT_THROW(make_decode_batch_input_data({7}, {1}, 1, 8, 1));
    EXPECT_THROW(make_decode_batch_input_data({0}, {0}, 0, 8, 1));
    EXPECT_THROW(make_decode_batch_input_data({}, {}, 1, 8, 1));
    EXPECT_THROW(make_decode_batch_input_data({0}, {}, 1, 8, 1));
    EXPECT_THROW(make_decode_batch_input_data({7}, {0}, 1, 128, 1, 7));
    EXPECT_THROW(make_decode_batch_input_data({7}, {0}, 1, 128, 1, 129));
    EXPECT_THROW(make_decode_batch_input_data({7}, {0}, 1, 128, 1, -1));
    EXPECT_THROW(make_decode_batch_input_data({0}, {1}, 2, std::numeric_limits<int>::max(), 2));
}

void test_attention_buckets() {
    EXPECT_EQ(decode_attention_bucket_length(1, 256, 64), 64);
    EXPECT_EQ(decode_attention_bucket_length(63, 256, 64), 64);
    EXPECT_EQ(decode_attention_bucket_length(64, 256, 64), 64);
    EXPECT_EQ(decode_attention_bucket_length(65, 256, 64), 128);
    EXPECT_EQ(decode_attention_bucket_length(129, 150, 64), 150);
    EXPECT_EQ(decode_attention_bucket_length(150, 150, 64), 150);
    EXPECT_EQ(decode_attention_bucket_length(1, 17, 64), 17);
    EXPECT_EQ(decode_attention_bucket_length(
        std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 64),
        std::numeric_limits<int>::max());
    EXPECT_EQ(decode_attention_bucket_length(2, 128, std::numeric_limits<int>::max()), 128);
    EXPECT_THROW(decode_attention_bucket_length(0, 128, 64));
    EXPECT_THROW(decode_attention_bucket_length(129, 128, 64));
    EXPECT_THROW(decode_attention_bucket_length(1, 128, 0));
}

void test_padded_mixed_lengths() {
    const std::vector<int> positions{1, 64, 128};
    const std::vector<int> slots{2, 0, 1};
    const DecodeBatchInputData data = make_decode_batch_input_data(positions, slots, 2, 150, 3, 150);
    EXPECT_EQ(data.attention_length, 150);
    EXPECT_EQ(data.positions, (std::vector<int32_t>{1, 64, 128}));
    EXPECT_EQ(data.kv_write_rows, (std::vector<int32_t>{602, 603, 128, 129, 556, 557}));
    EXPECT_EQ(data.kv_read_rows.size(), static_cast<size_t>(900));
    EXPECT_EQ(data.attention_mask.size(), static_cast<size_t>(450));
    for (size_t batch = 0; batch < positions.size(); ++batch) {
        for (int attention_pos = 0; attention_pos < 150; ++attention_pos) {
            const float mask = ggml_fp16_to_fp32(data.attention_mask[batch * 150 + attention_pos]);
            EXPECT_EQ(mask, attention_pos <= positions[batch] ? 0.0f : -INFINITY);
            for (int head = 0; head < 2; ++head) {
                const int row = data.kv_read_rows[(batch * 2 + head) * 150 + attention_pos];
                const int readable_pos = attention_pos <= positions[batch] ? attention_pos : 0;
                EXPECT_EQ(row, (slots[batch] * 150 + readable_pos) * 2 + head);
                EXPECT_TRUE(row >= slots[batch] * 300 && row < (slots[batch] + 1) * 300);
            }
        }
    }
}

}  // namespace

int main() {
    test_exact_attention_length();
    test_sparse_kv_rows_and_mask();
    test_capacity_validation();
    test_attention_buckets();
    test_padded_mixed_lengths();
    return test_util::finalize();
}
