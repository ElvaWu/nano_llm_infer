#include "generation.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <utility>

#include "decode_batch.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "graph_inputs.h"

#if defined(NANO_LLM_ENABLE_CUDA)
#include "ggml-cuda.h"
#endif

namespace nano_llm_infer {

namespace {

// Graph size for a single-request prefill or decode graph.
constexpr size_t kRuntimeGraphSize = GGML_DEFAULT_GRAPH_SIZE * 4;
// Maximum prefill batch size supported by the scheduler hash set.
// The scheduler is created with this multiplier so batched prefill graphs
// (which scale linearly with batch size) never exceed the hash set capacity.
constexpr size_t kMaxPrefillBatch = 16;
// Scheduler hash set must cover the largest graph we will ever submit.
constexpr size_t kSchedGraphSize = kRuntimeGraphSize * kMaxPrefillBatch;
// This tensor is intentionally kept on host for quantized GGUF models where
// CUDA GET_ROWS does not support the embedding type, for example Q4_K.
constexpr const char* kTokenEmbeddingName = "token_embd.weight";

ggml_tensor* embedding_lookup(
    ggml_context* compute_ctx,
    const Model& model,
    const std::vector<int>& tokens) {
    const int64_t n_tokens = static_cast<int64_t>(tokens.size());
    ggml_tensor* token_tensor = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_I32, n_tokens);
    std::vector<int32_t> data(static_cast<size_t>(n_tokens));
    for (int64_t i = 0; i < n_tokens; ++i) {
        data[static_cast<size_t>(i)] = tokens[static_cast<size_t>(i)];
    }
    set_graph_input_data(token_tensor, data.data(), data.size() * sizeof(int32_t));
    ggml_tensor* token_embeddings = get_tensor_by_name(model, kTokenEmbeddingName);
    // kTokenEmbeddingName is intentionally kept on the CPU/mmap buffer (not
    // uploaded to the CUDA backend in move_model_weights_to_backend). ggml_get_rows
    // runs on CPU; the scheduler transfers the result to the active backend.
    // Do not move this tensor to the GPU backend.
    return ggml_get_rows(compute_ctx, token_embeddings, token_tensor);
}

int effective_max_tokens(const RuntimeConfig& config, const GenerationRequest& request) {
    if (request.options.max_tokens > 0) {
        return std::min(request.options.max_tokens, config.limits.default_max_new_tokens);
    }
    return config.limits.default_max_new_tokens;
}

size_t kv_slot_stride_bytes(const KVCache& kv) {
    return static_cast<size_t>(kv.head_dim) * kv.n_kv_heads * kv.max_seq_len * sizeof(float);
}

ggml_context* create_no_alloc_context(size_t mem_size) {
    const ggml_init_params params = {
        /* mem_size   */ mem_size,
        /* mem_buffer */ nullptr,
        /* no_alloc   */ true,
    };
    return ggml_init(params);
}

void free_model(Model& model) {
    if (model.weights_buffer != nullptr) {
        ggml_backend_buffer_free(model.weights_buffer);
        model.weights_buffer = nullptr;
    }
    if (model.ctx != nullptr) {
        ggml_free(model.ctx);
        model.ctx = nullptr;
    }
    if (model.mmap_ptr != nullptr) {
        munmap(model.mmap_ptr, model.mmap_size);
        model.mmap_ptr = nullptr;
        model.mmap_size = 0;
    }
    model.tensors.clear();
    model.infos.clear();
}

void move_model_weights_to_backend(Model& model, ggml_backend_buffer_type_t buffer_type) {
    if (model.ctx == nullptr || buffer_type == nullptr || model.weights_buffer != nullptr) {
        return;
    }

    std::vector<std::pair<ggml_tensor*, const void*>> sources;
    sources.reserve(model.tensors.size());
    for (const TensorInfo& info : model.infos) {
        ggml_tensor* tensor = get_tensor_by_name(model, info.name);
        if (tensor == nullptr || tensor->data == nullptr) {
            throw std::runtime_error("model tensor missing data before backend allocation: " + info.name);
        }
        // CPU embedding lookup would otherwise pull the whole quantized table
        // back from CUDA on every prefill/decode step.
        if (info.name == kTokenEmbeddingName) {
            continue;
        }
        sources.push_back({tensor, tensor->data});
        // ggml_backend_alloc_ctx_tensors_from_buft only allocates tensors with
        // data == nullptr, so we must null out the pointer before calling it.
        // The original pointer is saved in sources for upload and for restoring
        // on allocation failure.
        tensor->data = nullptr;
    }

    model.weights_buffer = ggml_backend_alloc_ctx_tensors_from_buft(model.ctx, buffer_type);
    if (model.weights_buffer == nullptr) {
        // Restore data pointers so the model remains usable on CPU.
        for (const auto& source : sources) {
            source.first->data = const_cast<void*>(source.second);
        }
        throw std::runtime_error("failed to allocate model weights backend buffer");
    }
    ggml_backend_buffer_set_usage(model.weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (const auto& source : sources) {
        ggml_backend_tensor_set(source.first, source.second, 0, ggml_nbytes(source.first));
    }
}

}  // namespace

// Own metadata, scratch allocations, and CUDA captures together. Model/KV tensors
// and the CPU backend are shared and must outlive every entry.
struct ModelRuntime::DecodeGraphEntry {
    size_t batch_size = 0;
    int attention_length = 0;
    ggml_context* ctx = nullptr;
    ggml_backend_t cuda_backend = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_tensor* tokens = nullptr;
    TransformerBatchInputs inputs;
    ggml_tensor* next_tokens = nullptr;

    ~DecodeGraphEntry() {
        if (sched != nullptr) {
            ggml_backend_sched_synchronize(sched);
            ggml_backend_sched_free(sched);
        }
        if (cuda_backend != nullptr) {
            ggml_backend_free(cuda_backend);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

GenerationSession::GenerationSession(int eos_token)
    : eos_token_(eos_token) {
}

GenerationSession::~GenerationSession() = default;

GenerationSession::GenerationSession(GenerationSession&& other) noexcept
    : kv_slot_(other.kv_slot_),
      kv_filled_(other.kv_filled_),
      eos_token_(other.eos_token_),
      next_token_(other.next_token_),
      emitted_tokens_(other.emitted_tokens_),
      response_(std::move(other.response_)),
      started_(other.started_),
      finished_(other.finished_),
      finish_reason_(std::move(other.finish_reason_)) {
    other.kv_slot_ = -1;
    other.kv_filled_ = 0;
}

GenerationSession& GenerationSession::operator=(GenerationSession&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    kv_slot_ = other.kv_slot_;
    kv_filled_ = other.kv_filled_;
    eos_token_ = other.eos_token_;
    next_token_ = other.next_token_;
    emitted_tokens_ = other.emitted_tokens_;
    response_ = std::move(other.response_);
    started_ = other.started_;
    finished_ = other.finished_;
    finish_reason_ = std::move(other.finish_reason_);
    other.kv_slot_ = -1;
    other.kv_filled_ = 0;
    return *this;
}

ModelRuntime::ModelRuntime(RuntimeConfig config)
    : config_(std::move(config)) {
    if (config_.decode.attention_bucket_tokens < 1 || config_.decode.max_cached_graphs < 1) {
        throw std::invalid_argument("decode attention bucket and cache capacity must be positive");
    }
    ensure_valid_omp_threads(config_.model.compute_threads);

#if defined(NANO_LLM_ENABLE_CUDA)
    cuda_backend_ = ggml_backend_cuda_init(0);
    if (cuda_backend_ != nullptr) {
        backends_.push_back(cuda_backend_);
        runtime_buffer_type_ = ggml_backend_cuda_buffer_type(0);
    }
#endif

    cpu_backend_ = ggml_backend_cpu_init();
    if (cpu_backend_ == nullptr) {
        throw std::runtime_error("failed to initialize ggml CPU backend");
    }
    ggml_backend_cpu_set_n_threads(cpu_backend_, config_.model.compute_threads);
    backends_.push_back(cpu_backend_);
    if (runtime_buffer_type_ == nullptr) {
        runtime_buffer_type_ = ggml_backend_get_default_buffer_type(cpu_backend_);
    }

    sched_ = ggml_backend_sched_new(
        backends_.data(),
        nullptr,
        static_cast<int>(backends_.size()),
        kSchedGraphSize,
        false,
        true);
    if (sched_ == nullptr) {
        throw std::runtime_error("failed to initialize ggml backend scheduler");
    }

    model_ = loader_.load_model(config_.model.path);
    move_model_weights_to_backend(model_, runtime_buffer_type_);
    if (!tokenizer_.load_from_gguf(loader_)) {
        throw std::runtime_error("failed to load tokenizer from GGUF metadata");
    }
    transformer_ = std::make_unique<Transformer>(model_);
    model_id_ = config_.model.path;
}

ModelRuntime::~ModelRuntime() {
    decode_graph_cache_.clear();
    free_kv_cache(kv_arena_);
    transformer_.reset();
    if (sched_ != nullptr) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    free_model(model_);
    if (cuda_backend_ != nullptr) {
        ggml_backend_free(cuda_backend_);
        cuda_backend_ = nullptr;
    }
    if (cpu_backend_ != nullptr) {
        ggml_backend_free(cpu_backend_);
        cpu_backend_ = nullptr;
    }
}

size_t ModelRuntime::prompt_token_count(const std::string& prompt) const {
    Tokenizer tokenizer = tokenizer_;
    return encode_prompt(&tokenizer, prompt).size();
}

Tokenizer ModelRuntime::tokenizer() const {
    return tokenizer_;
}

size_t ModelRuntime::request_prompt_token_count(const GenerationRequest& request) const {
    Tokenizer tokenizer = tokenizer_;
    return encode_prompt(&tokenizer, build_prompt(tokenizer, request.messages)).size();
}

std::unique_ptr<GenerationSession> ModelRuntime::create_session() const {
    return std::make_unique<GenerationSession>(tokenizer_.eos());
}

void ModelRuntime::ensure_kv_arena_capacity(int capacity) {
    if (capacity < 1) {
        throw std::invalid_argument("KV arena capacity must be positive");
    }
    if (kv_arena_capacity_ >= capacity) {
        return;
    }
    for (bool in_use : kv_slot_in_use_) {
        if (in_use) {
            throw std::runtime_error("cannot resize shared KV arena while slots are in use");
        }
    }

    // Captured graphs retain KV addresses, so retire them before replacing the arena.
    decode_graph_cache_.clear();
    free_kv_cache(kv_arena_);
    kv_arena_ = make_kv_cache(model_, config_.limits.context_tokens, capacity, runtime_buffer_type_);
    kv_arena_capacity_ = capacity;
    kv_slot_in_use_.assign(static_cast<size_t>(capacity), false);
}

void ModelRuntime::assign_kv_slot(GenerationSession* session) {
    if (session == nullptr) {
        throw std::invalid_argument("generation session is null");
    }
    if (session->kv_slot_ >= 0) {
        return;
    }
    if (kv_arena_capacity_ < 1) {
        ensure_kv_arena_capacity(1);
    }

    for (int slot = 0; slot < kv_arena_capacity_; ++slot) {
        if (kv_slot_in_use_[static_cast<size_t>(slot)]) {
            continue;
        }
        // A session owns exactly one arena slot while active. Reset the slot
        // before reuse so stale KV never leaks if future masks change.
        const size_t slot_offset = static_cast<size_t>(slot) * kv_slot_stride_bytes(kv_arena_);
        const size_t slot_bytes = kv_slot_stride_bytes(kv_arena_);
        for (KVCacheLayer& layer : kv_arena_.layers) {
            ggml_backend_tensor_memset(layer.k, 0, slot_offset, slot_bytes);
            ggml_backend_tensor_memset(layer.v, 0, slot_offset, slot_bytes);
        }
        kv_slot_in_use_[static_cast<size_t>(slot)] = true;
        session->kv_slot_ = slot;
        session->kv_filled_ = 0;
        session->next_token_ = -1;
        session->emitted_tokens_ = 0;
        session->response_.clear();
        session->started_ = false;
        session->finished_ = false;
        session->finish_reason_.clear();
        return;
    }

    throw std::runtime_error("shared KV arena has no free slots");
}

void ModelRuntime::release_kv_slot(GenerationSession* session) {
    if (session == nullptr || session->kv_slot_ < 0) {
        return;
    }
    const int slot = session->kv_slot_;
    if (slot >= kv_arena_capacity_) {
        throw std::runtime_error("session KV slot is outside shared arena capacity");
    }
    kv_slot_in_use_[static_cast<size_t>(slot)] = false;
    session->kv_slot_ = -1;
    session->kv_filled_ = 0;
}

void ModelRuntime::compute_graph(ggml_cgraph* graph) {
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, graph)) {
        throw std::runtime_error("failed to allocate ggml backend graph");
    }
    for (const auto& input : graph_input_data) {
        auto* tensor = const_cast<ggml_tensor*>(input.first);
        ggml_backend_tensor_set(tensor, input.second.data(), 0, input.second.size());
    }

    const ggml_status status = ggml_backend_sched_graph_compute(sched_, graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("ggml backend graph compute failed: ") +
                                 ggml_status_to_string(status));
    }
}

void ModelRuntime::prefill(GenerationSession* session, const GenerationRequest& request) {
    if (session == nullptr) {
        throw std::invalid_argument("generation session is null");
    }
    if (request.messages.empty()) {
        throw std::invalid_argument("generation request must include at least one message");
    }
    if (!transformer_) {
        throw std::runtime_error("transformer runtime is not initialized");
    }
    assign_kv_slot(session);

    ggml_context* ctx = nullptr;
    try {
        const std::string prompt = build_prompt(tokenizer_, request.messages);
        std::vector<int> prompt_tokens = encode_prompt(&tokenizer_, prompt);
        if (prompt_tokens.empty()) {
            throw std::runtime_error("prompt encoded to zero tokens");
        }
        if (static_cast<int>(prompt_tokens.size()) >= config_.limits.context_tokens) {
            throw std::runtime_error("prompt exceeds max sequence length");
        }

        clear_graph_input_data();
        ctx = create_no_alloc_context(config_.memory.prefill_ctx_bytes);
        if (ctx == nullptr) {
            throw std::runtime_error("failed to allocate prefill compute context");
        }
        transformer_->set_compute_ctx(ctx);

        ggml_tensor* embeds = embedding_lookup(ctx, model_, prompt_tokens);
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, kRuntimeGraphSize, false);
        ggml_tensor* logits = transformer_->forward_logits(embeds, 0, session->kv_slot_, &kv_arena_);
        ggml_tensor* next_token = nullptr;
        if (logits != nullptr) {
            // Argmax on-device avoids copying the logits row to host.
            next_token = ggml_argmax(ctx, logits);
            ggml_build_forward_expand(graph, next_token);
        }
        compute_graph(graph);

        if (logits == nullptr || next_token == nullptr) {
            throw std::runtime_error("prefill produced invalid logits tensor");
        }

        const int64_t vocab_size = logits->ne[0];
        if (vocab_size <= 0) {
            throw std::runtime_error("prefill logits has invalid vocabulary dimension");
        }
        int32_t selected_token = -1;
        ggml_backend_tensor_get(next_token, &selected_token, 0, sizeof(selected_token));
        session->next_token_ = selected_token;
        session->kv_filled_ = static_cast<int>(prompt_tokens.size());
        session->started_ = true;
    } catch (...) {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        clear_graph_input_data();
        release_kv_slot(session);
        throw;
    }

    ggml_free(ctx);
    clear_graph_input_data();
}

void ModelRuntime::prefill_batch(const std::vector<std::pair<GenerationSession*, const GenerationRequest*>>& batch) {
    for (const auto& item : batch) {
        if (item.first == nullptr || item.second == nullptr) {
            throw std::invalid_argument("prefill_batch item contains null session or request");
        }
    }
    if (batch.size() > kMaxPrefillBatch) {
        throw std::invalid_argument("prefill_batch size exceeds kMaxPrefillBatch scheduler limit");
    }
    if (batch.size() == 1) {
        prefill(batch[0].first, *batch[0].second);
        return;
    }
    if (kv_arena_capacity_ < static_cast<int>(batch.size())) {
        ensure_kv_arena_capacity(static_cast<int>(batch.size()));
    }

    // Encode all prompts. Variable-length prompts are fine — each request has
    // its own embedding tensor and KV cache, so the fused graph handles them
    // independently regardless of length.
    std::vector<std::vector<int>> all_tokens;
    all_tokens.reserve(batch.size());
    for (const auto& item : batch) {
        const std::string prompt = build_prompt(tokenizer_, item.second->messages);
        std::vector<int> tokens = encode_prompt(&tokenizer_, prompt);
        if (tokens.empty()) {
            throw std::runtime_error("prompt encoded to zero tokens");
        }
        if (static_cast<int>(tokens.size()) >= config_.limits.context_tokens) {
            throw std::runtime_error("prompt exceeds max sequence length");
        }
        all_tokens.push_back(std::move(tokens));
    }
    for (const auto& item : batch) {
        assign_kv_slot(item.first);
    }

    // Build one shared ggml context and graph. Each request's forward pass
    // appends ops to the same context; a single compute_graph call executes
    // all of them together, amortising scheduler reset and graph allocation.
    // Scale the graph node budget and context memory by batch size so large
    // batches don't overflow.
    const size_t batch_graph_size = kRuntimeGraphSize * batch.size();
    const size_t batch_ctx_bytes = config_.memory.prefill_ctx_bytes * batch.size();
    clear_graph_input_data();
    ggml_context* ctx = create_no_alloc_context(batch_ctx_bytes);
    if (ctx == nullptr) {
        throw std::runtime_error("failed to allocate batched prefill compute context");
    }
    transformer_->set_compute_ctx(ctx);
    ggml_cgraph* graph = ggml_new_graph_custom(ctx, batch_graph_size, false);

    std::vector<ggml_tensor*> next_token_tensors;
    next_token_tensors.reserve(batch.size());

    try {
        for (size_t i = 0; i < batch.size(); ++i) {
            GenerationSession* session = batch[i].first;
            ggml_tensor* embeds = embedding_lookup(ctx, model_, all_tokens[i]);
            ggml_tensor* logits =
                transformer_->forward_logits(embeds, 0, session->kv_slot_, &kv_arena_);
            if (logits == nullptr) {
                throw std::runtime_error("prefill produced null logits tensor");
            }
            const int64_t vocab_size = logits->ne[0];
            if (vocab_size <= 0) {
                throw std::runtime_error("prefill logits has invalid vocabulary dimension");
            }
            ggml_tensor* next_token = ggml_argmax(ctx, logits);
            ggml_build_forward_expand(graph, next_token);
            next_token_tensors.push_back(next_token);
        }

        compute_graph(graph);

        for (size_t i = 0; i < batch.size(); ++i) {
            GenerationSession* session = batch[i].first;
            int32_t selected_token = -1;
            ggml_backend_tensor_get(next_token_tensors[i], &selected_token, 0, sizeof(selected_token));
            session->next_token_ = selected_token;
            session->kv_filled_ = static_cast<int>(all_tokens[i].size());
            session->started_ = true;
        }
    } catch (...) {
        ggml_free(ctx);
        clear_graph_input_data();
        throw;
    }

    ggml_free(ctx);
    clear_graph_input_data();
}

bool ModelRuntime::decode_next(
    GenerationSession* session,
    const GenerationRequest& request,
    GenerationEvent* event) {
    if (session == nullptr || event == nullptr) {
        throw std::invalid_argument("decode_next received null argument");
    }
    std::vector<DecodeBatchItem> batch(1);
    batch[0].session = session;
    batch[0].request = &request;
    decode_batch(&batch);
    *event = std::move(batch[0].event);
    return batch[0].produced;
}

std::vector<int32_t> ModelRuntime::compute_cached_decode(
    const std::vector<int>& tokens,
    const std::vector<int>& positions,
    const std::vector<int>& kv_slots) {
    const int attention_length = decode_attention_bucket_length(
        *std::max_element(positions.begin(), positions.end()) + 1,
        kv_arena_.max_seq_len,
        config_.decode.attention_bucket_tokens);
    const DecodeBatchInputData input_data = make_decode_batch_input_data(
        positions, kv_slots, kv_arena_.n_kv_heads, kv_arena_.max_seq_len,
        kv_arena_capacity_, attention_length);
    auto cached = std::find_if(
        decode_graph_cache_.begin(), decode_graph_cache_.end(),
        [&](const std::unique_ptr<DecodeGraphEntry>& entry) {
            return entry->batch_size == tokens.size() && entry->attention_length == attention_length;
        });
    // Entries run from least to most recently used; a hit moves to the back.
    if (cached != decode_graph_cache_.end()) {
        auto entry = std::move(*cached);
        decode_graph_cache_.erase(cached);
        decode_graph_cache_.push_back(std::move(entry));
    } else {
        // Tensorized decode has a batch-independent node budget. Reserve metadata
        // for nodes and auxiliary tensors, rather than retaining the full arena limit.
        const size_t metadata_bytes = ggml_graph_overhead_custom(kRuntimeGraphSize, false) +
            2 * kRuntimeGraphSize * ggml_tensor_overhead();
        if (metadata_bytes > config_.memory.decode_ctx_bytes) {
            throw std::runtime_error("decode graph metadata exceeds configured decode arena limit");
        }
        if (decode_graph_cache_.size() >= config_.decode.max_cached_graphs) {
            decode_graph_cache_.erase(decode_graph_cache_.begin());
        }
        auto entry = std::make_unique<DecodeGraphEntry>();
        entry->batch_size = tokens.size();
        entry->attention_length = attention_length;
        entry->ctx = create_no_alloc_context(metadata_bytes);
        if (entry->ctx == nullptr) {
            throw std::runtime_error("failed to allocate cached decode compute context");
        }
#if defined(NANO_LLM_ENABLE_CUDA)
        // A backend per entry isolates CUDA scratch pools and releases captured
        // graphs on eviction while still using the shared device's weights and KV.
        entry->cuda_backend = ggml_backend_cuda_init(0);
#endif
        if (entry->cuda_backend == nullptr) {
            throw std::runtime_error("failed to initialize cached decode CUDA backend");
        }
        ggml_backend_t entry_backends[] = {entry->cuda_backend, cpu_backend_};
        entry->sched = ggml_backend_sched_new(
            entry_backends, nullptr, 2, kRuntimeGraphSize, false, true);
        if (entry->sched == nullptr) {
            throw std::runtime_error("failed to initialize cached decode scheduler");
        }
        ggml_context* ctx = entry->ctx;
        entry->tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens.size());
        entry->inputs.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, input_data.positions.size());
        entry->inputs.kv_write_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, input_data.kv_write_rows.size());
        entry->inputs.kv_read_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, input_data.kv_read_rows.size());
        entry->inputs.attention_mask = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F16, attention_length, 1, 1, tokens.size());
        entry->inputs.attention_length = attention_length;
        // Persistent inputs bypass the temporary thread-local input registry,
        // which prefill and exact-length decode clear after each graph.
        for (ggml_tensor* input : {entry->tokens, entry->inputs.positions, entry->inputs.kv_write_rows,
                                  entry->inputs.kv_read_rows, entry->inputs.attention_mask}) {
            ggml_set_input(input);
        }
        transformer_->set_compute_ctx(ctx);
        ggml_tensor* embeds = ggml_get_rows(ctx, get_tensor_by_name(model_, kTokenEmbeddingName), entry->tokens);
        ggml_tensor* logits = transformer_->forward_logits_batched(embeds, entry->inputs, &kv_arena_);
        entry->next_tokens = ggml_argmax(ctx, logits);
        ggml_set_output(entry->next_tokens);
        entry->graph = ggml_new_graph_custom(ctx, kRuntimeGraphSize, false);
        ggml_build_forward_expand(entry->graph, entry->next_tokens);
        if (!ggml_backend_sched_alloc_graph(entry->sched, entry->graph)) {
            throw std::runtime_error("failed to allocate cached decode graph");
        }
        decode_graph_cache_.push_back(std::move(entry));
    }

    // Change contents only: resetting/reallocating the scheduler could invalidate
    // the stable tensor addresses needed for CUDA graph replay.
    DecodeGraphEntry& entry = *decode_graph_cache_.back();
    const std::vector<int32_t> token_data(tokens.begin(), tokens.end());
    ggml_backend_tensor_set(entry.tokens, token_data.data(), 0, token_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(entry.inputs.positions, input_data.positions.data(), 0,
                            input_data.positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(entry.inputs.kv_write_rows, input_data.kv_write_rows.data(), 0,
                            input_data.kv_write_rows.size() * sizeof(int32_t));
    ggml_backend_tensor_set(entry.inputs.kv_read_rows, input_data.kv_read_rows.data(), 0,
                            input_data.kv_read_rows.size() * sizeof(int32_t));
    ggml_backend_tensor_set(entry.inputs.attention_mask, input_data.attention_mask.data(), 0,
                            input_data.attention_mask.size() * sizeof(ggml_fp16_t));
    // Normal decode calls provide GGML's warmup/capture executions. This call also
    // synchronizes shared KV writes before another entry or prefill can use them.
    const ggml_status status = ggml_backend_sched_graph_compute(entry.sched, entry.graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cached decode graph compute failed: ") +
                                 ggml_status_to_string(status));
    }
    std::vector<int32_t> next_token_data(tokens.size());
    ggml_backend_tensor_get(entry.next_tokens, next_token_data.data(), 0,
                            next_token_data.size() * sizeof(int32_t));
    return next_token_data;
}

void ModelRuntime::decode_batch(std::vector<DecodeBatchItem>* batch) {
    if (batch == nullptr) {
        throw std::invalid_argument("decode_batch received null batch");
    }
    if (!transformer_) {
        throw std::runtime_error("transformer runtime is not initialized");
    }
    if (kv_arena_capacity_ < static_cast<int>(batch->size())) {
        ensure_kv_arena_capacity(static_cast<int>(batch->size()));
    }

    // Collect only the sessions that still need a model forward pass. Sessions
    // that finish on bookkeeping alone emit their final event immediately.
    std::vector<size_t> active_indices;
    std::vector<int> tokens;
    std::vector<int> positions;
    std::vector<int> kv_slots;
    active_indices.reserve(batch->size());
    tokens.reserve(batch->size());
    positions.reserve(batch->size());
    kv_slots.reserve(batch->size());

    for (size_t i = 0; i < batch->size(); ++i) {
        DecodeBatchItem& item = (*batch)[i];
        item.event = GenerationEvent{};
        item.produced = false;

        if (item.session == nullptr || item.request == nullptr) {
            throw std::invalid_argument("decode_batch item contains null session or request");
        }

        GenerationSession* session = item.session;

        try {
            if (!session->started_) {
                prefill(session, *item.request);
            }
            if (session->finished_) {
                continue;
            }

            const int max_tokens = effective_max_tokens(config_, *item.request);
            if (max_tokens <= 0) {
                throw std::invalid_argument("max tokens must be positive");
            }
            if (session->kv_slot_ < 0 || session->kv_slot_ >= kv_arena_capacity_) {
                throw std::runtime_error("session has no assigned KV arena slot");
            }
            if (session->kv_filled_ < 0 || session->kv_filled_ > config_.limits.context_tokens) {
                throw std::runtime_error("session KV fill level is out of bounds");
            }

            const bool eos_reached = session->next_token_ == session->eos_token_;
            if ((!item.request->options.ignore_eos && eos_reached) ||
                session->kv_filled_ >= config_.limits.context_tokens ||
                session->emitted_tokens_ >= max_tokens) {
                session->finished_ = true;
                session->finish_reason_ =
                    !item.request->options.ignore_eos && eos_reached ? "stop" : "length";
                item.event.finish_reason = session->finish_reason_;
                item.produced = true;
                continue;
            }

            const int token = session->next_token_;
            std::string decoded = tokenizer_.decode(token);
            const size_t response_before_decode = session->response_.size();
            session->response_ += decoded;
            session->emitted_tokens_++;
            item.event.token_generated = true;

            if (item.request->options.enable_stop_sequences && trim_stop_sequence(&session->response_)) {
                session->finished_ = true;
                session->finish_reason_ = "stop";
                item.event.finish_reason = session->finish_reason_;
                const size_t emitted_length = session->response_.size() - response_before_decode;
                item.event.text = decoded.substr(0, emitted_length);
                item.produced = true;
                continue;
            }

            item.event.text = decoded;
            item.produced = true;
            active_indices.push_back(i);
            tokens.push_back(token);
            positions.push_back(session->kv_filled_);
            kv_slots.push_back(session->kv_slot_);
        } catch (const std::exception& e) {
            session->finished_ = true;
            session->finish_reason_.clear();
            item.event.error = e.what();
            item.produced = true;
            release_kv_slot(session);
        }
    }

    if (active_indices.empty()) {
        return;
    }

    if (cuda_backend_ != nullptr && config_.decode.enable_graph_reuse) {
        const std::vector<int32_t> next_token_data = compute_cached_decode(tokens, positions, kv_slots);
        for (size_t slot = 0; slot < active_indices.size(); ++slot) {
            GenerationSession* session = (*batch)[active_indices[slot]].session;
            session->next_token_ = next_token_data[slot];
            session->kv_filled_++;
        }
        return;
    }

    const DecodeBatchInputData input_data = make_decode_batch_input_data(
        positions,
        kv_slots,
        kv_arena_.n_kv_heads,
        kv_arena_.max_seq_len,
        kv_arena_capacity_);
    const int attention_length = input_data.attention_length;

    ggml_context* ctx = nullptr;
    ggml_tensor* next_tokens = nullptr;
    try {
        clear_graph_input_data();
        ctx = create_no_alloc_context(config_.memory.decode_ctx_bytes);
        if (ctx == nullptr) {
            throw std::runtime_error("failed to allocate decode compute context");
        }
        transformer_->set_compute_ctx(ctx);

        ggml_tensor* embeds = embedding_lookup(ctx, model_, tokens);
        ggml_tensor* positions_tensor =
            ggml_new_tensor_1d(ctx, GGML_TYPE_I32, input_data.positions.size());
        ggml_tensor* kv_write_rows =
            ggml_new_tensor_1d(ctx, GGML_TYPE_I32, input_data.kv_write_rows.size());
        ggml_tensor* kv_read_rows =
            ggml_new_tensor_1d(ctx, GGML_TYPE_I32, input_data.kv_read_rows.size());
        ggml_tensor* attention_mask = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F16, attention_length, 1, 1, active_indices.size());
        set_graph_input_data(
            positions_tensor,
            input_data.positions.data(),
            input_data.positions.size() * sizeof(int32_t));
        set_graph_input_data(
            kv_write_rows,
            input_data.kv_write_rows.data(),
            input_data.kv_write_rows.size() * sizeof(int32_t));
        set_graph_input_data(
            kv_read_rows,
            input_data.kv_read_rows.data(),
            input_data.kv_read_rows.size() * sizeof(int32_t));
        set_graph_input_data(
            attention_mask,
            input_data.attention_mask.data(),
            input_data.attention_mask.size() * sizeof(ggml_fp16_t));

        const TransformerBatchInputs inputs = {
            positions_tensor,
            kv_write_rows,
            kv_read_rows,
            attention_mask,
            attention_length,
        };
        ggml_tensor* logits = transformer_->forward_logits_batched(embeds, inputs, &kv_arena_);
        if (logits == nullptr) {
            throw std::runtime_error("decode produced null logits tensor");
        }
        next_tokens = ggml_argmax(ctx, logits);
        ggml_cgraph* graph =
            ggml_new_graph_custom(ctx, kRuntimeGraphSize * active_indices.size(), false);
        ggml_build_forward_expand(graph, next_tokens);
        compute_graph(graph);

        if (next_tokens == nullptr) {
            throw std::runtime_error("decode produced invalid next-token tensor");
        }
        std::vector<int32_t> next_token_data(active_indices.size());
        ggml_backend_tensor_get(
            next_tokens,
            next_token_data.data(),
            0,
            next_token_data.size() * sizeof(int32_t));
        for (size_t slot = 0; slot < active_indices.size(); ++slot) {
            GenerationSession* session = (*batch)[active_indices[slot]].session;
            session->next_token_ = next_token_data[slot];
            session->kv_filled_++;
        }
    } catch (...) {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        clear_graph_input_data();
        throw;
    }

    if (ctx != nullptr) {
        ggml_free(ctx);
    }
    clear_graph_input_data();
}

void ModelRuntime::generate_stream(
    const GenerationRequest& request,
    const GenerationCallback& callback) {
    std::unique_ptr<GenerationSession> session = create_session();
    try {
        while (true) {
            GenerationEvent event;
            if (!decode_next(session.get(), request, &event)) {
                break;
            }
            if (!callback(event)) {
                break;
            }
            if (!event.finish_reason.empty() || !event.error.empty()) {
                break;
            }
        }
    } catch (...) {
        release_kv_slot(session.get());
        throw;
    }
    release_kv_slot(session.get());
}

std::string build_prompt(const Tokenizer& tokenizer, const std::vector<ChatMessage>& messages) {
    return tokenizer.apply_chat_template(messages, true);
}

std::vector<int> encode_prompt(Tokenizer* tokenizer, const std::string& prompt) {
    // GGUF controls prompt boundary tokens: TinyLlama defaults to BOS, while
    // Qwen explicitly disables BOS and normally leaves EOS disabled.
    std::vector<int> prompt_tokens = tokenizer->encode(prompt);
    if (tokenizer->add_bos()) {
        prompt_tokens.insert(prompt_tokens.begin(), tokenizer->bos());
    }
    if (tokenizer->add_eos()) {
        prompt_tokens.push_back(tokenizer->eos());
    }
    return prompt_tokens;
}

bool trim_stop_sequence(std::string* response) {
    const std::vector<std::string> stop_strings = {
        "<|assistant|>", "<|user|>", "<|system|>",
        "|assistant|",   "|user|",   "|system|",
    };
    for (const auto& stop : stop_strings) {
        if (response->size() >= stop.size() &&
            response->compare(response->size() - stop.size(), stop.size(), stop) == 0) {
            response->resize(response->size() - stop.size());
            return true;
        }
    }
    return false;
}

void ensure_valid_omp_threads(int fallback_threads) {
    const char* omp_env = std::getenv("OMP_NUM_THREADS");
    if (omp_env == nullptr || std::string(omp_env).empty() || std::atoi(omp_env) < 1) {
        setenv("OMP_NUM_THREADS", std::to_string(fallback_threads).c_str(), 1);
    }
}

}  // namespace nano_llm_infer
