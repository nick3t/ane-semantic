// Demo: Broken C++ integration referencing a removed llama.cpp API.
// Compile-check with:
//   clang++ -std=c++17 -fsyntax-only -I<llama.cpp>/include -I<llama.cpp>/ggml/include stale_api_wrapper.cpp
//
// Two things broke after llama.cpp's KV-cache -> llama_memory migration:
//   1. `llama_kv_cache_seq_rm` was removed -> `rg llama_kv_cache_seq_rm` returns 0 matches.
//   2. The first argument type changed from `llama_context *` to `llama_memory_t` (`llama_get_memory(ctx)`),
//      so simply renaming the function still fails to compile!

#include "llama.h"

bool clear_cached_tail(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    return llama_kv_cache_seq_rm(ctx, seq_id, pos, -1);
}
