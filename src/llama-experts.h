#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// Rarely used experts in RAM, all others on the graphics card (Vulkan only). The card reads the ones in RAM itself, over PCIe,
// so no layer is handed to the processor and nothing is calculated in another way.
//
//   LLAMA_EXPERTS_IN_RAM=N      how many experts, of all layers together, lie in RAM (0 or unset = off)
//   LLAMA_EXPERT_USE=FILE       how often each expert is used: lines "layer expert reading writing". The least used go to RAM.
//   LLAMA_EXPERT_COUNT=FILE     count that, and write it to FILE (slow: only for making the list)

// true if weights for `buft` should now be allocated with a backing that is chosen afterwards; follow with llama_experts_place
bool llama_experts_begin(ggml_backend_buffer_type_t buft);
void llama_experts_place(ggml_backend_buffer_type_t buft, ggml_context * ctx);

// the callback that counts, or nullptr
ggml_backend_sched_eval_callback llama_experts_counter();
