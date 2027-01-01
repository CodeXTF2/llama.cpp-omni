# Servers for a computer-control agent

This fork adds what an agent that works in windows and websites needs from MiniCPM-o 5.5 on one 24 GB Radeon card under Windows (Vulkan):
a chat server with tools, a live session that acts in every beat, and more speed. It was written for a harness in a repository of its own,
which talks to it only over HTTP and WebSocket.

## Build
Visual Studio 2022 with C++, CMake and the Vulkan SDK.

    cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build build --config Release --parallel 16 --target llama-agent-server llama-omni-server

## Weights
One folder, by default `models`:

    MiniCPM-o-5_5-Q4_K_M.gguf
    vision/MiniCPM-o-5_5-vision-F16.gguf
    audio/MiniCPM-o-5_5-audio-F16.gguf                        live server only
    draft/dspark-MiniCPM-o-5_5-VL-only-Q4_K_M.gguf            optional, chat server only
                                                              https://huggingface.co/openbmb/MiniCPM-o-5_5-VL-only-DSpark-gguf

## Start

    python tools/server/agent-serve.py turn --models DIR      http://127.0.0.1:8080/v1/chat/completions
    python tools/server/agent-serve.py live --models DIR      ws://127.0.0.1:8080/backend

Both get 131,072 tokens of context, or `--context N`. Only one of the two fits on a 24 GB card. Other options go to the server as they are. With `LLAMA_API_KEY` set, both servers ask for
`Authorization: Bearer KEY`, except on `/health`. The script and `llama-agent-server` listen on other addresses than 127.0.0.1 only with a key.
`llama-omni-server` started directly keeps the behaviour of the original: it listens on all addresses, without a key unless you set one.

## What is different from the original
- **`llama-agent-server`** (`tools/server/server-agent.cpp`): the chat API of llama.cpp's server library as a program of its own.
- **Live session:** `hints.require_action` in `input.append` (1: the beat must think or act, 2: it must act) and `hints.max_calls`
  (the beat ends after so many calls at the latest; `hints.single_call` is the same as 1). `hints.force_listen` keeps the model
  silent in that beat; it still hears and acts. `hints.require_tool` names the tool the beat has to call at once; the arguments stay up to the model. `max_slice_nums` in the input (1 to 9) cuts a frame into so many tiles
  at most, for more detail; the original allows that only with `OMNI_SLICE_CAP`, which `agent-serve.py` sets. API keys for `llama-omni-server`, and its `/health` tells the context size (`n_ctx`).
- **Rarely used experts in RAM** (`src/llama-experts.*`, Vulkan): the model does not fit on the card with everything else, and Windows then keeps
  moving memory. The least used experts stay in RAM and the card reads them itself over PCIe; no layer goes to the processor.
  `LLAMA_EXPERTS_IN_RAM=N` of the 10,240 (600 are 1 GB), `LLAMA_EXPERT_USE=FILE` how often each is used, `LLAMA_EXPERT_COUNT=FILE` counts that
  (slow). `agent-serve.py` picks N at each start from what other programs use, so restart it after opening something large.
- **Draft model with pictures:** the picture is encoded once, and the draft gets the features of the big model.
- **Less waiting between tokens:** kept graphs for each small pass size (`LLAMA_READY_GRAPHS=0` turns it off), the draft returns only its picks, a
  faster choice of the best tokens, less room reserved for scores. `LLAMA_STEP_TIMES=1` prints where the time of each pass goes.
- **Vulkan:** expert shaders with narrower waves on RDNA, and no padding before the gated delta net.

## Speed
Radeon RX 7900 XTX, 24 recorded requests of the agent, 65,536 tokens of context, 2.1 GB of the card in use by other programs:

| | Writing | Reading | Writing time | Total |
|---|---|---|---|---|
| Original way (3 layers on the processor) | 95 tokens/s | 33 s | 47 s | 83 s |
| Experts in RAM, kept graphs | 154 tokens/s | 21 s | 30 s | 53 s |
| **With the draft model** | **about 197 tokens/s** | 23 s | 23 s | 49 s |

Live mode has no draft model. A beat takes about 0.6 s, before 0.82 s.
