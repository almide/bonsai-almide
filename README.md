# bonsai-almide

**Bonsai 1-bit LLM compiled through Almide, running as a browser chat demo.**

Other languages: [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

## What this is

[Bonsai](https://huggingface.co/prism-ml) is a 1-bit LLM trained from scratch by
PrismML (Qwen3-1.7B architecture, 28 layers). Q1_0 format: one FP16 scale shared
across every 128 weights plus a sign bit per weight, yielding an effective
**1.125 bit/weight** and a **248 MB** checkpoint for a 1.7B model. Unlike most
1-bit releases this is a ground-up 1-bit training run, not a post-hoc quant.

This repo builds Bonsai through [Almide](https://github.com/almide/almide) — a
nanopass AOT-compiled language with Rust and WASM codegen targets — and runs it
as a browser chat. It's a real-use proof point for the Almide language and a
rare example of a 1-bit LLM running on pure CPU / pure WASM.

## Where it's at (2026-12-11)

**Talk to it: https://almide.github.io/bonsai-almide/**

The page runs [Ternary Bonsai 2](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf)
(4B or 2B, chosen and downloaded on the page) on your own GPU through WebGPU. Reading
the GGUF file, the tokenizer, the order of the GPU work and the sampling are
Almide ([web/src](web/src)), compiled to one 91 KB WebAssembly file. The GPU
kernels are WGSL text inside the same program.
[docs/bonsai/gpu.js](docs/bonsai/gpu.js) passes its calls to the browser.

**Let it decide: https://almide.github.io/bonsai-almide/decide/** gives Bonsai 4B
some facts, a question and up to 16 options. It reads them once and returns a
probability for each option, from the scores of the option letters
([web/src/decide.almd](web/src/decide.almd)); no text is generated, so the same
input gives the same numbers on the same computer. The probabilities are the
model's own, not calibrated.

The page shows what this kind of model is good for: each decision is read three
times to show the result is identical to the last bit, compared with a threshold
you set (above it the model decides, below it a person does), and kept in a
record with fingerprints of its input and result that you can replay later.

How often it is right, measured on 300 items each from three public test sets
(AG News topics, SST-2 sentiment, BoolQ yes/no questions):

| Set | Right | Items it gave 90 % or more | Right among those | Right below 90 % |
|---|---:|---:|---:|---:|
| AG News (4 options) | 86.0 % | 84 % | 91.7 % | 56.2 % |
| SST-2 (2 options) | 90.7 % | 84 % | 95.2 % | 67.3 % |
| BoolQ (2 options) | 82.0 % | 81 % | 88.4 % | 55.2 % |

Below 90 % it is right only about 6 times in 10, so hand those to a person.
Bonsai 2B was 71–77 % right and too sure of itself, so the page uses only 4B.

### Numbers

Apple M4 Pro, Chrome, short questions:

| | Download | First token | After that |
|---|---|---|---|
| 4B | 1.21 GB | 0.3 s | about 61 tokens/s |
| 2B | 0.55 GB | 0.1 s | about 110 tokens/s |
| April, Bonsai 1.7B on the CPU ([docs/cpu](docs/cpu)) | 0.25 GB | 21.4 s | 1.5 tokens/s |

### Is the arithmetic right?

[check](check) computes the same model a second time, plainly, on the CPU, also
in Almide. For the message "Hi" its best five next tokens for the 2B model are
the GPU's, with scores that agree to three decimal places.

```bash
cd check && almide build src/main.almd --release -o check
./check Ternary-Bonsai-2-2B-Q2_0.gguf "Hi"
```

### Building the page

```bash
cd web
almide test src/
almide build src/main.almd --target wasm --host js -o ../docs/bonsai/bonsai.wasm
```

Serve `docs/` over HTTP. Choose a model on the page and press
Download; it comes from Hugging Face. The sections below describe the CPU version from April.

## Model

- `prism-ml/Bonsai-1.7B-gguf` — `Bonsai-1.7B-Q1_0.gguf` (248 MB)
- 28 layers, GQA (16 Q / 8 KV heads), head_dim 128, SwiGLU, RoPE (θ=1,000,000),
  RMSNorm
- Vocab 151,936 (Qwen3 BPE)
- Tokenizer is fetched in the browser via `@huggingface/transformers` from
  `Qwen/Qwen3-1.7B`

## Running it locally

### WASM + node bench (recommended)
```bash
# One-time: download the model into weights/
#   huggingface-cli download prism-ml/Bonsai-1.7B-gguf --local-dir weights

npm install  # pulls @huggingface/transformers for the tokenizer + decode

almide build --fast --target wasm \
  examples/bonsai_wasm_entry.almd -o docs/cpu/bonsai.wasm

# Greedy (matches path 1 / path 4 in bench_verify_kv)
node bench/bench_wasm_kv_stream.mjs

# Chat-template mode (what the browser uses)
CHAT=1 TEMP=0.8 TOP_K=40 PENALTY=1.3 DECODE=1 \
  node bench/bench_wasm_kv_stream.mjs
```

### Native bench
```bash
almide build bench/bench_native_kv_super.almd -o bench/bench_super
./bench/bench_super
```

### Browser
Serve `docs/` over HTTP and open `index.html`:
```bash
python3 -m http.server -d docs 8000
# http://localhost:8000
```
Or just use the deployed copy at https://almide.github.io/bonsai-almide/.

## Arc documents

- [docs/ARC.md](docs/ARC.md) — original Bonsai browser demo plan
- [docs/PERF_ROADMAP.md](docs/PERF_ROADMAP.md) — the permanent 5-axis speedup plan
- [docs/WASM_ROADMAP.md](docs/WASM_ROADMAP.md) — earlier notes from the WASM port

## License

Apache-2.0, matching Bonsai upstream.
