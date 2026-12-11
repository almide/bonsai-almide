# bonsai-almide

**Bonsai 1-bit LLM を Almide でコンパイルして、ブラウザで動く chat demo として提供。**

他言語: [English](README.md) · [简体中文](README.zh-CN.md)

## これは何

[Bonsai](https://huggingface.co/prism-ml) は PrismML が 1-bit でスクラッチ学習した
LLM (Qwen3-1.7B 相当、28 layer)。Q1_0 フォーマット: 重み 128 個に 1 つの FP16 scale
を共有 + 1 bit の sign で、実効 **1.125 bit/weight**、1.7B モデルで **248 MB**。
Post-hoc 量子化ではなく **1-bit 前提でのスクラッチ訓練**というのが特徴。

このリポジトリは Bonsai を [Almide](https://github.com/almide/almide) (nanopass 型
AOT コンパイル言語、Rust/WASM 2 target) でビルドして、browser 上の chat として
動かす。Almide 言語の実用証明実験台と、1-bit LLM を **pure CPU / pure WASM** で
動かす珍しいデモを兼ねる。

## 現状 (2026-12-11)

**話しかける: https://almide.github.io/bonsai-almide/**

Bonsai 1.7B が、WebGPU を通して手元の GPU で動きます。GGUF ファイルの読み取り、
トークナイザ、GPU に渡す処理の順番、サンプリングは Almide で書いてあり
（[web/src](web/src)）、69 KB の WebAssembly ファイル 1 つになります。GPU の
カーネルは、同じプログラムの中に WGSL の文字列として入っています。
[docs/bonsai/gpu.js](docs/bonsai/gpu.js) が、その呼び出しをブラウザに渡します。

### 性能数値

Apple M4 Pro、Chrome、"What is the capital of Japan?":

| | 最初のトークン | その後 |
|---|---|---|
| 4 月、CPU（[docs/cpu](docs/cpu)） | 21.4 秒 | 1.5 トークン/秒 |
| いま、GPU | 0.16 秒 | 152 トークン/秒 |

会話が 750 トークンほどになると、約 120 トークン/秒に下がります。

### ページのビルド

```bash
cd web
almide test src/
almide build src/main.almd --target wasm --host js -o ../docs/bonsai/bonsai.wasm
```

`docs/` を HTTP で配信します（モデル 248 MB は、最初のメッセージのときに
Hugging Face から取得します）。以下は 4 月の CPU 版の説明です。

## モデル

- `prism-ml/Bonsai-1.7B-gguf` — `Bonsai-1.7B-Q1_0.gguf` (248 MB)
- 28 layer、GQA (16 Q / 8 KV heads)、head_dim 128、SwiGLU、RoPE (θ=1,000,000)、
  RMSNorm
- Vocab 151,936 (Qwen3 BPE)
- tokenizer は browser 側で `@huggingface/transformers` 経由で `Qwen/Qwen3-1.7B`
  から取得

## ローカル実行

### WASM + node bench (推奨)
```bash
# 初回のみ: モデルを weights/ に配置
#   huggingface-cli download prism-ml/Bonsai-1.7B-gguf --local-dir weights

npm install  # tokenizer + decode 用 @huggingface/transformers

almide build --fast --target wasm \
  examples/bonsai_wasm_entry.almd -o docs/cpu/bonsai.wasm

# Greedy (bench_verify_kv の path 1 / path 4 と一致するはず)
node bench/bench_wasm_kv_stream.mjs

# Chat template モード (browser と同じ挙動)
CHAT=1 TEMP=0.8 TOP_K=40 PENALTY=1.3 DECODE=1 \
  node bench/bench_wasm_kv_stream.mjs
```

### Native bench
```bash
almide build bench/bench_native_kv_super.almd -o bench/bench_super
./bench/bench_super
```

### Browser
`docs/` を HTTP で serve:
```bash
python3 -m http.server -d docs 8000
# http://localhost:8000
```
またはデプロイ済の https://almide.github.io/bonsai-almide/。

## Arc ドキュメント

- [docs/ARC.md](docs/ARC.md) — Bonsai browser demo の元 arc 計画
- [docs/PERF_ROADMAP.md](docs/PERF_ROADMAP.md) — 高速化 5 軸の恒久計画
- [docs/WASM_ROADMAP.md](docs/WASM_ROADMAP.md) — WASM 移植初期メモ

## License

Apache-2.0 (Bonsai upstream に揃える)。
