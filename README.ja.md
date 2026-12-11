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

[Ternary Bonsai 2](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) の 4B
か 2B（ページで選んでダウンロードします）が、WebGPU を通して手元の GPU で動きます。
GGUF ファイルの読み取り、トークナイザ、GPU に渡す処理の順番、サンプリングは
Almide で書いてあり（[web/src](web/src)）、91 KB の WebAssembly ファイル 1 つに
なります。GPU のカーネルは、同じプログラムの中に WGSL の文字列として入っています。
[docs/bonsai/gpu.js](docs/bonsai/gpu.js) が、その呼び出しをブラウザに渡します。

**選ばせる: https://almide.github.io/bonsai-almide/decide/** では、事実と質問と最大 16 個の
選択肢を Bonsai 4B に渡します。モデルは 1 回だけ読み、選択肢の記号の点数から、選択肢ごとの
確率を返します（[web/src/decide.almd](web/src/decide.almd)）。文章を作らないので、同じ入力なら
同じコンピュータで同じ数値になります。確率はモデルが出したままで、補正はしていません。

画面では、この種類のモデルの良さが見えるようにしています。1 つの判断を 3 回読んで結果が
最後の桁まで同じことを示し、決めたしきい値と比べ（上ならモデルが決め、下なら人に回す）、
入力と結果の指紋つきで記録に残します。記録はあとで読み直して、同じ結果になるか確かめられます。

どれくらい当たるかを、公開されている 3 つのテスト用データから 300 件ずつ選んで測りました
（AG News の話題分け、SST-2 の感情、BoolQ のはい・いいえの質問）。

| データ | 正解率 | 90 % 以上と答えた割合 | そのときの正解率 | 90 % 未満のときの正解率 |
|---|---:|---:|---:|---:|
| AG News（選択肢 4 個） | 86.0 % | 84 % | 91.7 % | 56.2 % |
| SST-2（選択肢 2 個） | 90.7 % | 84 % | 95.2 % | 67.3 % |
| BoolQ（選択肢 2 個） | 82.0 % | 81 % | 88.4 % | 55.2 % |

90 % 未満のときは 10 回に 6 回ほどしか当たらないので、人に回してください。
Bonsai 2B は正解率が 71〜77 % で、自信を持ちすぎていたため、この画面では 4B だけを使います。

### 性能数値

Apple M4 Pro、Chrome、短い質問:

| | ダウンロード | 最初のトークン | その後 |
|---|---|---|---|
| 4B | 1.21 GB | 0.3 秒 | 約 61 トークン/秒 |
| 2B | 0.55 GB | 0.1 秒 | 約 110 トークン/秒 |
| 4 月の Bonsai 1.7B、CPU（[docs/cpu](docs/cpu)） | 0.25 GB | 21.4 秒 | 1.5 トークン/秒 |

### 計算は合っているか

[check](check) は、同じモデルを CPU でもう一度、素直に計算します。これも Almide です。
2B モデルに "Hi" と入れたときの次のトークンの上位 5 つは GPU と同じで、点数は小数第 3 位
まで一致します。

```bash
cd check && almide build src/main.almd --release -o check
./check Ternary-Bonsai-2-2B-Q2_0.gguf "Hi"
```

### ページのビルド

```bash
cd web
almide test src/
almide build src/main.almd --target wasm --host js -o ../docs/bonsai/bonsai.wasm
```

`docs/` を HTTP で配信します。ページでモデルを選んで Download を押すと、Hugging Face
から取得します。以下は 4 月の CPU 版の説明です。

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
