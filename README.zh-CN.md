# bonsai-almide

**通过 Almide 编译 Bonsai 1-bit LLM，在浏览器中作为聊天演示运行。**

其他语言: [English](README.md) · [日本語](README.ja.md)

## 这是什么

[Bonsai](https://huggingface.co/prism-ml) 是 PrismML 从零训练的 1-bit LLM
(Qwen3-1.7B 架构、28 层)。Q1_0 格式: 每 128 个权重共享一个 FP16 scale,
外加 1 bit 的符号位，有效 **1.125 bit/权重**、1.7B 模型 **248 MB**。
与多数 1-bit 发布不同, 这是**从头以 1-bit 为前提训练**的, 不是事后量化。

本仓库通过 [Almide](https://github.com/almide/almide) (nanopass 式 AOT 编译语言、
支持 Rust 和 WASM 双目标) 编译 Bonsai, 并以浏览器聊天的形式运行。既是 Almide
语言的实用证明, 也是一个罕见的**纯 CPU / 纯 WASM** 运行 1-bit LLM 的示例。

## 现状 (2026-12-11)

**试一试: https://almide.github.io/bonsai-almide/**

[Ternary Bonsai 2](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) 4B
或 2B（在页面上选择并下载）通过 WebGPU 在你自己的 GPU 上运行。读取 GGUF
文件、分词器、GPU 工作的顺序和采样都用 Almide 编写（[web/src](web/src)），编译成
一个 91 KB 的 WebAssembly 文件。GPU 内核是同一个程序里的 WGSL 文本。
[docs/bonsai/gpu.js](docs/bonsai/gpu.js) 把调用转交给浏览器。

**让它来选: https://almide.github.io/bonsai-almide/decide/** 把事实、问题和最多 16 个选项
交给 Bonsai 4B。模型只读一遍，根据选项字母的分数给出每个选项的概率
（[web/src/decide.almd](web/src/decide.almd)）。它不生成文字，所以同样的输入在同一台电脑上
得到同样的数值。概率是模型自己给出的，没有经过校准。

页面展示这类模型的长处：每个判断读三遍，显示结果分毫不差；与你设定的阈值比较
（高于阈值由模型决定，低于则交给人）；并连同输入和结果的指纹记录下来，之后可以重放核对。

准确率：从三个公开的测试数据集中各取 300 条来测
（AG News 主题分类、SST-2 情感、BoolQ 是非问题）：

| 数据集 | 正确率 | 给出 90 % 以上的比例 | 其中的正确率 | 低于 90 % 时的正确率 |
|---|---:|---:|---:|---:|
| AG News（4 个选项） | 86.0 % | 84 % | 91.7 % | 56.2 % |
| SST-2（2 个选项） | 90.7 % | 84 % | 95.2 % | 67.3 % |
| BoolQ（2 个选项） | 82.0 % | 81 % | 88.4 % | 55.2 % |

低于 90 % 时大约 10 次只对 6 次，请交给人来判断。
Bonsai 2B 的正确率是 71–77 %，而且过于自信，所以这个页面只用 4B。

### 性能数据

Apple M4 Pro，Chrome，简短的问题:

| | 下载 | 第一个 token | 之后 |
|---|---|---|---|
| 4B | 1.21 GB | 0.3 秒 | 约 61 token/秒 |
| 2B | 0.55 GB | 0.1 秒 | 约 110 token/秒 |
| 四月的 Bonsai 1.7B，CPU（[docs/cpu](docs/cpu)） | 0.25 GB | 21.4 秒 | 1.5 token/秒 |

### 计算是否正确

[check](check) 用 CPU 把同一个模型再直接计算一遍，同样用 Almide 编写。对 2B 模型输入
"Hi" 时，得分最高的五个 token 与 GPU 相同，分数在小数点后三位一致。

```bash
cd check && almide build src/main.almd --release -o check
./check Ternary-Bonsai-2-2B-Q2_0.gguf "Hi"
```

### 构建页面

```bash
cd web
almide test src/
almide build src/main.almd --target wasm --host js -o ../docs/bonsai/bonsai.wasm
```

通过 HTTP 提供 `docs/`。在页面上选择模型并点击 Download，就会从 Hugging Face 下载。以下是四月
CPU 版本的说明。

## 模型

- `prism-ml/Bonsai-1.7B-gguf` — `Bonsai-1.7B-Q1_0.gguf` (248 MB)
- 28 层、GQA (16 Q / 8 KV 头)、head_dim 128、SwiGLU、RoPE (θ=1,000,000)、
  RMSNorm
- 词表 151,936 (Qwen3 BPE)
- 浏览器侧通过 `@huggingface/transformers` 从 `Qwen/Qwen3-1.7B` 加载 tokenizer

## 本地运行

### WASM + node bench (推荐)
```bash
# 首次: 把模型下载到 weights/
#   huggingface-cli download prism-ml/Bonsai-1.7B-gguf --local-dir weights

npm install  # tokenizer 和 decode 用的 @huggingface/transformers

almide build --fast --target wasm \
  examples/bonsai_wasm_entry.almd -o docs/cpu/bonsai.wasm

# Greedy (应与 bench_verify_kv 的 path 1 / path 4 一致)
node bench/bench_wasm_kv_stream.mjs

# Chat-template 模式 (浏览器采用的方式)
CHAT=1 TEMP=0.8 TOP_K=40 PENALTY=1.3 DECODE=1 \
  node bench/bench_wasm_kv_stream.mjs
```

### Native bench
```bash
almide build bench/bench_native_kv_super.almd -o bench/bench_super
./bench/bench_super
```

### 浏览器
通过 HTTP 伺服 `docs/`:
```bash
python3 -m http.server -d docs 8000
# http://localhost:8000
```
或使用已部署版本 https://almide.github.io/bonsai-almide/。

## Arc 文档

- [docs/ARC.md](docs/ARC.md) — Bonsai 浏览器 demo 原始 arc 计划
- [docs/PERF_ROADMAP.md](docs/PERF_ROADMAP.md) — 5 轴永久提速计划
- [docs/WASM_ROADMAP.md](docs/WASM_ROADMAP.md) — WASM 移植早期笔记

## 许可

Apache-2.0 (与 Bonsai 上游一致)。
