# Third-party notices

NeuTTS: Copyright 2025-2026 Neuphonic Limited, under the NeuTTS Open License 1.1 (LICENSE). The parts below keep their own licences.

NeuTTS includes or links the following. Each keeps its own licence; the full texts are in [licenses/](licenses/).

| Component | Where | Licence | Text |
| --- | --- | --- | --- |
| ggml | `third_party/ggml` (a git submodule, unchanged), with our changes and additions in `src/runtime/ggml`; compiled into the binaries | MIT | [ggml.txt](licenses/ggml.txt) |
| Matrix multiplication from llamafile (Copyright 2024 Mozilla Foundation), in ggml | `third_party/ggml/src/ggml-cpu/llamafile`, compiled into the binaries | MIT | [ggml.txt](licenses/ggml.txt) (the same MIT terms) |
| YaRN rotary-embedding code (Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng), in ggml | `third_party/ggml/src/ggml-cpu/ops.cpp`, compiled into the binaries | MIT | [ggml.txt](licenses/ggml.txt) (the same MIT terms) |
| KleidiAI 1.32.0 (Copyright 2024-2026 Arm Limited and/or its affiliates, and 2026 Fujitsu Limited) | downloaded by `scripts/build_android.sh`, not in the source; compiled into the arm64 Android library only | Apache 2.0 | [kleidiai.txt](licenses/kleidiai.txt) |
| Unicode tables and pre-tokenizer from llama.cpp | `src/runtime/vendor/unicode`, compiled into the binaries | MIT | [llama.cpp.txt](licenses/llama.cpp.txt) |
| BPE tokenizer, adapted from llama.cpp's | `src/runtime/src/bpe_tokenizer.cpp` and `src/runtime/include/neurun/bpe_tokenizer.h`, compiled into the binaries | MIT | [llama.cpp.txt](licenses/llama.cpp.txt) |
| Unigram tokenizer, adapted from SentencePiece's (Copyright 2016 Google Inc.), with changes | `src/runtime/src/unigram_tokenizer.cpp` and `src/runtime/include/neurun/unigram_tokenizer.h`, compiled into the binaries | Apache 2.0 | [sentencepiece.txt](licenses/sentencepiece.txt) |
| exp and sin from Arm's Optimized Routines | `src/runtime/models/minitts/vmath.h`, compiled into the binaries | MIT (also offered under Apache 2.0 with the LLVM exception) | [arm-optimized-routines.txt](licenses/arm-optimized-routines.txt) |
| ICU 78.3 (a trimmed build) | downloaded by `src/runtime/text/icu/build_icu.sh`, not in the source; compiled into the binaries | Unicode License v3, and the third-party terms in the same file | [ICU.txt](licenses/ICU.txt) |
| jieba's word segmentation, ported to C++, and its data | `src/runtime/text/src/frontend/zh_g2p.cpp`, compiled into the binaries; data in `zh_g2p.bin` | MIT | [jieba.txt](licenses/jieba.txt) |
| pypinyin's pinyin conversion, ported to C++, and its dictionary data | `src/runtime/text/src/frontend/zh_g2p.cpp`, compiled into the binaries; data in `zh_g2p.bin` | MIT | [pypinyin.txt](licenses/pypinyin.txt) |
| pypinyin-dict (large_pinyin) data | in `zh_g2p.bin` | MIT | [pypinyin_dict.txt](licenses/pypinyin_dict.txt) |
| Open JTalk 1.11 | downloaded by `cmake/openjtalk.cmake`, not in the source; compiled into the binaries | BSD 3-Clause | [openjtalk.txt](licenses/openjtalk.txt) |
| MeCab, in Open JTalk | the same | BSD 3-Clause | [mecab.txt](licenses/mecab.txt) |
| Open JTalk's dictionary 1.11 (NAIST Japanese Dictionary and UniDic), unchanged | the folder `japanese`, with the model files | BSD 3-Clause | [openjtalk_dic.txt](licenses/openjtalk_dic.txt) |
