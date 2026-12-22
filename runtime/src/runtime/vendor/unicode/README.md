# Unicode tables and pre-tokenizer regex (vendored)

`unicode.cpp`, `unicode.h`, `unicode-data.cpp` and `unicode-data.h` are copied unchanged from
llama.cpp (https://github.com/ggml-org/llama.cpp, `src/`, commit a956a852c9c8bc1fb07206364838ddef299178c0),
MIT licence (`LICENSE`, © the ggml authors). They give neurun's BPE tokenizer the same Unicode categories and
pre-tokenizer splitting as llama.cpp, so token ids match it exactly. Update them by copying again from a newer
llama.cpp commit and re-running neurun's tokenizer parity test.
