// Japanese text as the dictionary cuts and reads it.
#pragma once

#include <string>
#include <vector>

struct JaWord {
    std::string written;   // as the dictionary has it: "二", "千" for digits
    std::string reading;   // in kana, as JaFrontend::Units gives it; empty: not read
    bool joins;            // the reading (a long-vowel mark) is part of the one before
};

struct JaWords {
    std::vector<std::string> cut;   // the text's words, digits full-width as written
    std::vector<JaWord> read;       // the same after the number rules
};

// Throws std::runtime_error without the dictionary (neutts_japanese_dir()).
JaWords ja_words(const std::string & text);
