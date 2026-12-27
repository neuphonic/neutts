// Writes out what the text front-end's normalisers would drop or misread, before they run: words in capitals, letters
// outside a language's alphabet, and some units, currencies, signs and numbers. Any other text comes back as it is.
#pragma once

#include <string>

// iso: en, fr, de, es, pt, it, ko, zh or ja.
std::string neutts_written_text(const std::string & text, const std::string & iso);
