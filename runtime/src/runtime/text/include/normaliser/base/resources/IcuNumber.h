#pragma once

#include <string>

namespace normaliser {

std::string SpelloutCardinal(int64_t n, const char* icu_locale);

std::string SpelloutOrdinal(int64_t n, const char* icu_locale);

void RegisterCustomSpelloutRules(const char* icu_locale, const std::string& rules);

}
