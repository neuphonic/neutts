#include "normaliser/base/resources/IcuNumber.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include <unicode/locid.h>
#include <unicode/rbnf.h>
#include <unicode/unistr.h>

#include "normaliser/IcuRegex.h"

namespace normaliser {

namespace {

std::mutex g_customRulesMutex;
std::unordered_map<std::string, std::string>& CustomRules() {
  static auto* rules = new std::unordered_map<std::string, std::string>();
  return *rules;
}

std::unique_ptr<icu::RuleBasedNumberFormat> MakeFormatter(const char* icu_locale,
                                                            UErrorCode& status) {
  std::string customRules;
  {
    std::lock_guard<std::mutex> lock(g_customRulesMutex);
    auto it = CustomRules().find(icu_locale);
    if (it != CustomRules().end()) customRules = it->second;
  }
  if (!customRules.empty()) {
    UParseError parseError;
    return std::make_unique<icu::RuleBasedNumberFormat>(
        FromUtf8(customRules), icu::Locale(icu_locale), parseError, status);
  }
  auto formatter = std::make_unique<icu::RuleBasedNumberFormat>(icu::URBNF_SPELLOUT,
                                                                  icu::Locale(icu_locale), status);

  if (U_SUCCESS(status)) {
    UErrorCode localeStatus = U_ZERO_ERROR;
    icu::Locale actual = formatter->getLocale(ULOC_ACTUAL_LOCALE, localeStatus);
    if (U_SUCCESS(localeStatus) &&
        std::strcmp(actual.getLanguage(), icu::Locale(icu_locale).getLanguage()) != 0) {
      throw std::runtime_error(std::string("SpelloutCardinal/Ordinal: this ICU has no spellout rules for '") +
                               icu_locale + "' (it offered '" + actual.getName() +
                               "'): is it a trimmed ICU without this language? See icu/README.md");
    }
  }
  return formatter;
}

std::atomic<uint64_t> g_rulesGeneration{0};

struct CachedFormatter {
  std::unique_ptr<icu::RuleBasedNumberFormat> formatter;
};

icu::RuleBasedNumberFormat& CachedFormatterFor(const char* icu_locale, const char* ruleSetName) {
  thread_local std::unordered_map<std::string, CachedFormatter> cache;
  thread_local uint64_t cacheGeneration = 0;
  const uint64_t gen = g_rulesGeneration.load(std::memory_order_acquire);
  if (gen != cacheGeneration) {
    cache.clear();
    cacheGeneration = gen;
  }
  std::string key(icu_locale);
  key += '\x01';
  if (ruleSetName != nullptr) key += ruleSetName;
  auto it = cache.find(key);
  if (it != cache.end()) return *it->second.formatter;

  UErrorCode status = U_ZERO_ERROR;
  auto formatter = MakeFormatter(icu_locale, status);
  if (U_FAILURE(status)) {
    throw std::runtime_error(std::string("SpelloutCardinal/Ordinal: no spellout rules for '") +
                              icu_locale + "': " + u_errorName(status));
  }
  if (ruleSetName != nullptr) {
    status = U_ZERO_ERROR;
    formatter->setDefaultRuleSet(icu::UnicodeString(ruleSetName), status);
    if (U_FAILURE(status)) {
      throw std::runtime_error(std::string("SpelloutCardinal/Ordinal: rule set '") + ruleSetName +
                                "' not found for locale '" + icu_locale +
                                "': " + u_errorName(status));
    }
  }
  auto& slot = cache[key];
  slot.formatter = std::move(formatter);
  return *slot.formatter;
}

std::string FormatWithRuleSet(int64_t n, const char* icu_locale, const char* ruleSetName) {
  icu::RuleBasedNumberFormat& formatter = CachedFormatterFor(icu_locale, ruleSetName);
  icu::UnicodeString out;
  UErrorCode status = U_ZERO_ERROR;
  formatter.format(static_cast<int64_t>(n), out, status);
  if (U_FAILURE(status)) {
    throw std::runtime_error(std::string("SpelloutCardinal/Ordinal: format() failed: ") +
                              u_errorName(status));
  }
  return ToUtf8(out);
}

}

std::string SpelloutCardinal(int64_t n, const char* icu_locale) {

  return FormatWithRuleSet(n, icu_locale, "%spellout-cardinal");
}

std::string SpelloutOrdinal(int64_t n, const char* icu_locale) {
  return FormatWithRuleSet(n, icu_locale, "%spellout-ordinal");
}

void RegisterCustomSpelloutRules(const char* icu_locale, const std::string& rules) {
  {
    std::lock_guard<std::mutex> lock(g_customRulesMutex);
    CustomRules()[icu_locale] = rules;
  }
  g_rulesGeneration.fetch_add(1, std::memory_order_acq_rel);
}

}
