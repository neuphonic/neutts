#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "normaliser/IcuRegex.h"

namespace normaliser::english {

icu::UnicodeString KeepDot(bool dot, const icu::UnicodeString& text, int32_t j);

class EnglishContext {
 public:
  explicit EnglishContext(const std::string& locale = "en-US");
  ~EnglishContext();

  icu::UnicodeString operator()(const icu::UnicodeString& text) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool gb_ = false;

  icu::UnicodeString Symbols(const icu::UnicodeString& text) const;
  icu::UnicodeString KeyCombos(const icu::UnicodeString& text) const;
  icu::UnicodeString SpelledLetters(const icu::UnicodeString& text) const;
  icu::UnicodeString Identifiers(const icu::UnicodeString& text) const;
  icu::UnicodeString HashIds(const icu::UnicodeString& text) const;
  icu::UnicodeString Emergency(const icu::UnicodeString& text) const;
  icu::UnicodeString Directions(const icu::UnicodeString& text) const;
  icu::UnicodeString DrSt(const icu::UnicodeString& text) const;
  icu::UnicodeString PlaceWords(const icu::UnicodeString& text) const;
  icu::UnicodeString Always(const icu::UnicodeString& text) const;
  icu::UnicodeString Weekdays(const icu::UnicodeString& text) const;
  icu::UnicodeString SlashDates(const icu::UnicodeString& text) const;
};

}
