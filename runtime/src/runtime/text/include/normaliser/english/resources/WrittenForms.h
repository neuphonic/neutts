#pragma once

#include <string>

#include "normaliser/IcuRegex.h"

namespace normaliser::english {

class EnglishWrittenForms {
 public:
  explicit EnglishWrittenForms(const std::string& locale = "en-US");

  icu::UnicodeString operator()(const icu::UnicodeString& text) const;

 private:
  bool gb_ = false;

  icu::UnicodeString British(const icu::UnicodeString& text) const;
  icu::UnicodeString Times(const icu::UnicodeString& text) const;
  icu::UnicodeString Versions(const icu::UnicodeString& text) const;
  icu::UnicodeString Ranges(const icu::UnicodeString& text) const;
  icu::UnicodeString Money(const icu::UnicodeString& text) const;
};

}
