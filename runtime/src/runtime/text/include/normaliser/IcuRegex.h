#pragma once

#include <functional>
#include <string>

#include <unicode/regex.h>
#include <unicode/uniset.h>
#include <unicode/unistr.h>

namespace normaliser {

class IcuRegex {
 public:
  explicit IcuRegex(const icu::UnicodeString& pattern, uint32_t flags = 0);

  icu::UnicodeString ReplaceAll(const icu::UnicodeString& text,
                                 const icu::UnicodeString& replacement) const;

  icu::UnicodeString ReplaceAllFn(
      const icu::UnicodeString& text,
      const std::function<icu::UnicodeString(icu::RegexMatcher&)>& replacer) const;

  std::vector<icu::UnicodeString> FindAll(const icu::UnicodeString& text) const;

  const icu::RegexPattern& Pattern() const { return *pattern_; }

  void SetRequiredLiteral(const icu::UnicodeString& lit) { required_ = lit; }
  const icu::UnicodeString& RequiredLiteral() const { return required_; }

  bool MayMatch(const icu::UnicodeString& text) const {
    return required_.isEmpty() || text.indexOf(required_) >= 0;
  }

  void SetFirstSet(std::unique_ptr<icu::UnicodeSet> first) { first_ = std::move(first); }
  const icu::UnicodeSet* FirstSet() const { return first_.get(); }

 private:
  std::unique_ptr<icu::RegexPattern> pattern_;
  icu::UnicodeString required_;
  std::unique_ptr<icu::UnicodeSet> first_;

  bool NextMatch(icu::RegexMatcher& m, const icu::UnicodeString& text, int32_t from,
                 UErrorCode& status) const;
};

icu::UnicodeString FromUtf8(const std::string& s);
std::string ToUtf8(const icu::UnicodeString& s);

}
