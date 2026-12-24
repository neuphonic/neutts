#pragma once

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include "normaliser/base/Normaliser.h"

namespace normaliser {

class LightNormaliser : public Normaliser {
 public:
  LightNormaliser();

  std::string operator()(const std::string& input) const override;

 protected:
  enum class AcronymMethod { kCaps, kNames };
  enum class AcronymScript { kLatin, kCyrillic, kGreek };

  std::optional<std::string> num_lang_;
  icu::UnicodeString decimal_sep_ = u".";
  icu::UnicodeString thousands_sep_ = u",";
  icu::UnicodeString decimal_word_ = u"point";
  icu::UnicodeString range_word_ = u"to";
  icu::UnicodeString minus_word_;

  std::map<icu::UnicodeString, icu::UnicodeString> letter_names_;

  icu::UnicodeString allowed_pattern_ = u"[^a-zA-Z0-9\\s\\.,!?:;\\-']+";
  bool keep_hyphen_ = false;
  std::set<icu::UnicodeString> hyphen_prefixes_;
  bool lowercase_ = false;
  bool verbalise_digits_ = true;

  std::map<UChar32, icu::UnicodeString> digit_translate_;
  AcronymMethod acronym_method_ = AcronymMethod::kCaps;
  AcronymScript acronym_script_ = AcronymScript::kLatin;

  void FinalizeSetup() override;

  icu::UnicodeString UpperRunClass() const override;

  virtual icu::UnicodeString Cardinal(const std::string& n) const;
  virtual icu::UnicodeString Ordinal(const std::string& n) const;
  virtual icu::UnicodeString ExpandOrdinals(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString Digits(const icu::UnicodeString& s) const;
  virtual icu::UnicodeString DigitWord(const icu::UnicodeString& d) const;
  virtual icu::UnicodeString ExpandNumbers(const icu::UnicodeString& text) const;
  icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const override;

  virtual icu::UnicodeString LanguageSymbols(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  virtual icu::UnicodeString SpellNames(const icu::UnicodeString& input) const;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;
  icu::UnicodeString Dehyphen(const icu::UnicodeString& text) const override;

  static std::unique_ptr<IcuRegex> PyRegex(const icu::UnicodeString& python_pattern);

 private:
  std::unique_ptr<IcuRegex> allowed_re_;
  std::unique_ptr<IcuRegex> hyphen_prefix_re_;
  std::unique_ptr<IcuRegex> word_hyphen_digit_re_;
  std::unique_ptr<IcuRegex> number_re_;
};

}
