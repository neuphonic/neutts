#pragma once

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/Utils.h"

namespace normaliser {

class Normaliser {
 public:
  Normaliser();
  virtual ~Normaliser() = default;

  virtual std::string operator()(const std::string& input) const;

  std::string Process(const std::string& input, bool with_frontend = false) const;

 protected:

  bool skip_nfkc_ = false;
  icu::UnicodeString sentence_final_ = u".";
  icu::UnicodeString pause_mark_ = u",";
  bool cap_initial_number_ = false;
  std::set<icu::UnicodeString> caps_word_skip_ = DefaultCapsWordSkip();
  icu::UnicodeString quote_pause_chars_ = DefaultQuotePauseChars();
  icu::UnicodeString bracket_pause_chars_ = DefaultBracketPauseChars();
  std::set<UChar32> keep_marks_;
  icu::UnicodeString percent_word_ = u"percent";
  icu::UnicodeString ampersand_word_ = u"and";
  icu::UnicodeString degree_word_ = u"degrees";
  icu::UnicodeString disjunction_word_;
  icu::UnicodeString hashtag_prefix_ = u"number";
  icu::UnicodeString version_prefix_ = u"version";
  icu::UnicodeString version_separator_ = u" point ";

  icu::UnicodeString sign_minus_word_, sign_ge_word_, sign_le_word_;

  bool dotted_numbers_ = false;

  icu::UnicodeString year_range_word_;

  std::vector<std::pair<icu::UnicodeString, icu::UnicodeString>> fractions_;

  icu::UnicodeString extra_pause_chars_;

  icu::UnicodeString sentence_end_chars_ = u".!?。！？۔؟।…";

  icu::UnicodeString trailing_pause_pattern_ = u"[\\s,،:;\\-]+$";
  icu::UnicodeString stray_squote_pattern_ = u"(?<!\\w)'|'(?!\\w)";

  icu::UnicodeString acronym_pattern_ = u"(?:[a-zA-Z]\\.){2,}";
  icu::UnicodeString hyphenated_pattern_ = u"\\w+(?:-\\w+)+";

  icu::UnicodeString punct_cleaner_pattern_ = DefaultPunctCleanerPattern();
  static icu::UnicodeString DefaultPunctCleanerPattern() {
    return u"([\\.,!\\?\\-:;—]*)(([^!\\.,\\?\\-:;—]+[.,]{0,1})+)([\\.,!\\?\\-:;\"—]*)";
  }

  icu::UnicodeString acronym_no_period_pattern_ = u"(?:[A-Z]){2,}";

  virtual void FinalizeSetup();

  virtual icu::UnicodeString UpperRunClass() const;

  virtual icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const = 0;
  virtual icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const = 0;
  virtual icu::UnicodeString Speller(const icu::UnicodeString& input) const = 0;

  virtual icu::UnicodeString Frontend(const icu::UnicodeString& text) const;

  virtual icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const;

  icu::UnicodeString ExpandSigns(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandYearRanges(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString ExpandAbbreviations(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString Dehyphen(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString ExpandRomanNumerals(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString ExpandFractions(const icu::UnicodeString& text) const;

  icu::UnicodeString ExpandFractionTable(const icu::UnicodeString& text) const;

  const icu::UnicodeString* FindFraction(const icu::UnicodeString& key) const;

  const std::vector<std::pair<IcuRegex, icu::UnicodeString>>* abbreviations_ = nullptr;
  const std::vector<std::pair<IcuRegex, icu::UnicodeString>>* shortenings_ = nullptr;

  std::map<icu::UnicodeString, icu::UnicodeString> acronyms_;

  static std::map<std::string, std::vector<std::string>> LookupDictionary(
      const std::string& ipa_dict_path);
  static std::set<std::string> LoadProfanity(const std::string& profanity_path);

  static std::map<icu::UnicodeString, icu::UnicodeString> AcronymsDict(
      const std::string& base_acronyms_path, const std::string& language_acronyms_path);

  virtual icu::UnicodeString NormaliseQuotes(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString SlashToDisjunction(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString BracketsToPause(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString StripProblemPunctuation(const icu::UnicodeString& text) const;
  virtual icu::UnicodeString ApplySentenceFinal(const icu::UnicodeString& result) const;
  icu::UnicodeString ExpandHashtagNumbers(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandVersionNumbers(const icu::UnicodeString& text) const;
  static icu::UnicodeString TransliterateForeignAccents(const icu::UnicodeString& text,
                                                          const icu::UnicodeString& keep = {});
  bool IsRomanNumeral(const icu::UnicodeString& input) const;

  std::unique_ptr<Utils> utils_;

 private:

  icu::UnicodeString ApplyFrontend(const icu::UnicodeString& text) const;

  static std::set<icu::UnicodeString> DefaultCapsWordSkip();
  static icu::UnicodeString DefaultQuotePauseChars();
  static icu::UnicodeString DefaultBracketPauseChars();

  icu::UnicodeString DelimPausePattern() const;

  std::unique_ptr<IcuRegex> delim_pause_re_;
  std::unique_ptr<IcuRegex> stray_squote_re_;
  std::unique_ptr<IcuRegex> delim_with_space_re_;
  std::unique_ptr<IcuRegex> collapse_pause_re_;
  std::unique_ptr<IcuRegex> leading_pause_re_;
  std::unique_ptr<IcuRegex> punct_cleaner_re_;
  std::unique_ptr<IcuRegex> acronym_no_period_re_;
  std::unique_ptr<IcuRegex> acronym_re_;
  std::unique_ptr<IcuRegex> hyphenated_re_;
  std::unique_ptr<IcuRegex> trailing_pause_re_;
  std::unique_ptr<IcuRegex> acronym_hyphen_re_;
  icu::UnicodeString upper_run_class_;
  std::vector<std::unique_ptr<IcuRegex>> fraction_res_;

  static icu::UnicodeString EscapeRegexLiteral(const icu::UnicodeString& literal);

  static const IcuRegex& RepeatedPunctRe();
  static const IcuRegex& RomanTokenRe();
  static const std::set<icu::UnicodeString>& RomanDenylist();
  static const IcuRegex& RomanValidatorRe();
  static const std::set<icu::UnicodeString>& RomanAcronymDenylist();
  bool IsSentenceEndChar(UChar32 c) const;
};

}
