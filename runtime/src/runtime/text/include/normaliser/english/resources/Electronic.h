#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::english {

class EnglishElectronic : public normaliser::Electronic {
 public:
  EnglishElectronic();

  std::string ExpandUrl(const std::string& text) const override;

 private:
  std::unordered_map<std::string, std::string> url_prefix_dict_;
  std::unordered_map<std::string, std::string> url_suffix_dict_;

  IcuRegex flexible_url_re_;
  IcuRegex url_re_;
  IcuRegex email_re_;
  IcuRegex hashtag_re_;
  IcuRegex mention_re_;
  IcuRegex win_path_re_;
  IcuRegex url_with_path_re_;
  IcuRegex couk_re_;

  static std::string SpellWord(const std::string& word);
  static std::string SpeakMarks(const std::string& label);
  static bool ShouldSpellLabel(const std::string& label);
  std::string ExpandDomainParts(const std::vector<std::string>& parts) const;

  icu::UnicodeString ExpandFlexibleUrlMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandUrlMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandEmailMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandWinPathMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandUrlWithPathMatch(icu::RegexMatcher& m) const;
};

}
