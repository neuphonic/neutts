#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::chinese {

class ChineseTime : public normaliser::Time {
 public:
  ChineseTime();

  std::string Normalise(const std::string& text) const override;

 private:
  IcuRegex ampm_re_;
  IcuRegex time_re_;
  IcuRegex cn_time_arabic_re_;
  IcuRegex cn_shi_fen_re_;
  IcuRegex cn_shi_re_;

  static icu::UnicodeString ExpandHm(int hour, int minute);

  icu::UnicodeString ExpandAmpmMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTimeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandCnTimeArabicMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandCnShiFenMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandCnShiMatch(icu::RegexMatcher& m) const;
};

}
