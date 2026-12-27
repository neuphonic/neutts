#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::korean {

class KoreanDate : public normaliser::Date {
 public:
  KoreanDate();
  std::string ExpandDate(const std::string& text) const override;

  std::string ExpandMonth(const std::string& text) const override { return text; }

  std::string ExpandDecade(const std::string& text) const override;

 private:
  IcuRegex iso_re_;
  IcuRegex dmy_re_;
  IcuRegex korean_full_re_;
  IcuRegex md_re_;
  IcuRegex year_re_;
  IcuRegex month_only_re_;
};

}
