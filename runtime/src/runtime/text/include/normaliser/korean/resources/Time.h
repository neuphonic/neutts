#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::korean {

class KoreanTime : public normaliser::Time {
 public:
  KoreanTime();
  std::string Normalise(const std::string& text) const override;

 private:
  IcuRegex time_re_;
  IcuRegex time_no_ampm_re_;
  IcuRegex hour_only_re_;
  IcuRegex hour_min_re_;
};

}
