#pragma once

#include <map>
#include <string>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::korean {

class KoreanElectronic : public normaliser::Electronic {
 public:
  KoreanElectronic();
  std::string ExpandUrl(const std::string& text) const override;

 private:
  std::map<icu::UnicodeString, icu::UnicodeString> url_prefix_dict_;
  std::map<icu::UnicodeString, icu::UnicodeString> url_suffix_dict_;
  IcuRegex flexible_url_re_;
  IcuRegex url_re_;

  icu::UnicodeString ExpandDomainParts(const std::vector<icu::UnicodeString>& parts) const;
};

}
