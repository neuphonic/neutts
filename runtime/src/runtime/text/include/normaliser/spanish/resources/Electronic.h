#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::spanish {

class SpanishElectronic : public normaliser::Electronic {
 public:
  SpanishElectronic();

  std::string ExpandUrl(const std::string& text) const override;

 private:

  static constexpr const char* kDotWord = "punto";

  std::unordered_map<std::string, std::string> url_prefix_dict_;
  std::unordered_map<std::string, std::string> url_suffix_dict_;

  IcuRegex flexible_url_re_;
  IcuRegex url_re_;

  std::string ExpandDomainParts(const std::vector<std::string>& parts) const;

  icu::UnicodeString ExpandFlexibleUrlMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandUrlMatch(icu::RegexMatcher& m) const;
};

}
