#pragma once

#include "normaliser/base/LightNormaliser.h"

namespace normaliser::italian {

class ItalianNormaliser : public LightNormaliser {
 public:
  ItalianNormaliser();

 protected:
  icu::UnicodeString Cardinal(const std::string& n) const override;
  icu::UnicodeString DigitWord(const icu::UnicodeString& d) const override;
  icu::UnicodeString ExpandNumbers(const icu::UnicodeString& text) const override;

 private:
  icu::UnicodeString Ordinal(const std::string& n, bool feminine) const;
};

}
