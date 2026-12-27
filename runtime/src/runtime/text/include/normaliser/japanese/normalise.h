#pragma once

#include <string>

#include "normaliser/base/Normaliser.h"

namespace normaliser::japanese {

class JapaneseNormaliser : public normaliser::Normaliser {
 public:
  JapaneseNormaliser();

  std::string operator()(const std::string& input) const override;

 protected:

  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;

  icu::UnicodeString Frontend(const icu::UnicodeString& text) const override;

 private:

  icu::UnicodeString Preprocess(const icu::UnicodeString& text) const;
};

}
