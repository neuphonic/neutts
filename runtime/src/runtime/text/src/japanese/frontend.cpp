#include "normaliser/japanese/normalise.h"
#include "normaliser/frontend/JaFrontend.h"

namespace normaliser::japanese {

icu::UnicodeString JapaneseNormaliser::Frontend(const icu::UnicodeString& text) const {
  static const frontend::JaFrontend ja;
  return FromUtf8(ja(ToUtf8(text)));
}

}
