#include "normaliser/chinese/normalise.h"
#include "normaliser/frontend/ZhFrontend.h"

namespace normaliser::chinese {

icu::UnicodeString ChineseNormaliser::Frontend(const icu::UnicodeString& text) const {
  static const frontend::ZhFrontend zh;
  return FromUtf8(zh(ToUtf8(text)));
}

}
