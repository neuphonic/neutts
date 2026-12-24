#include "normaliser/korean/resources/Telephone.h"

#include <array>
#include <vector>

#include "normaliser/korean/resources/PyRegex.h"

namespace normaliser::korean {

namespace {

icu::UnicodeString Digits(const icu::UnicodeString& s) {
  static const std::array<const char16_t*, 10> kPhone = {u"공", u"일", u"이", u"삼", u"사",
                                                         u"오", u"육", u"칠", u"팔", u"구"};
  icu::UnicodeString out;
  bool first = true;
  for (int32_t i = 0; i < s.length(); ++i) {
    UChar c = s[i];
    if (c < u'0' || c > u'9') continue;
    if (!first) out += u" ";
    out += kPhone[static_cast<size_t>(c - u'0')];
    first = false;
  }
  return out;
}

}

KoreanTelephone::KoreanTelephone()
    : cc_dash_re_(py::Compile(u"(\\+[0-9]{1,3})-([0-9])")),
      phone_re_(py::Compile(
          u"(\\+[0-9]{1,3}[\\s]*)?"
          u"(\\([0-9]{2,4}\\)[\\s\\-\\.]*"
          u"|[0-9]{1,4}[\\-\\.])"
          u"[0-9]{3,4}"
          u"[\\-\\.\\s]"
          u"[0-9]{4}")),
      service_phone_re_(py::Compile(u"\\b(1[5-9][0-9]{2})[\\-\\.]([0-9]{4})(?!\\d)")),
      intl_bare_phone_re_(py::Compile(u"\\+([0-9]{1,3})([0-9]{6,12})\\b")),
      cc_prefix_re_(py::Compile(u"^\\+([0-9]{1,3})")),
      split_re_(py::Compile(u"[\\-\\.\\s\\(\\)]+")) {}

icu::UnicodeString KoreanTelephone::ExpandPhoneNumberMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString raw = py::Strip(py::Group(m, 0));

  icu::UnicodeString cc;
  bool hasCc = false;
  int32_t ccEnd = 0;
  {
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> mm(cc_prefix_re_.Pattern().matcher(raw, status));
    if (U_SUCCESS(status) && mm->lookingAt(status) && U_SUCCESS(status)) {
      hasCc = true;
      cc = py::Group(*mm, 1);
      ccEnd = mm->end(status);
    }
  }

  icu::UnicodeString partsStr = py::Strip(icu::UnicodeString(raw, ccEnd));

  std::vector<icu::UnicodeString> groups;
  {
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> sm(split_re_.Pattern().matcher(partsStr, status));
    int32_t last = 0;
    while (sm->find(status) && U_SUCCESS(status)) {
      int32_t s = sm->start(status), e = sm->end(status);
      if (s > last) groups.emplace_back(partsStr, last, s - last);
      last = e;
    }
    if (last < partsStr.length()) groups.emplace_back(partsStr, last);
  }

  icu::UnicodeString out;
  bool first = true;
  auto push = [&](const icu::UnicodeString& piece) {
    if (!first) out += u" ";
    out += piece;
    first = false;
  };
  if (hasCc) push(icu::UnicodeString(u"플러스 ") + Digits(cc));
  for (const auto& g : groups) push(Digits(g));
  return out;
}

std::string KoreanTelephone::ExpandPhone(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = cc_dash_re_.ReplaceAll(t, u"$1 $2");
  t = service_phone_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return Digits(py::Group(m, 1)) + u" " + Digits(py::Group(m, 2));
  });
  t = phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPhoneNumberMatch(m); });
  t = intl_bare_phone_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return icu::UnicodeString(u"플러스 ") + Digits(py::Group(m, 1) + py::Group(m, 2));
  });
  return ToUtf8(t);
}

}
