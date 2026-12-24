#include "normaliser/english/resources/WrittenForms.h"

#include <stdexcept>

#include "EnglishTables.h"
#include "normaliser/base/PyUnicode.h"

namespace normaliser::english {

namespace {

using icu::UnicodeString;

UnicodeString Group(icu::RegexMatcher& m, int g) {
  UErrorCode status = U_ZERO_ERROR;
  return m.group(g, status);
}

UnicodeString Whole(icu::RegexMatcher& m) {
  UErrorCode status = U_ZERO_ERROR;
  return m.group(status);
}

bool Participated(icu::RegexMatcher& m, int g) {
  UErrorCode status = U_ZERO_ERROR;
  return m.start(g, status) >= 0;
}

int32_t Start(icu::RegexMatcher& m) {
  UErrorCode status = U_ZERO_ERROR;
  return m.start(status);
}

int32_t End(icu::RegexMatcher& m) {
  UErrorCode status = U_ZERO_ERROR;
  return m.end(status);
}

bool InSlice(const IcuRegex& re, const UnicodeString& text, int32_t start, int32_t end, bool match) {
  UErrorCode s = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> m(const_cast<icu::RegexPattern&>(re.Pattern()).matcher(text, s));
  if (U_FAILURE(s)) throw std::runtime_error("InSlice: matcher failed");
  m->region(start, end, s);
  bool r = match ? m->lookingAt(s) : m->find(s);
  return U_SUCCESS(s) && r;
}
bool Search(const IcuRegex& re, const UnicodeString& text) { return InSlice(re, text, 0, text.length(), false); }

bool Has(const UnicodeString& t, UChar c) { return t.indexOf(c) >= 0; }

bool HasAsciiDigit(const UnicodeString& t) {
  for (int32_t i = 0; i < t.length(); ++i) {
    if (t[i] >= u'0' && t[i] <= u'9') return true;
  }
  return false;
}

int ToInt(const UnicodeString& s) { return std::stoi(ToUtf8(s)); }
UnicodeString Str(int n) { return FromUtf8(std::to_string(n)); }

UnicodeString Count(int n, const char16_t* unit) {
  UnicodeString out = Str(n) + u" " + unit;
  if (n != 1) out += u's';
  return out;
}

UnicodeString Letters(const UnicodeString& s) {
  UnicodeString up = py::Upper(s), out;
  for (int32_t i = 0; i < up.length(); ++i) {
    if (i) out += u' ';
    out += up[i];
  }
  return out;
}

struct Patterns {
  IcuRegex score_cue = tables::Compile(tables::kWfScoreCueRe);
  IcuRegex short_range = tables::Compile(tables::kWfShortRangeRe);
  IcuRegex counted = tables::Compile(tables::kWfCountedRe);
  IcuRegex not_range_after = tables::Compile(tables::kWfNotRangeAfterRe);
  IcuRegex not_range_before = tables::Compile(tables::kWfNotRangeBeforeRe);
  IcuRegex hours_before = tables::Compile(tables::kWfHoursBeforeRe);
  IcuRegex hours_after = tables::Compile(tables::kWfHoursAfterRe);
  IcuRegex year_range = tables::Compile(tables::kWfYearRangeRe);
  IcuRegex id_before = tables::Compile(tables::kWfIdBeforeRe);
  IcuRegex month_before = tables::Compile(tables::kWfMonthBeforeRe);
  IcuRegex day_range = tables::Compile(tables::kWfDayRangeRe);
  IcuRegex between = tables::Compile(tables::kWfBetweenRe);
  IcuRegex dotted_time = tables::Compile(tables::kWfDottedTimeRe);
  IcuRegex not_clock = tables::Compile(tables::kWfNotClockRe);
  IcuRegex after_midnight = tables::Compile(tables::kWfAfterMidnightRe);
  IcuRegex dotted_window = tables::Compile(tables::kWfDottedWindowRe);
  IcuRegex window_cue = tables::Compile(tables::kWfWindowCueRe);
  IcuRegex expiry = tables::Compile(tables::kWfExpiryRe);
  IcuRegex card = tables::Compile(tables::kWfCardRe);
  IcuRegex hours_minutes = tables::Compile(tables::kWfHoursMinutesRe);
  IcuRegex hours_only = tables::Compile(tables::kWfHoursOnlyRe);
  IcuRegex duration = tables::Compile(tables::kWfDurationRe);
  IcuRegex clock = tables::Compile(tables::kWfClockRe);
  IcuRegex clock_dash = tables::Compile(tables::kWfClockDashRe);
  IcuRegex length_after = tables::Compile(tables::kWfLengthAfterRe);
  IcuRegex label_hash = tables::Compile(tables::kWfLabelHashRe);
  IcuRegex v = tables::Compile(tables::kWfVRe);
  IcuRegex version = tables::Compile(tables::kWfVersionRe);
  IcuRegex big = tables::Compile(tables::kWfBigRe);
  IcuRegex bare_bn = tables::Compile(tables::kWfBareBnRe);
  IcuRegex dollar = tables::Compile(tables::kWfDollarRe);
  IcuRegex cent = tables::Compile(tables::kWfCentRe);
  IcuRegex one_decimal = tables::Compile(tables::kWfOneDecimalRe);
  IcuRegex shared_big = tables::Compile(tables::kWfSharedBigRe);
  IcuRegex scale = tables::Compile(tables::kWfScaleRe);
  IcuRegex meters = tables::Compile(tables::kWfMetersRe);
  IcuRegex volume = tables::Compile(tables::kWfVolumeRe);
  IcuRegex established = tables::Compile(tables::kWfEstablishedRe);
  IcuRegex estimated = tables::Compile(tables::kWfEstimatedRe);
  IcuRegex po = tables::Compile(tables::kWfPoRe);
  IcuRegex code_cue = tables::Compile(tables::kWfCodeCueRe);
  IcuRegex word_code = tables::Compile(tables::kWfWordCodeRe);
  IcuRegex not_word = tables::Compile(tables::kWfNotWordRe);
  IcuRegex file = tables::Compile(tables::kWfFileRe);
};
const Patterns& P() {
  static const Patterns p;
  return p;
}

template <size_t N>
const char16_t* Lookup(const tables::StringPair (&pairs)[N], const UnicodeString& key) {
  for (const auto& p : pairs) {
    if (key == p.a) return p.b;
  }
  return nullptr;
}

UnicodeString DigitGroups(const UnicodeString& s) {
  UnicodeString out;
  for (int32_t i = 0; i < s.length(); ++i) {
    if (s[i] == u' ' || s[i] == u'-') {
      out += u", ";
      continue;
    }
    if (i && s[i - 1] != u' ' && s[i - 1] != u'-') out += u' ';
    out += tables::kCtxDigitWords[s[i] - u'0'];
  }
  return out;
}

UnicodeString Number(int n) {
  if (n < 10) return tables::kCtxDigitWords[n];
  if (n < 20) return tables::kWfTeens[n - 10];
  UnicodeString out = tables::kWfTens[n / 10];
  if (n % 10) out += UnicodeString(u" ") + tables::kCtxDigitWords[n % 10];
  return out;
}

UnicodeString ClockPart(const UnicodeString& s) {
  if (s == u"00") return u"oh oh";
  return (s[0] == u'0' ? u"oh " : u"") + Number(ToInt(s));
}

UnicodeString Ordinal(int n) {
  const int d = n / 10 == 1 ? 0 : n % 10;
  return Str(n) + (d == 1 ? u"st" : d == 2 ? u"nd" : d == 3 ? u"rd" : u"th");
}

UnicodeString Magnitude(const UnicodeString& unit) {
  const char16_t* word = Lookup(tables::kWfShortUnit, py::Lower(unit));
  return word ? UnicodeString(word) : unit;
}

UnicodeString Extension(icu::RegexMatcher& m) {
  const UnicodeString e = Group(m, 1);
  const char16_t* word = Lookup(tables::kWfExtWords, e);
  return u" dot " + (word ? UnicodeString(word) : Letters(e));
}

bool TokenHasAt(const UnicodeString& t, int32_t start, int32_t end) {
  int32_t from = t.lastIndexOf(u' ', 0, start) + 1, to = t.indexOf(u' ', end);
  if (to < 0) to = t.length();
  return t.indexOf(u'@', from, to - from) >= 0;
}

}

EnglishWrittenForms::EnglishWrittenForms(const std::string& locale) {
  UnicodeString l = py::Lower(FromUtf8(locale));
  l.findAndReplace(u"_", u"-");
  gb_ = l == u"en-gb";
  P();
}

UnicodeString EnglishWrittenForms::operator()(const UnicodeString& in) const {
  UnicodeString text = in;
  if (Has(text, u'-') || Has(text, u'–')) text = P().between.ReplaceAll(text, u"$1 and ");
  if (gb_) text = British(text);
  const bool digits = HasAsciiDigit(text);
  if (digits) {
    text = Money(Ranges(Versions(Times(text))));
    if (Has(text, u':')) text = P().scale.ReplaceAll(text, u"$1 to $2");
    if (Has(text, u',')) {
      text = P().meters.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
        return Group(m, 1) + (Participated(m, 2) ? u" meter" + Group(m, 2) : UnicodeString(u" meters"));
      });
    }
  }
  if (text.indexOf(u"ol.") >= 0) {
    text = P().volume.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> UnicodeString {
      return Group(m, 1) == u"V" ? u"Volume" : u"volume";
    });
  }
  if (text.indexOf(u"st") >= 0) {
    if (digits) {
      text = P().established.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> UnicodeString {
        return Group(m, 1) == u"E" ? u"Established" : u"established";
      });
    }
    text = P().estimated.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> UnicodeString {
      return Group(m, 1) == u"E" ? u"Estimated" : u"estimated";
    });
  }
  if (digits) {
    if (text.indexOf(u"PO") >= 0) {
      text = P().po.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
        return UnicodeString(Group(m, 1).isEmpty() ? u"P O " : u"P O number ") + DigitGroups(Group(m, 2));
      });
    }
    if (Has(text, u'-') && Search(P().code_cue, text)) {
      text = P().word_code.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> UnicodeString {
        UnicodeString word = Group(m, 1);
        if (Search(P().not_word, word)) return Whole(m);
        return py::Lower(word) + u" " + Group(m, 2);
      });
    }
  }

  if (!Has(text, u'.') || Has(text, u'\\')) return text;
  return P().file.ReplaceAllFn(text, [&text](icu::RegexMatcher& m) -> UnicodeString {
    return TokenHasAt(text, Start(m), End(m)) ? Whole(m) : Extension(m);
  });
}

UnicodeString EnglishWrittenForms::British(const UnicodeString& in) const {
  UnicodeString text = in;
  text.findAndReplace(u"i.e.", u"I E");
  text.findAndReplace(u"e.g.", u"E G");
  if (!HasAsciiDigit(text)) return Has(text, u'#') ? P().label_hash.ReplaceAll(text, u"$1 ") : text;
  if (Has(text, u'.')) text = P().v.ReplaceAll(text, u"V ");
  if (Has(text, u'#')) text = P().label_hash.ReplaceAll(text, u"$1 ");
  if (!Has(text, u':')) return text;
  text = P().duration.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    return Group(m, 1) + Str(ToInt(Group(m, 2))) + u" " + ClockPart(Group(m, 3)) + u" " + ClockPart(Group(m, 4));
  });
  const UnicodeString spread = P().clock_dash.ReplaceAll(text, u"$1 to ");
  bool afternoon = false;
  P().clock.ReplaceAllFn(spread, [&afternoon](icu::RegexMatcher& m) {
    afternoon = afternoon || ToInt(Group(m, 1)) >= 13;
    return Whole(m);
  });
  if (!afternoon || Search(P().not_clock, text)) return text;
  return P().clock.ReplaceAllFn(spread, [&spread](icu::RegexMatcher& m) -> UnicodeString {
    const UnicodeString h = Group(m, 1);
    if (Group(m, 2) != u"00" || ToInt(h) == 0 || InSlice(P().length_after, spread, End(m), spread.length(), true)) {
      return Whole(m);
    }
    return (h[0] == u'0' ? u"oh " : u"") + Number(ToInt(h)) + u" hundred";
  });
}

UnicodeString EnglishWrittenForms::Times(const UnicodeString& in) const {
  UnicodeString text = in;
  if (Has(text, u'.')) {
    text = P().dotted_time.ReplaceAll(text, u"$1:$2");
    if (Search(P().window_cue, text)) {
      text = P().dotted_window.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
        const UnicodeString sep = Group(m, 3);
        return Group(m, 1) + u":" + Group(m, 2) + (py::StrIsAlpha(py::Strip(sep)) ? sep : UnicodeString(u" to ")) +
               Group(m, 4) + u":" + Group(m, 5);
      });
    }
  }
  if (Has(text, u'/')) {
    const bool card = Search(P().card, text);
    text = P().expiry.ReplaceAllFn(text, [card](icu::RegexMatcher& m) -> UnicodeString {
      const int year = ToInt(Group(m, 3));
      if (!card && year <= 31) return Whole(m);
      return Group(m, 1) + ClockPart(Group(m, 2)) + u" " + Number(year);
    });
  }
  if (Has(text, u':')) {
    text = P().duration.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
      UnicodeString parts[3];
      int n = 0;
      const char16_t* units[] = {u"hour", u"minute", u"second"};
      for (int i = 0; i < 3; ++i) {
        if (int v = ToInt(Group(m, i + 2))) parts[n++] = Count(v, units[i]);
      }
      if (!n) return Whole(m);
      UnicodeString out = Group(m, 1);
      for (int i = 0; i < n; ++i) {
        if (i) out += i == n - 1 ? u" and " : u", ";
        out += parts[i];
      }
      return out;
    });
  }
  if (Has(text, u'h')) {
    text = P().hours_minutes.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
      return Count(ToInt(Group(m, 1)), u"hour") + u" " +
             (Participated(m, 2) ? Count(ToInt(Group(m, 2)), u"minute") : Str(ToInt(Group(m, 3))));
    });
    text = P().hours_only.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
      if (Participated(m, 2)) return Group(m, 1) + u" hour" + Group(m, 2);
      return Count(ToInt(Group(m, 1)), u"hour");
    });
  }
  if (gb_ || text.indexOf(u"00:") < 0 || Search(P().not_clock, text)) return text;
  return P().after_midnight.ReplaceAll(text, u"12:$1 AM");
}

UnicodeString EnglishWrittenForms::Versions(const UnicodeString& text) const {
  if (!Has(text, u'.')) return text;
  return P().version.ReplaceAllFn(text, [](icu::RegexMatcher& m) {

    const UnicodeString number = Group(m, 2);

    static const IcuRegex date = py::CompileRegex(u"(?:0?[1-9]|[12][0-9]|3[01])\\.(?:0?[1-9]|1[0-2])\\.[0-9]{4}");
    const UnicodeString trigger = py::Lower(Group(m, 1));
    if ((trigger.startsWith(u"release") || trigger.startsWith(u"build")) && date.FindAll(number).size() == 1 &&
        date.FindAll(number)[0] == number) {
      return Whole(m);
    }
    UnicodeString out = Group(m, 1);
    for (int32_t from = 0, to; from <= number.length(); from = to + 1) {
      to = number.indexOf(u'.', from);
      if (to < 0) to = number.length();
      const UnicodeString part(number, from, to - from);
      if (from) out += u" point ";
      out += part.length() == 3 && !part.endsWith(u"00") ? DigitGroups(part) : part;
    }
    if (Participated(m, 3)) out += u" " + UnicodeString(Group(m, 3), 1);
    return out;
  });
}

UnicodeString EnglishWrittenForms::Ranges(const UnicodeString& in) const {
  if (!Has(in, u'-') && !Has(in, u'–')) return in;
  const UnicodeString days = P().day_range.ReplaceAllFn(in, [](icu::RegexMatcher& m) -> UnicodeString {
    const int a = ToInt(Group(m, 1)), b = ToInt(Group(m, 2));
    return a < b ? Ordinal(a) + u" to " + Ordinal(b) + u" of " : Whole(m);
  });
  UnicodeString text = P().short_range.ReplaceAllFn(days, [&days](icu::RegexMatcher& m) -> UnicodeString {
    const int a = ToInt(Group(m, 1)), b = ToInt(Group(m, 2));
    const int32_t start = Start(m), end = End(m);
    auto before = [&](const IcuRegex& re) { return InSlice(re, days, 0, start, false); };
    auto after = [&](const IcuRegex& re) { return InSlice(re, days, end, days.length(), true); };
    const bool hours = (a == 9 && b == 5) || (a >= 7 && b <= 6 && (before(P().hours_before) || after(P().hours_after)));
    if (!(a < b || hours) || (Search(P().score_cue, days) && !after(P().counted)) || before(P().id_before) ||
        before(P().month_before) || before(P().not_range_before) || after(P().not_range_after)) {
      return Whole(m);
    }
    return Str(a) + u" to " + Str(b);
  });
  const UnicodeString src = text;
  return P().year_range.ReplaceAllFn(src, [&src](icu::RegexMatcher& m) -> UnicodeString {
    if (ToInt(Group(m, 1)) >= ToInt(Group(m, 2)) || InSlice(P().id_before, src, 0, Start(m), false)) return Whole(m);
    return Group(m, 1) + u" to " + Group(m, 2);
  });
}

UnicodeString EnglishWrittenForms::Money(const UnicodeString& in) const {
  UnicodeString text = in;
  const bool dollar = Has(text, u'$');
  if (dollar) {
    text = P().dollar.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
      const UnicodeString name = Lookup(tables::kWfDollars, Group(m, 1)), whole = Group(m, 2), cents = Group(m, 3);
      if (Participated(m, 4)) {
        UnicodeString out = whole;
        if (!cents.isEmpty()) out += u"." + cents;
        return out + u" " + Magnitude(Group(m, 4)) + u" " + name + u" dollars";
      }
      UnicodeString out = whole + u" " + name + (whole == u"1" ? u" dollar" : u" dollars");
      const int n = cents.isEmpty() ? 0 : ToInt(UnicodeString(cents + u"0", 0, 2));
      if (n) out += u", and " + Count(n, u"cent");
      return out;
    });
  }
  if (Has(text, u'n') || Has(text, u'N')) {
    text = P().big.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return Group(m, 1) + u" " + Magnitude(Group(m, 2)); });
    text = P().bare_bn.ReplaceAll(text, u" billion");
  }
  if (Has(text, u'¢')) {
    text = P().cent.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
      const bool one = Group(m, 1) == u"1" || Participated(m, 2);
      return Group(m, 1) + (one ? u" cent" : u" cents") + Group(m, 2);
    });
  }
  if (!dollar && !Has(text, u'£') && !Has(text, u'€')) return text;
  text = P().shared_big.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> UnicodeString {
    if (std::stod(ToUtf8(Group(m, 2))) >= std::stod(ToUtf8(Group(m, 4)))) return Whole(m);
    const UnicodeString sep = Group(m, 3);
    return Group(m, 2) + (py::StrIsAlpha(py::Strip(sep)) ? sep : UnicodeString(u" to ")) + Group(m, 1) + Group(m, 4);
  });
  return P().one_decimal.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return Group(m, 1) + u"0"; });
}

}
