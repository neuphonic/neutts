#include "normaliser/english/resources/Date.h"

#include <stdexcept>

#include "EnglishTables.h"
#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/IcuNumber.h"

namespace normaliser::english {

namespace {

icu::UnicodeString Group(icu::RegexMatcher& m, int g) {
  UErrorCode status = U_ZERO_ERROR;
  return m.group(g, status);
}

icu::UnicodeString Whole(icu::RegexMatcher& m) {
  UErrorCode status = U_ZERO_ERROR;
  return m.group(status);
}

icu::UnicodeString CapMonth(const icu::UnicodeString& month) { return py::Capitalize(month); }

const char* DecadeOrdinalWord(int decade_val) {
  switch (decade_val) {
    case 0: return "zeroth";
    case 10: return "tenth";
    case 20: return "twentieth";
    case 30: return "thirtieth";
    case 40: return "fortieth";
    case 50: return "fiftieth";
    case 60: return "sixtieth";
    case 70: return "seventieth";
    case 80: return "eightieth";
    case 90: return "ninetieth";
    default: return "";
  }
}

bool IsGb(const std::string& locale) {
  icu::UnicodeString l = py::Lower(FromUtf8(locale));
  l.findAndReplace(u"_", u"-");
  return l == u"en-gb";
}

int GroupNumber(const IcuRegex& re, const char* name) {
  UErrorCode status = U_ZERO_ERROR;
  int n = re.Pattern().groupNumberFromName(name, -1, status);
  if (U_FAILURE(status)) throw std::runtime_error(std::string("no group ") + name);
  return n;
}

constexpr char16_t kMonthsAll[] =
    u"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept|Oct|Nov|Dec|jan|feb|mar|apr|may|jun|jul|aug|sept|"
    u"oct|nov|dec|January|February|March|April|May|June|July|August|September|October|"
    u"November|December|january|february|march|april|may|june|july|august|september|october|"
    u"november|december";

}

EnglishDate::EnglishDate(const std::string& locale)
    : gb_(IsGb(locale)),
      decade_re_(py::CompileRegex(u"(')?(\\d{2})?(\\d)0('?s)\\b")),
      day_month_re_(py::CompileRegex(
          u"(?<![0-9])([0-9]{1,2}) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept|Oct|Nov|Dec|jan|feb|mar|apr|may|"
          u"jun|jul|aug|sept|oct|nov|dec|January|February|March|April|May|June|July|August|"
          u"September|October|November|December|january|february|march|april|may|june|july|august|"
          u"september|october|november|december)(\\b|\\.|,|$)")),
      month_day_re_(py::CompileRegex(
          u"\\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept|Oct|Nov|Dec|jan|feb|mar|apr|may|jun|jul|"
          u"aug|sept|oct|nov|dec|January|February|March|April|May|June|July|August|September|"
          u"October|November|December|january|february|march|april|may|june|july|august|september|"
          u"october|november|december) ([0-9]{1,2})(?![0-9])")),
      month_day_year_re_(py::CompileRegex(icu::UnicodeString(u"\\b(") + kMonthsAll +
                                          u") ([0-9]{1,2})(?:[\\s\\-\\/])([0-9]{4}|[0-9]{2}|[0-9]{0})")),
      day_month_year_re_(py::CompileRegex(icu::UnicodeString(u"\\b([0-9]{1,2}) (") + kMonthsAll +
                                          u")(?:[\\s\\-\\/])([0-9]{4}|[0-9]{2}|[0-9]{0})")),
      year_month_day_re_(py::CompileRegex(icu::UnicodeString(u"\\b([0-9]{1,4})(?:[\\s\\-\\/])(") +
                                          kMonthsAll + u")(?:[\\s\\-\\/])([0-9]{1,2})")),
      year_month_day_numerical_re_(
          py::CompileRegex(u"\\b([0-9]{4})[\\.\\-\\/]([0-9]{1,2})[\\.\\-\\/]([0-9]{1,2})")),
      month_day_year_numerical_re_(py::CompileRegex(
          u"\\b(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12)[\\.\\-\\/]([0-9]{1,2})"
          u"[\\.\\-\\/]([0-9]{4}|[0-9]{2})")),
      day_month_year_numerical_re_(py::CompileRegex(
          u"\\b([0-9]{1,2})[\\.\\-\\/](1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12)"
          u"[\\.\\-\\/]([0-9]{4}|[0-9]{2})")),
      month_day_range_re_(tables::Compile(tables::kMonthDayRangeRe)),
      month_to_month_re_(tables::Compile(tables::kMonthToMonthRe)) {
  month_day_range_month_ = GroupNumber(month_day_range_re_, "month");
  month_day_range_d1_ = GroupNumber(month_day_range_re_, "d1");
  month_day_range_d2_ = GroupNumber(month_day_range_re_, "d2");
  month_number_dict_ = {
      {"1", "january"}, {"01", "january"}, {"2", "february"}, {"02", "february"},
      {"3", "march"}, {"03", "march"}, {"4", "april"}, {"04", "april"},
      {"5", "may"}, {"05", "may"}, {"6", "june"}, {"06", "june"},
      {"7", "july"}, {"07", "july"}, {"8", "august"}, {"08", "august"},
      {"9", "september"}, {"09", "september"}, {"10", "october"}, {"11", "november"},
      {"12", "december"},
  };
  month_dict_ = {
      {"jan", "january"}, {"feb", "february"}, {"mar", "march"}, {"apr", "april"},
      {"may", "may"}, {"jun", "june"}, {"jul", "july"}, {"aug", "august"},
      {"sep", "september"}, {"sept", "september"}, {"oct", "october"}, {"nov", "november"},
      {"dec", "december"}, {"january", "january"}, {"february", "february"},
      {"march", "march"}, {"april", "april"}, {"june", "june"}, {"july", "july"},
      {"august", "august"}, {"september", "september"}, {"october", "october"},
      {"november", "november"}, {"december", "december"},
  };
}

icu::UnicodeString EnglishDate::MonthWord(const icu::UnicodeString& raw) const {
  return CapMonth(FromUtf8(month_dict_.at(ToUtf8(py::Lower(raw)))));
}

icu::UnicodeString EnglishDate::OrdinalDay(const icu::UnicodeString& day) const {
  return FromUtf8(utils_.ExpandOrdinal(utils_.ConvertNumberToOrdinal(ToUtf8(day))));
}

void EnglishDate::ExpandDateParts(icu::RegexMatcher& m, int dayG, int monthG, int yearG,
                                  icu::UnicodeString* day, icu::UnicodeString* month,
                                  icu::UnicodeString* year) const {
  icu::UnicodeString monthRaw = Group(m, monthG);
  *year = FromUtf8(utils_.ExpandNumber(ToUtf8(Group(m, yearG))));
  auto it = month_number_dict_.find(ToUtf8(monthRaw));
  *month = CapMonth(it != month_number_dict_.end() ? FromUtf8(it->second) : py::Lower(monthRaw));
  *day = OrdinalDay(Group(m, dayG));
}

icu::UnicodeString EnglishDate::MonthDayYear(icu::RegexMatcher& m, int dayG, int monthG, int yearG) const {
  icu::UnicodeString day, month, year;
  ExpandDateParts(m, dayG, monthG, yearG, &day, &month, &year);
  if (Group(m, yearG).isEmpty()) {
    icu::UnicodeString whole = Whole(m);
    return month + u" " + day + icu::UnicodeString(whole, whole.length() - 1);
  }
  return month + u" " + day + u", " + year;
}

icu::UnicodeString EnglishDate::DayMonthYear(icu::RegexMatcher& m, int dayG, int monthG, int yearG) const {
  icu::UnicodeString day, month, year;
  ExpandDateParts(m, dayG, monthG, yearG, &day, &month, &year);
  return day + u" of " + month + u", " + year;
}

icu::UnicodeString EnglishDate::ExpandMonthDayRangeMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString month = MonthWord(Group(m, month_day_range_month_));

  icu::UnicodeString d1 = OrdinalDay(FromUtf8(py::IntDigits(Group(m, month_day_range_d1_))));
  icu::UnicodeString d2 = OrdinalDay(FromUtf8(py::IntDigits(Group(m, month_day_range_d2_))));
  return month + u" " + d1 + u" to " + d2;
}

icu::UnicodeString EnglishDate::ExpandMonthNameMatch(icu::RegexMatcher& m, int monthG, int dayG) const {
  return MonthWord(Group(m, monthG)) + u" " + OrdinalDay(Group(m, dayG));
}

icu::UnicodeString EnglishDate::ReplaceDecadeMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString centuryPart = Group(m, 2);
  icu::UnicodeString centuryWord;
  if (!centuryPart.isEmpty()) {
    centuryWord = FromUtf8(SpelloutCardinal(std::stoll(py::IntDigits(centuryPart)), "en")) + u" ";
  }
  int decadeVal = std::stoi(py::IntDigits(Group(m, 3))) * 10;
  std::string decadeWord = DecadeOrdinalWord(decadeVal);
  const std::string kTieth = "tieth";
  if (decadeWord.size() >= kTieth.size() &&
      decadeWord.compare(decadeWord.size() - kTieth.size(), kTieth.size(), kTieth) == 0) {
    decadeWord = decadeWord.substr(0, decadeWord.size() - kTieth.size()) + "ties";
  } else if (decadeWord.size() >= 5 && decadeWord.compare(decadeWord.size() - 5, 5, "tenth") == 0) {
    decadeWord = "tens";
  }
  return centuryWord + FromUtf8(decadeWord);
}

icu::UnicodeString EnglishDate::ExpandDate(const icu::UnicodeString& text) const {
  icu::UnicodeString t = month_day_range_re_.ReplaceAllFn(
      text, [this](icu::RegexMatcher& m) { return ExpandMonthDayRangeMatch(m); });
  t = month_to_month_re_.ReplaceAll(t, u"$1 to $2");
  t = month_day_year_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return MonthDayYear(m, 2, 1, 3); });
  t = day_month_year_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return DayMonthYear(m, 1, 2, 3); });
  auto ymd = [this](icu::RegexMatcher& m) { return gb_ ? DayMonthYear(m, 3, 2, 1) : MonthDayYear(m, 3, 2, 1); };
  t = year_month_day_re_.ReplaceAllFn(t, ymd);
  t = year_month_day_numerical_re_.ReplaceAllFn(t, ymd);

  auto valid = [](icu::RegexMatcher& m, int dayG) {
    int d = std::stoi(py::IntDigits(Group(m, dayG)));
    return 1 <= d && d <= 31;
  };
  auto dmy = [&](const icu::UnicodeString& in) {
    return day_month_year_numerical_re_.ReplaceAllFn(in, [&](icu::RegexMatcher& m) {
      return valid(m, 1) ? DayMonthYear(m, 1, 2, 3) : Whole(m);
    });
  };
  auto mdy = [&](const icu::UnicodeString& in) {
    return month_day_year_numerical_re_.ReplaceAllFn(in, [&](icu::RegexMatcher& m) {
      return valid(m, 2) ? MonthDayYear(m, 2, 1, 3) : Whole(m);
    });
  };

  auto dotted = [&](const icu::UnicodeString& in) {
    return day_month_year_numerical_re_.ReplaceAllFn(in, [&](icu::RegexMatcher& m) {
      if (!valid(m, 1)) return Whole(m);
      return Whole(m).indexOf(u'.') >= 0 ? DayMonthYear(m, 1, 2, 3) : Whole(m);
    });
  };
  if (gb_) {
    t = dmy(t);
    t = mdy(t);
  } else {
    t = dotted(t);
    t = mdy(t);
    t = dmy(t);
  }
  return t;
}

icu::UnicodeString EnglishDate::ExpandMonth(const icu::UnicodeString& text) const {
  icu::UnicodeString t = day_month_re_.ReplaceAllFn(
      text, [this](icu::RegexMatcher& m) {

        if (gb_) return OrdinalDay(FromUtf8(py::IntDigits(Group(m, 1)))) + u" of " + MonthWord(Group(m, 2));
        return ExpandMonthNameMatch(m, 2, 1);
      });
  return month_day_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMonthNameMatch(m, 1, 2); });
}

icu::UnicodeString EnglishDate::ExpandDecade(const icu::UnicodeString& text) const {
  icu::UnicodeString t = decade_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ReplaceDecadeMatch(m); });

  static const IcuRegex ws = py::CompileRegex(u"\\s+");
  return py::Strip(ws.ReplaceAll(t, u" "));
}

std::string EnglishDate::ExpandDate(const std::string& text) const { return ToUtf8(ExpandDate(FromUtf8(text))); }
std::string EnglishDate::ExpandMonth(const std::string& text) const { return ToUtf8(ExpandMonth(FromUtf8(text))); }
std::string EnglishDate::ExpandDecade(const std::string& text) const { return ToUtf8(ExpandDecade(FromUtf8(text))); }

}
