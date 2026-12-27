#include "normaliser/english/EnglishNormaliser.h"

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>

#include <unicode/uchar.h>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/IcuNumber.h"
#include "normaliser/base/resources/NumberWords.h"
#include "normaliser/base/resources/Symbols.h"
#include "normaliser/english/resources/Abbreviations.h"
#include "resources/EnglishTables.h"

namespace normaliser::english {

namespace {

constexpr std::array<const char*, 10> kDigitWords = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
};

constexpr std::array<std::pair<const char*, int>, 13> kRomanTable = {{
    {"M", 1000}, {"CM", 900}, {"D", 500}, {"CD", 400}, {"C", 100},
    {"XC", 90},  {"L", 50},   {"XL", 40}, {"X", 10},   {"IX", 9},
    {"V", 5},    {"IV", 4},   {"I", 1},
}};

std::string RawCardinalWords(const std::string& digits) {

  static const EnglishUtils* const utils = new EnglishUtils();
  return utils->ExpandNumberRawAndKept(digits);
}
std::string RawCardinalWords(int64_t n) { return RawCardinalWords(std::to_string(n)); }

std::string RawOrdinalWords(int64_t n) {
  if (n < 100) return SpelloutOrdinal(n, "en");
  if (n >= 1000) {

    std::string words = number_words::EnglishOrdinal(std::to_string(n));
    std::replace(words.begin(), words.end(), '-', ' ');
    return words;
  }
  int64_t hundreds = n / 100, rest = n % 100;
  if (rest == 0) {
    if (hundreds == 1) return "hundredth";
    return SpelloutCardinal(hundreds, "en") + " hundredth";
  }
  std::string hw = SpelloutCardinal(hundreds, "en");
  return hw + " hundred and " + SpelloutOrdinal(rest, "en");
}

}

EnglishNormaliser::EnglishNormaliser(const std::string& locale)
    : written_forms_(locale),
      context_(locale),
      date_(locale),
      money_(locale),
      time_(locale),
      abbrev_year_quote_re_(py::CompileRegex(u"(?<![a-zA-Z0-9])['\u2018\u2019](\\d{2})(?!\\d|s\\b)")),
      code_re_(tables::Compile(tables::kCodeRe)),
      num_suffix_re_(tables::Compile(tables::kNumSuffixRe)),
      dimension_re_(tables::Compile(tables::kDimensionRe)),
      code_year_re_(tables::Compile(tables::kCodeYearRe)),
      decimal_seconds_re_(tables::Compile(tables::kDecimalSecondsRe)),
      english_roman_re_(tables::Compile(tables::kRomanRe)),
      ratio_re_(tables::Compile(tables::kRatioRe)),
      zip_re_(tables::Compile(tables::kZipRe)),
      fy_re_(tables::Compile(tables::kFyRe)),
      abbrev_year_re_(tables::Compile(tables::kAbbrevYearRe)),
      ipv4_re_(tables::Compile(tables::kIpv4Re)),
      ip_like_re_(py::CompileRegex(u"\\b(\\d{1,3})\\.(\\d{1,3})\\.(\\d{1,3})\\b")),
      math_op_re_(tables::Compile(tables::kMathOpRe)),
      mixed_fraction_re_(py::CompileRegex(u"\\b(\\d+)\\s+(\\d+)/(\\d+)\\b")) {
  cap_initial_number_ = true;
  auto utils = std::make_unique<EnglishUtils>();
  english_utils_ = utils.get();
  utils_ = std::move(utils);

  acronyms_ = AcronymsDict(std::string(NORMALISER_RESOURCES_DIR) + "/base/acronyms.txt",
                            std::string(NORMALISER_RESOURCES_DIR) + "/english/acronyms.txt");

  fractions_ = {
      {u"1/2", u"one half"},  {u"1/3", u"one third"},  {u"2/3", u"two thirds"},
      {u"1/4", u"one quarter"}, {u"3/4", u"three quarters"}, {u"1/5", u"one fifth"},
      {u"2/5", u"two fifths"}, {u"3/5", u"three fifths"}, {u"4/5", u"four fifths"},
      {u"1/6", u"one sixth"}, {u"1/8", u"one eighth"}, {u"3/8", u"three eighths"},
  };

  ordinal_roman_preceding_ = {
      u"louis", u"henry", u"charles", u"edward", u"james", u"george", u"richard",
      u"william", u"john", u"peter", u"paul", u"mark", u"philip", u"michael",
      u"alexander", u"ivan", u"nicholas", u"pius", u"benedict", u"clement", u"leo",
      u"gregory", u"napoleon", u"victor", u"albert", u"leopold", u"otto", u"karl",
      u"ferdinand", u"margaret", u"mary", u"elizabeth", u"anne", u"catherine",
  };

  FinalizeSetup();
}

bool EnglishNormaliser::TryRomanToInt(const icu::UnicodeString& upper, int* out) {

  int total = 0;
  icu::UnicodeString remaining = upper;
  for (const auto& [fragment, value] : kRomanTable) {
    icu::UnicodeString frag(fragment);
    while (remaining.startsWith(frag)) {
      total += value;
      remaining.remove(0, frag.length());
    }
  }
  if (!remaining.isEmpty()) return false;
  if (total <= 0) return false;

  static const IcuRegex validator = py::CompileRegex(u"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$");
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> valid(
      const_cast<icu::RegexPattern&>(validator.Pattern()).matcher(upper, status));
  if (U_FAILURE(status) || !valid->find(status) || U_FAILURE(status)) return false;
  *out = total;
  return true;
}

icu::UnicodeString EnglishNormaliser::ExpandRomanNumerals(const icu::UnicodeString& text) const {
  return english_roman_re_.ReplaceAllFn(text, [this, &text](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString romanStr = m.group(1, status);
    icu::UnicodeString upper = py::Upper(romanStr);

    static const std::set<icu::UnicodeString> denylist = {
        u"CD", u"DVD", u"MIX", u"ML", u"MC", u"MD", u"DI", u"LI", u"DC",
        u"CIV", u"DID", u"DIM", u"MID", u"MIL", u"LID", u"CILL", u"MILL", u"DILL",
    };
    if (denylist.count(upper)) return romanStr;

    int n = 0;
    if (!TryRomanToInt(upper, &n)) return romanStr;

    int32_t matchStart = m.start(status);
    int32_t matchEnd = m.end(status);
    icu::UnicodeString before(text, 0, matchStart);

    icu::UnicodeString preceding;
    {
      int32_t end = before.length();

      while (end > 0 && py::IsReSpace(before.char32At(end - 1))) --end;
      int32_t start = end;
      while (start > 0 && !py::IsReSpace(before.char32At(start - 1))) --start;
      preceding = py::Lower(icu::UnicodeString(before, start, end - start));

      int32_t plen = preceding.length();
      while (plen > 0) {
        UChar32 c = preceding.char32At(plen - 1);
        if (c == u'.' || c == u',' || c == u'!' || c == u'?' || c == u';' || c == u':') --plen;
        else break;
      }
      preceding = icu::UnicodeString(preceding, 0, plen);
    }

    icu::UnicodeString textAfter(text, matchEnd, text.length() - matchEnd);

    static const IcuRegex capitalisedNext = py::CompileRegex(u"\\s+[A-Z][a-zA-Z]");
    bool followedByCapitalisedWord = false;
    {
      UErrorCode ms = U_ZERO_ERROR;
      std::unique_ptr<icu::RegexMatcher> cm(
          const_cast<icu::RegexPattern&>(capitalisedNext.Pattern()).matcher(textAfter, ms));
      followedByCapitalisedWord = U_SUCCESS(ms) && cm->lookingAt(ms) && U_SUCCESS(ms);
    }
    if (followedByCapitalisedWord && !ordinal_roman_preceding_.count(preceding)) {
      return romanStr;
    }
    if (ordinal_roman_preceding_.count(preceding)) {
      return icu::UnicodeString(u"the ") + FromUtf8(RawOrdinalWords(n));
    }
    return FromUtf8(RawCardinalWords(n));
  });
}

icu::UnicodeString EnglishNormaliser::ExpandMixedFractionMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  const std::string whole = py::IntDigits(m.group(1, status));
  icu::UnicodeString frac = m.group(2, status) + u"/" + m.group(3, status);
  const icu::UnicodeString* found = FindFraction(frac);
  icu::UnicodeString fracWord = found ? *found : frac;
  if (fracWord.indexOf(u"one") >= 0) {
    fracWord.findAndReplace(u"one", u"a");
  }
  icu::UnicodeString wholeWord = FromUtf8(RawCardinalWords(whole));
  return wholeWord + u" and " + fracWord;
}

icu::UnicodeString EnglishNormaliser::ExpandFractions(const icu::UnicodeString& text) const {
  icu::UnicodeString t = mixed_fraction_re_.ReplaceAllFn(
      text, [this](icu::RegexMatcher& m) { return ExpandMixedFractionMatch(m); });

  return ExpandFractionTable(t);
}

std::string EnglishNormaliser::ExpandZip(const std::string& digits) const {
  std::string out = "ZIP";
  for (unsigned char c : digits) {
    if (c < '0' || c > '9') throw std::out_of_range("_expand_zip: non-ASCII digit");
    out += ' ';
    out += (c == '0') ? "oh" : kDigitWords[c - '0'];
  }
  return out;
}

std::string EnglishNormaliser::ExpandFy(const std::string& year_digits) const {
  return "financial year " + utils_->ExpandNumber(year_digits);
}

icu::UnicodeString EnglishNormaliser::ExpandAbbrevYearMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString g = m.group(1, status);
  if (g[0] == u'0') {
    std::string d = py::IntDigits(icu::UnicodeString(g.char32At(1)));
    return icu::UnicodeString(u"oh ") + kDigitWords[d[0] - '0'];
  }
  return FromUtf8(RawCardinalWords(py::IntDigits(g)));
}

icu::UnicodeString EnglishNormaliser::ExpandCodeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  const icu::UnicodeString code = m.group(status);
  std::vector<icu::UnicodeString> parts;
  for (int32_t start = 0;;) {
    int32_t dash = code.indexOf(u'-', start);
    parts.emplace_back(code, start, (dash < 0 ? code.length() : dash) - start);
    if (dash < 0) break;
    start = dash + 1;
  }
  auto fullMatch = [](const IcuRegex& re, const icu::UnicodeString& s) {
    UErrorCode st = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> mm(const_cast<icu::RegexPattern&>(re.Pattern()).matcher(s, st));
    bool r = mm->matches(st);
    return U_SUCCESS(st) && r;
  };
  bool allSuffix = true;
  for (const auto& p : parts) {
    if (!fullMatch(num_suffix_re_, p)) { allSuffix = false; break; }
  }
  if (allSuffix) return code;
  if (fullMatch(dimension_re_, code) || fullMatch(fy_re_, code)) return code;

  std::vector<icu::UnicodeString> runs;
  for (int32_t i = 0; i < code.length();) {
    UChar c = code[i];
    bool alpha = c >= u'A' && c <= u'Z', digit = c >= u'0' && c <= u'9';
    if (!alpha && !digit) { ++i; continue; }
    int32_t j = i + 1;
    while (j < code.length() && (alpha ? (code[j] >= u'A' && code[j] <= u'Z')
                                       : (code[j] >= u'0' && code[j] <= u'9'))) ++j;
    runs.emplace_back(code, i, j - i);
    i = j;
  }
  auto isAlphaRun = [](const icu::UnicodeString& r) { return r[0] >= u'A' && r[0] <= u'Z'; };
  if (runs.size() == 2 && isAlphaRun(runs[0]) && runs[1].length() <= 2) return code;
  std::set<icu::UnicodeString> years;
  for (const auto& p : parts) if (fullMatch(code_year_re_, p)) years.insert(p);
  std::vector<icu::UnicodeString> words;
  for (const auto& run : runs) {
    if (years.count(run)) {
      words.push_back(run);
    } else if (!isAlphaRun(run)) {
      for (int32_t i = 0; i < run.length(); ++i) words.emplace_back(kDigitWords[run[i] - u'0']);
    } else {
      for (int32_t i = 0; i < run.length(); ++i) words.emplace_back(run[i]);
    }
  }

  int32_t nChars = 0;
  for (int32_t i = 0; i < code.length(); ++i) if (code[i] != u'-') ++nChars;
  const char16_t* sep = (nChars >= 5 && years.empty()) ? u", " : u" ";
  icu::UnicodeString out;
  for (size_t i = 0; i < words.size(); ++i) {
    if (i) out += sep;
    out += words[i];
  }
  return out;
}

static icu::UnicodeString CloseQuotes(const icu::UnicodeString& text) {
  auto digit = [](UChar32 c) { return u_charType(c) == U_DECIMAL_DIGIT_NUMBER; };
  auto afterDigit = [&](int32_t i) { return i > 0 && digit(text.char32At(text.moveIndex32(i, -1))); };
  icu::UnicodeString out = text;
  bool open = false;
  for (int32_t i = text.indexOf(u'"'); i >= 0; i = text.indexOf(u'"', i + 1)) {
    if (!afterDigit(i)) {
      open = !open;
      continue;
    }
    int32_t later = text.indexOf(u'"', i + 1);
    while (later >= 0 && afterDigit(later)) later = text.indexOf(u'"', later + 1);
    const bool endsLater = later >= 0 && !py::StrIsSpace(text.tempSubStringBetween(text.moveIndex32(later, -1), later));
    int32_t d = i;
    while (d > 0 && digit(text.char32At(text.moveIndex32(d, -1)))) d = text.moveIndex32(d, -1);
    const bool feet = d > 0 && (text[d - 1] == u'\'' || text[d - 1] == u'\u2019');
    if (open && !endsLater && !feet) {
      out.setCharAt(i, u'\u201D');
      open = false;
    }
  }
  return out;
}

icu::UnicodeString EnglishNormaliser::NormaliseQuotes(const icu::UnicodeString& text) const {
  icu::UnicodeString t = abbrev_year_quote_re_.ReplaceAllFn(
      text, [this](icu::RegexMatcher& m) { return ExpandAbbrevYearMatch(m); });
  return Normaliser::NormaliseQuotes(CloseQuotes(t));
}

icu::UnicodeString EnglishNormaliser::ExpandAbbreviations(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = context_(written_forms_(text_in));
  const auto& kinds = AbbreviationKinds();
  const auto& abbreviations = Abbreviations();
  for (size_t i = 0; i < abbreviations.size(); ++i) {
    const auto& [re, replacement] = abbreviations[i];
    if (kinds[i] == 2) {
      const icu::UnicodeString src = text;

      const bool title = replacement == u"junior" || replacement == u"senior";
      text = re.ReplaceAllFn(src, [&src, &replacement, title](icu::RegexMatcher& m) {
        UErrorCode status = U_ZERO_ERROR;
        const int32_t end = m.end(status);
        icu::UnicodeString dot = KeepDot(true, src, end);
        if (title && !dot.isEmpty()) {
          static const std::set<icu::UnicodeString> kStarters = {
              u"The", u"A",   u"An",   u"He",  u"She",  u"It",   u"I",    u"We",   u"They",  u"You",
              u"This", u"That", u"These", u"Those", u"There", u"Then", u"His", u"Her", u"Their", u"Our",
              u"My",  u"Your", u"In",  u"On",  u"At",   u"But",  u"And",  u"So",   u"After", u"Before",
              u"When", u"While", u"If", u"As",  u"Its",  u"Today", u"Yesterday", u"Tomorrow"};
          int32_t k = end;
          while (k < src.length() && py::IsReSpace(src.char32At(k))) k += U16_LENGTH(src.char32At(k));
          int32_t e = k;
          while (e < src.length() && u_isalpha(src.char32At(e))) e += U16_LENGTH(src.char32At(e));
          if (k < src.length() && !kStarters.count(icu::UnicodeString(src, k, e - k))) dot = icu::UnicodeString();
        }
        return replacement + dot;
      });
    } else {

      text = re.ReplaceAllFn(text, [&replacement](icu::RegexMatcher&) { return replacement; });
    }
  }
  for (const auto& [re, replacement] : Shortenings()) {
    text = re.ReplaceAllFn(text, [&replacement](icu::RegexMatcher&) { return replacement; });
  }
  return text;
}

std::string EnglishNormaliser::OctetWords(const std::string& digits) const {
  icu::UnicodeString u = FromUtf8(digits);
  std::string out;
  for (int32_t i = 0; i < u.length();) {
    UChar32 c = u.char32At(i);
    i += U16_LENGTH(c);
    if (!out.empty()) out += " ";
    out += kDigitWords[py::IntDigits(icu::UnicodeString(c))[0] - '0'];
  }
  return out;
}

icu::UnicodeString EnglishNormaliser::ExpandIpv4Match(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString out;
  for (int g = 1; g <= 4; ++g) {
    if (g > 1) out += u" dot ";
    out += FromUtf8(OctetWords(ToUtf8(m.group(g, status))));
  }
  return out;
}

icu::UnicodeString EnglishNormaliser::ExpandIpLike(const icu::UnicodeString& text) const {
  return ip_like_re_.ReplaceAllFn(text, [this, &text](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    int32_t start = m.start(1, status);
    icu::UnicodeString before(text, 0, start);
    before = py::Lower(before);

    std::vector<icu::UnicodeString> words;
    {
      icu::UnicodeString cur;
      for (int32_t i = 0; i < before.length(); ++i) {
        UChar32 c = before.char32At(i);
        if (py::IsReSpace(c)) { if (!cur.isEmpty()) { words.push_back(cur); cur.remove(); } }
        else cur.append(c);
        if (c > 0xFFFF) ++i;
      }
      if (!cur.isEmpty()) words.push_back(cur);
    }
    size_t from = words.size() > 5 ? words.size() - 5 : 0;
    bool hasIp = false;
    for (size_t i = from; i < words.size(); ++i) if (words[i] == u"ip") { hasIp = true; break; }
    if (!hasIp) { UErrorCode s2 = U_ZERO_ERROR; return m.group(s2); }
    icu::UnicodeString out;
    for (int g = 1; g <= 3; ++g) {
      if (g > 1) out += u" dot ";
      out += FromUtf8(OctetWords(ToUtf8(m.group(g, status))));
    }
    return out;
  });
}

icu::UnicodeString EnglishNormaliser::ExpandMath(const icu::UnicodeString& text) const {
  icu::UnicodeString t = text;
  static const IcuRegex cube = py::CompileRegex(u"\\^3\\b");
  static const IcuRegex square = py::CompileRegex(u"\\^2\\b");
  static const IcuRegex power = py::CompileRegex(u"\\^(\\d+)\\b");
  t = cube.ReplaceAll(t, u" cubed");
  t = square.ReplaceAll(t, u" squared");
  t = power.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    return icu::UnicodeString(u" to the power of ") + m.group(1, status);
  });
  static const IcuRegex hasEqualsDigit = py::CompileRegex(u"=\\s*\\d");
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> hm(
      const_cast<icu::RegexPattern&>(hasEqualsDigit.Pattern()).matcher(t, status));
  if (U_SUCCESS(status) && hm->find(status)) {
    t = math_op_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
      UErrorCode s2 = U_ZERO_ERROR;
      icu::UnicodeString op = m.group(1, s2);
      if (op == u"+") return u" plus ";
      if (op == u"-") return u" minus ";
      if (op == u"/") return u" divided by ";
      if (op == u"=") return u" equals ";
      return icu::UnicodeString(u" ") + op + u" ";
    });

    icu::UnicodeString collapsed;
    bool inWord = false;
    for (int32_t i = 0; i < t.length(); ++i) {
      UChar32 c = t.char32At(i);
      if (py::IsReSpace(c)) { inWord = false; }
      else { if (!collapsed.isEmpty() && !inWord) collapsed.append(u' '); collapsed.append(c); inWord = true; }
      if (c > 0xFFFF) ++i;
    }
    t = collapsed;
  }
  return t;
}

icu::UnicodeString EnglishNormaliser::NormalizeNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = decimal_seconds_re_.ReplaceAll(text_in, u"$1 seconds");

  text = code_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandCodeMatch(m); });
  static const IcuRegex dimensionX = py::CompileRegex(u"(?<=\\d)\\s*[xX]\\s*(?=\\d)");
  text = dimensionX.ReplaceAll(text, u" by ");
  text = ExpandMath(text);
  text.findAndReplace(u"\n", u" ");
  text = ExpandHashtagNumbers(text);
  text = ExpandVersionNumbers(text);
  text = fy_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    return FromUtf8(ExpandFy(ToUtf8(m.group(1, status))));
  });
  text = zip_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    return FromUtf8(ExpandZip(ToUtf8(m.group(1, status))));
  });
  text = abbrev_year_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandAbbrevYearMatch(m); });
  text = ipv4_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandIpv4Match(m); });
  text = ExpandIpLike(text);
  text = FromUtf8(utils_->RemoveCommas(english_utils_->ExpandLargeCommaNumbers(ToUtf8(text))));
  text = ExpandFractions(text);
  text = FromUtf8(money_.ExpandCurrency(ToUtf8(text)));
  text = date_.ExpandDate(text);
  text = FromUtf8(book_.ExpandBook(ToUtf8(text)));
  text = ExpandRomanNumerals(text);
  text = telephone_.ExpandPhone(text);

  text = time_.ExpandTimeRanges(text);
  text = FromUtf8(ranges_.ExpandRanges(ToUtf8(text)));
  text = unit_.ExpandUnits(text);
  text = FromUtf8(electronic_.ExpandUrl(ToUtf8(text)));
  text = time_.Normalise(text);
  text = ratio_re_.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    return m.group(1, status) + u" to " + m.group(2, status);
  });
  std::string t8 = utils_->ExpandOrdinal(utils_->ExpandDecimal(ToUtf8(text)));
  text = date_.ExpandDecade(FromUtf8(t8));
  text = date_.ExpandMonth(FromUtf8(utils_->ExpandAlphaNumeric(ToUtf8(text))));
  return FromUtf8(utils_->ExpandNumber(ToUtf8(text)));
}

icu::UnicodeString EnglishNormaliser::ExpandSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = symbols::Multiply().ReplaceAll(text, u" times ");
  text = symbols::Divide().ReplaceAll(text, u" divided by ");
  static const IcuRegex wikiHeader(u"={2,}");
  text = wikiHeader.ReplaceAll(text, u" ");
  static const IcuRegex approx = py::CompileRegex(u"\\s*\u2248\\s*");
  text = approx.ReplaceAll(text, u" approximately ");
  text = symbols::Equals().ReplaceAll(text, u" equals ");
  text = symbols::LessThan().ReplaceAll(text, u" less than ");
  text = symbols::GreaterThan().ReplaceAll(text, u" greater than ");
  text = symbols::PlusMinus().ReplaceAll(text, u"plus or minus ");
  text = symbols::Pi().ReplaceAll(text, u"pi");
  text = symbols::Infinity().ReplaceAll(text, u"infinity");
  text = symbols::Copyright().ReplaceAll(text, u"copyright ");
  static const IcuRegex caret(u"\\^");
  text = caret.ReplaceAll(text, u" to the power of ");
  static const IcuRegex degree(u"°");
  text = degree.ReplaceAll(text, u" degrees");
  text = FromUtf8(utils_->BracketsToComma(ToUtf8(text)));
  static const IcuRegex plus(u"\\+");
  text = plus.ReplaceAll(text, u" plus ");
  static const IcuRegex slash(u"/");
  text = slash.ReplaceAll(text, u" slash ");
  static const IcuRegex percent(u"%");
  text = percent.ReplaceAll(text, u" percent ");
  static const IcuRegex amp(u"&");
  text = amp.ReplaceAll(text, u" and ");
  static const IcuRegex dash = py::CompileRegex(u"\\s*[–—]\\s*");
  text = dash.ReplaceAll(text, u", ");
  static const IcuRegex semi(u";");
  text = semi.ReplaceAll(text, u",");
  static const IcuRegex colon(u":");
  text = colon.ReplaceAll(text, u",");
  static const IcuRegex doubleSpace(u"  ");
  text = doubleSpace.ReplaceAll(text, u" ");
  static const IcuRegex ellipsisSpace(u"\\.\\.\\. ");
  text = ellipsisSpace.ReplaceAll(text, u"...");
  static const IcuRegex ellipsis(u"\\.\\.\\.");
  text = ellipsis.ReplaceAll(text, u", ");
  return text;
}

icu::UnicodeString EnglishNormaliser::RemoveSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = TransliterateForeignAccents(text_in);

  static const IcuRegex disallowed = py::CompileRegex(u"[^a-zA-Z0-9'\"\\,.?:;!\\s]+");
  text = disallowed.ReplaceAll(text, u"");
  static const IcuRegex dashes(u"[—–]");
  text = dashes.ReplaceAll(text, u"");
  static const IcuRegex multiSpace = py::CompileRegex(u"\\s+");
  text = multiSpace.ReplaceAll(text, u" ");
  return text;
}

icu::UnicodeString EnglishNormaliser::Speller(const icu::UnicodeString& input) const {
  icu::UnicodeString out;
  for (int32_t i = 0; i < input.length(); ++i) {
    if (i > 0) out += u" ";
    UChar32 c = input.char32At(i);
    out += static_cast<UChar32>(u_toupper(c));
    if (c > 0xFFFF) ++i;
  }
  return out;
}

std::string EnglishNormaliser::operator()(const std::string& input) const {
  try {
    static const IcuRegex neuphonicLower(u"neuphonic");
    static const IcuRegex neuphonicUpper(u"Neuphonic");
    icu::UnicodeString t = FromUtf8(input);
    t = neuphonicLower.ReplaceAll(t, u"new phonic");
    t = neuphonicUpper.ReplaceAll(t, u"new phonic");

    static const IcuRegex mixedGlyph = py::CompileRegex(
        u"(?<=[0-9])(?=[\u00bd\u2153\u2154\u00bc\u00be\u2155\u2156\u2157\u2158\u2159\u215a\u215b\u215c\u215d\u215e])");
    t = mixedGlyph.ReplaceAll(t, u" ");
    return normaliser::Normaliser::operator()(ToUtf8(t));
  } catch (const std::exception&) {
    return input;
  }
}

}
