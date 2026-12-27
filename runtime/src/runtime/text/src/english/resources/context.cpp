#include "normaliser/english/resources/Context.h"

#include <algorithm>
#include <set>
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

int GroupNumber(const IcuRegex& re, const char* name) {
  UErrorCode status = U_ZERO_ERROR;
  int n = re.Pattern().groupNumberFromName(name, -1, status);
  if (U_FAILURE(status)) throw std::runtime_error(std::string("no group ") + name);
  return n;
}

class Probe {
 public:
  Probe(const IcuRegex& re, const UnicodeString& text) : len_(text.length()) {
    UErrorCode s = U_ZERO_ERROR;
    m_.reset(const_cast<icu::RegexPattern&>(re.Pattern()).matcher(text, s));
    if (U_FAILURE(s)) throw std::runtime_error("Probe: matcher failed");
  }

  bool MatchFrom(int32_t start) {
    UErrorCode s = U_ZERO_ERROR;
    m_->region(start, len_, s);
    bool r = m_->lookingAt(s);
    return U_SUCCESS(s) && r;
  }

  bool SearchIn(int32_t start, int32_t end) {
    UErrorCode s = U_ZERO_ERROR;
    m_->region(start, end, s);
    bool r = m_->find(s);
    return U_SUCCESS(s) && r;
  }

  bool FullMatch() {
    UErrorCode s = U_ZERO_ERROR;
    m_->region(0, len_, s);
    bool r = m_->matches(s);
    return U_SUCCESS(s) && r;
  }
  icu::RegexMatcher& m() { return *m_; }

 private:
  std::unique_ptr<icu::RegexMatcher> m_;
  int32_t len_;
};

bool FullMatch(const IcuRegex& re, const UnicodeString& s) { return Probe(re, s).FullMatch(); }
bool MatchFrom(const IcuRegex& re, const UnicodeString& s, int32_t start) {
  return Probe(re, s).MatchFrom(start);
}
bool Search(const IcuRegex& re, const UnicodeString& s) { return Probe(re, s).SearchIn(0, s.length()); }

bool Has(const UnicodeString& t, const char16_t* lit) { return t.indexOf(lit) >= 0; }
bool Has(const UnicodeString& t, UChar c) { return t.indexOf(c) >= 0; }

bool HasReDigit(const UnicodeString& t) {
  for (int32_t i = 0; i < t.length();) {
    UChar32 c = t.char32At(i);
    if (py::IsReDigit(c)) return true;
    i += U16_LENGTH(c);
  }
  return false;
}

UChar32 CharBefore(const UnicodeString& t, int32_t i) { return t.char32At(i - 1); }

const char16_t* DigitWord(UChar32 c) {
  std::string d = py::IntDigits(UnicodeString(c));
  return tables::kCtxDigitWords[d[0] - '0'];
}

UnicodeString Digits(const UnicodeString& s, const char16_t* sep = u" ") {
  UnicodeString out;
  bool first = true;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    i += U16_LENGTH(c);
    if (!py::IsStrDigit(c)) continue;
    if (!first) out += sep;
    out += DigitWord(c);
    first = false;
  }
  return out;
}

UnicodeString GroupDigits(const UnicodeString& s) {
  UnicodeString out;
  int32_t start = 0;
  bool first = true;
  for (int32_t i = 0; i <= s.length(); ++i) {
    if (i == s.length() || s[i] == u'-' || s[i] == u' ') {
      if (i > start) {
        if (!first) out += u", ";
        out += Digits(UnicodeString(s, start, i - start));
        first = false;
      }
      start = i + 1;
    }
  }
  return out;
}

int32_t SkipSpaceBack(const UnicodeString& t, int32_t i) {
  while (i > 0) {
    UChar32 c = CharBefore(t, i);
    if (!py::IsReSpace(c)) break;
    i -= U16_LENGTH(c);
  }
  return i;
}

int32_t SkipTokenBack(const UnicodeString& t, int32_t i) {
  while (i > 0) {
    UChar32 c = CharBefore(t, i);
    if (py::IsReSpace(c)) break;
    i -= U16_LENGTH(c);
  }
  return i;
}

int32_t SkipSpace(const UnicodeString& t, int32_t i) {
  while (i < t.length()) {
    UChar32 c = t.char32At(i);
    if (!py::IsReSpace(c)) break;
    i += U16_LENGTH(c);
  }
  return i;
}

int32_t SkipToken(const UnicodeString& t, int32_t i) {
  while (i < t.length()) {
    UChar32 c = t.char32At(i);
    if (py::IsReSpace(c)) break;
    i += U16_LENGTH(c);
  }
  return i;
}

struct PrevTok {
  bool found = false;
  UnicodeString tok;
  bool initial = true;
};

PrevTok PrevToken(const UnicodeString& text, int32_t i) {
  PrevTok r;
  int32_t e = SkipSpaceBack(text, i);
  int32_t s = SkipTokenBack(text, e);
  if (s == e) return r;
  r.found = true;
  r.tok = UnicodeString(text, s, e - s);
  int32_t b = SkipSpaceBack(text, s);
  if (b == 0) {
    r.initial = true;
  } else {
    UChar c = text[b - 1];
    r.initial = c == u'.' || c == u'!' || c == u'?' || c == u'\n';
  }
  return r;
}

UnicodeString SecondPrevToken(const UnicodeString& text, int32_t i) {
  int32_t e = SkipSpaceBack(text, i);
  int32_t s = SkipTokenBack(text, e);
  if (s == e) return UnicodeString();
  int32_t e2 = SkipSpaceBack(text, s);
  int32_t s2 = SkipTokenBack(text, e2);
  return UnicodeString(text, s2, e2 - s2);
}

bool NextToken(const UnicodeString& text, int32_t j, UnicodeString* tok) {
  int32_t s = SkipSpace(text, j);
  if (s == j) return false;
  int32_t e = SkipToken(text, s);
  if (e == s) return false;
  *tok = UnicodeString(text, s, e - s);
  return true;
}

bool AtEnd(const UnicodeString& text, int32_t j) {
  int32_t k = j;
  while (k < text.length()) {
    UChar32 c = text.char32At(k);
    if (!py::IsReSpace(c)) break;
    if (c == u'\n') return true;
    k += U16_LENGTH(c);
  }
  if (k == text.length()) return true;
  UChar c = text[k];
  return c == u',' || c == u';' || c == u':' || c == u'!' || c == u'?' || c == u')' || c == u']';
}

bool IsAsciiUpper(UChar32 c) { return c >= u'A' && c <= u'Z'; }
bool IsAsciiLower(UChar32 c) { return c >= u'a' && c <= u'z'; }

bool Capitalised(bool has, const UnicodeString& tok) {
  if (!has || tok.isEmpty() || !IsAsciiUpper(tok[0])) return false;
  if (tok.length() == 1) return true;
  UChar c = tok[1];
  return IsAsciiLower(c) || c == u'\'' || c == u'\u2019' || c == u'.';
}

UnicodeString RStripChars(const UnicodeString& s, const char16_t* chars) {
  UnicodeString set(chars);
  int32_t e = s.length();
  while (e > 0 && set.indexOf(s[e - 1]) >= 0) --e;
  return UnicodeString(s, 0, e);
}

UnicodeString Cap(const UnicodeString& word, const UnicodeString& like) {
  if (like.isEmpty() || !py::IsUpper(like.char32At(0))) return word;
  UnicodeString out = word;
  out.replace(0, 1, py::Upper(UnicodeString(word, 0, 1)));
  return out;
}

std::set<UnicodeString> ToSet(const char16_t* const* items, size_t n) {
  std::set<UnicodeString> s;
  for (size_t i = 0; i < n; ++i) s.insert(items[i]);
  return s;
}

std::vector<UnicodeString> ByLengthDesc(std::vector<UnicodeString> keys) {
  std::stable_sort(keys.begin(), keys.end(), [](const UnicodeString& a, const UnicodeString& b) {
    return a.countChar32() > b.countChar32();
  });
  return keys;
}

UnicodeString JoinAlt(const std::vector<UnicodeString>& v) {
  UnicodeString out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += u'|';
    out += v[i];
  }
  return out;
}

IcuRegex Re(const UnicodeString& p, uint32_t flags = 0) { return py::CompileRegex(p, flags); }

}

icu::UnicodeString KeepDot(bool dot, const icu::UnicodeString& text, int32_t j) {
  if (!dot) return UnicodeString();
  int32_t k = SkipSpace(text, j);
  if (k == text.length()) return UnicodeString(u".");
  if (k > j && IsAsciiUpper(text[k])) return UnicodeString(u".");
  return UnicodeString();
}

struct EnglishContext::Impl {
  std::set<UnicodeString> titles = ToSet(tables::kCtxTitles, tables::kCtxTitlesSize);
  std::set<UnicodeString> determiners = ToSet(tables::kCtxDeterminers, tables::kCtxDeterminersSize);
  std::set<UnicodeString> date_cues = ToSet(tables::kCtxDateCues, tables::kCtxDateCuesSize);
  std::set<UnicodeString> ratio_cues = ToSet(tables::kCtxRatioCues, tables::kCtxRatioCuesSize);
  std::map<UnicodeString, UnicodeString> weekdays, always, keys;

  IcuRegex md_heading = Re(u"(?m)^[ \\t]*#{1,6}[ \\t]+");
  IcuRegex bullet = Re(u"(?m)^[ \\t]*[*\\-\u2022][ \\t]+");
  IcuRegex bold = Re(u"\\*{2,}");
  IcuRegex sharp = Re(u"\\b([A-G])#(?!\\w)");

  IcuRegex star_digits = Re(u"(?<![\\w*])\\*(\\d+)(?!(?:[^*\\n]*\\w)?\\*(?!\\d))");
  IcuRegex times = Re(u"(\\d)\\s*\\*\\s*(?=\\d)");
  IcuRegex about = Re(u"(?<![\\w~])~\\s*(?=[\\d$\u00a3\u20ac])");
  IcuRegex twentyfour7 = Re(u"(?<![\\d/])24/7(?![\\d/])");
  IcuRegex not_equal = Re(u"\\s*(?:\u2260|!=)\\s*");
  IcuRegex greater_equal = Re(u"\\s*(?:\u2265|>=)\\s*");
  IcuRegex less_equal = Re(u"\\s*(?:\u2264|<=)\\s*");
  IcuRegex emphasis = Re(u"(?<=\\w)\\*|\\*(?=\\w)");
  IcuRegex lone_star = Re(u"(?<![\\w*])\\*(?![\\w*])");

  IcuRegex glyph_combo = tables::Compile(tables::kCtxGlyphComboRe);
  IcuRegex combo = tables::Compile(tables::kCtxComboRe);
  IcuRegex modifier = Re(tables::kCtxModifier, py::kIgnoreCase);

  IcuRegex spelled = Re(u"(?<![\\w-])[A-Za-z](?:-[A-Za-z]){2,}(?![\\w-])");

  IcuRegex id = tables::Compile(tables::kCtxIdRe);
  IcuRegex strong = tables::Compile(tables::kCtxStrongRe);
  IcuRegex explicit_link = Re(u"number|no\\.|num\\.|#|id", py::kIgnoreCase);
  IcuRegex year_num = Re(u"(?:19|20)\\d\\d");
  IcuRegex link_hash = Re(u"\\s*#");
  IcuRegex link_no = Re(u"\\b(?:no|num)\\.", py::kIgnoreCase);
  int id_trig = 0, id_link = 0, id_num = 0;

  IcuRegex hash_ident = Re(u"#\\s?((?=[A-Z0-9-]*\\d)[A-Z0-9]+(?:-[A-Z0-9]+)*)(?![a-z])");
  IcuRegex bare_hash = Re(u"(?<![\\w#&])#(?![\\w#])");

  IcuRegex e112 = Re(u"(?<![\\d.,-])\\b112\\b(?![\\d-]|[.,]\\d)");
  IcuRegex dial = Re(u"\\b(?:dial|call|ring|phone|emergency|911|999)\\b");

  IcuRegex dir_street = Re(UnicodeString(u"(?<![\\w.])(N|S|E|W|NE|NW|SE|SW)\\.?") +
                           u"(?=\\s+(?:[A-Z][\\w'\u2019-]*\\s+){1,3}" + tables::kCtxStreetTypes + u")");
  IcuRegex dir_after_number = Re(u"(?<=\\d )(N|S|E|W)\\.?(?=\\s+[A-Z][a-z])");
  IcuRegex dir_suffix = Re(
      u"\\b(Street|Avenue|Road|Drive|Boulevard|Lane|Way|Place|Court|St|Ave|Rd|Blvd|Dr)"
      u"(\\.?,?\\s+)(NE|NW|SE|SW)\\b(\\.?)");

  IcuRegex dr_st = Re(u"\\b(Dr|dr|St|st)(\\.)?(?![\\w'\u2019])");
  IcuRegex ordinal_token = Re(u"\\d+(?:st|nd|rd|th)");
  IcuRegex street_word = Re(u"[A-Z][\\w'\u2019-]*\\.?");

  IcuRegex ms = Re(u"\\bMs\\b\\.?");
  IcuRegex ft_mt = Re(u"\\b(Ft|Mt)\\.?\\s+(?=[A-Z])");
  IcuRegex sections_range = Re(u"\u00a7\u00a7\\s*(\\d+)\\s*[-\u2013]\\s*(\\d+)");
  IcuRegex sections = Re(u"\u00a7\u00a7\\s*");
  IcuRegex section = Re(u"\u00a7\\s*");
  IcuRegex sec = Re(u"\\b([Ss])ec\\.?\\s*(?=\\d)");
  IcuRegex a_sec = Re(u"\\ba sec\\b\\.?");
  IcuRegex floor_after = Re(u"(?<=\\d(?:st|nd|rd|th))\\s+(?:Fl|FL|fl|Flr|flr)\\b(\\.)?");
  IcuRegex floor_before = Re(u"\\b(?:Fl\\.?|Flr\\.?|fl\\.)\\s*(?=\\d)");
  IcuRegex numbers = Re(u"\\b[Nn]os\\.\\s*(?=#?\\d)");
  IcuRegex number = Re(u"\\b[Nn]o\\.\\s*#?(?=\\d)");
  IcuRegex suite = Re(u"\\b(Ste|Apt|Rm)\\.?\\s*#?\\s*(?=\\d)");
  IcuRegex apt = Re(u"\\bapt\\.\\s*#?\\s*(?=\\d)");
  IcuRegex per = Re(
      u"(?<=[\\w%])\\s*/\\s*(hr|mo|yr|wk|min|sec|ea|hour|month|year|week|day|night|person"
      u"|minute|second)\\b(\\.)?");

  std::unique_ptr<IcuRegex> always_re, weekday_re, near_before, near_after, dated;
  IcuRegex slash = Re(u"(?<![\\d/.:$\u00a3\u20ac-])(\\d{1,2})/(\\d{1,2})(?![\\d/]|[.,]\\d)");
  IcuRegex slash_day_first =
      Re(u"(?<![\\d/.:$\u00a3\u20ac-])(?:1[3-9]|2\\d|3[01])/(0?[1-9]|1[0-2])(?!\\d)");
  IcuRegex slash_month_first =
      Re(u"(?<![\\d/.:$\u00a3\u20ac-])(?:0?[1-9]|1[0-2])/(?:1[3-9]|2\\d|3[01])(?!\\d)");
  IcuRegex slash_ends = Re(
      u"\\s*(?:$|[.!?;,)]|\\s(?:at|to|through|thru|until|till|and|or|-|\u2013)\\b|\\s*[-\u2013])");
};

EnglishContext::EnglishContext(const std::string& locale) : impl_(std::make_unique<Impl>()) {
  UnicodeString l = py::Lower(FromUtf8(locale));
  l.findAndReplace(u"_", u"-");
  gb_ = l == u"en-gb";

  Impl& d = *impl_;
  std::vector<UnicodeString> weekdayKeys, alwaysKeys;
  for (const auto& p : tables::kCtxWeekdays) {
    d.weekdays[p.a] = p.b;
    weekdayKeys.push_back(p.a);
  }
  for (const auto& p : tables::kCtxAlways) {
    d.always[p.a] = p.b;
    alwaysKeys.push_back(p.a);
  }
  for (const auto& p : tables::kCtxKeys) d.keys[p.a] = p.b;
  d.id_trig = GroupNumber(d.id, "trig");
  d.id_link = GroupNumber(d.id, "link");
  d.id_num = GroupNumber(d.id, "num");

  d.always_re = std::make_unique<IcuRegex>(
      Re(u"\\b(" + JoinAlt(ByLengthDesc(alwaysKeys)) + u")\\b\\.?", py::kIgnoreCase));

  std::vector<UnicodeString> sortedDays = ByLengthDesc(weekdayKeys);
  std::vector<UnicodeString> fullDays;
  for (const auto* w : tables::kCtxFullWeekdays) fullDays.push_back(w);

  UnicodeString dayRe = u"(?:" + JoinAlt(sortedDays) + u"|" + JoinAlt(fullDays) + u")\\.?";
  UnicodeString link = u"\\s*(?:[-\u2013\u2014,&/]|\\bto\\b|\\bthrough\\b|\\bthru\\b|\\band\\b|\\bor\\b)\\s*";
  d.near_before = std::make_unique<IcuRegex>(Re(dayRe + link + u"$", py::kIgnoreCase));
  d.near_after = std::make_unique<IcuRegex>(Re(u"\\.?" + link + dayRe + u"\\b", py::kIgnoreCase));
  std::vector<UnicodeString> months;
  for (const auto* w : tables::kCtxMonths) months.push_back(w);
  d.dated = std::make_unique<IcuRegex>(
      Re(u"\\.?,?\\s+(?:(?:" + JoinAlt(months) + u")\\b|\\d{1,2}(?:st|nd|rd|th)\\b|\\d{1,2}/\\d)",
         py::kIgnoreCase));
  std::vector<UnicodeString> caps;
  for (const auto& k : sortedDays) caps.push_back(py::Capitalize(k));
  d.weekday_re = std::make_unique<IcuRegex>(Re(u"\\b(" + JoinAlt(caps) + u")\\b(\\.)?"));
}

EnglishContext::~EnglishContext() = default;

icu::UnicodeString EnglishContext::operator()(const icu::UnicodeString& input) const {
  UnicodeString text = Symbols(input);
  text = KeyCombos(text);
  text = SpelledLetters(text);
  text = Identifiers(text);
  text = HashIds(text);
  text = Emergency(text);
  text = Directions(text);
  text = DrSt(text);
  text = PlaceWords(text);
  text = Always(text);
  text = Weekdays(text);
  text = SlashDates(text);
  return text;
}

icu::UnicodeString EnglishContext::Symbols(const icu::UnicodeString& in) const {
  const Impl& d = *impl_;
  UnicodeString text = in;
  bool hash = Has(text, u'#');
  if (hash) text = d.md_heading.ReplaceAll(text, u"");
  if (Has(text, u'*') || Has(text, u'-') || Has(text, u'\u2022')) text = d.bullet.ReplaceAll(text, u"");
  if (Has(text, u'*')) text = d.bold.ReplaceAll(text, u"");
  if (Has(text, u'#')) text = d.sharp.ReplaceAll(text, u"$1 sharp");
  if (Has(text, u'*')) {
    text = d.star_digits.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
      return UnicodeString(u"star ") + Digits(Group(m, 1));
    });
    text = d.times.ReplaceAll(text, u"$1 times ");
  }
  if (Has(text, u'~')) text = d.about.ReplaceAll(text, u"about ");
  if (Has(text, u"24/7")) text = d.twentyfour7.ReplaceAll(text, u"twenty four seven");

  if (Has(text, u'\u2260') || Has(text, u"!=")) text = d.not_equal.ReplaceAll(text, u" not equal to ");
  if (Has(text, u'\u2265') || Has(text, u">="))
    text = d.greater_equal.ReplaceAll(text, u" greater than or equal to ");
  if (Has(text, u'\u2264') || Has(text, u"<="))
    text = d.less_equal.ReplaceAll(text, u" less than or equal to ");
  if (Has(text, u'*')) {
    text = d.emphasis.ReplaceAll(text, u"");
    text = d.lone_star.ReplaceAll(text, u"star");
  }
  return text;
}

icu::UnicodeString EnglishContext::KeyCombos(const icu::UnicodeString& in) const {
  const Impl& d = *impl_;
  UnicodeString text = in;
  if (Has(text, u'\u2318') || Has(text, u'\u2325') || Has(text, u'\u21E7') || Has(text, u'\u2303')) {
    text = d.glyph_combo.ReplaceAllFn(text, [&d](icu::RegexMatcher& m) {
      UnicodeString glyphs = Group(m, 1), out;
      for (int32_t i = 0; i < glyphs.length(); ++i) {
        if (i) out += u' ';
        out += d.keys.at(UnicodeString(glyphs[i]));
      }
      return out + u" " + py::Upper(Group(m, 2));
    });
  }
  if (!Has(text, u'+')) return text;
  return d.combo.ReplaceAllFn(text, [&d](icu::RegexMatcher& m) {
    UnicodeString mods = Group(m, 1), out;

    for (const auto& k : d.modifier.FindAll(mods)) {
      out += d.keys.at(py::Lower(k));
      out += u' ';
    }
    UnicodeString key = Group(m, 2);
    auto it = d.keys.find(py::Lower(key));
    if (it != d.keys.end()) {
      out += it->second;
    } else {
      out += key.countChar32() == 1 ? py::Upper(key) : key;
    }
    return out;
  });
}

icu::UnicodeString EnglishContext::SpelledLetters(const icu::UnicodeString& text) const {

  if (!Has(text, u'-')) return text;
  return impl_->spelled.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    UnicodeString s = Whole(m), out;
    for (int32_t i = 0; i < s.length(); i += 2) {
      if (i) out += u", ";
      out += py::Upper(UnicodeString(s[i]));
    }
    return out;
  });
}

icu::UnicodeString EnglishContext::Identifiers(const icu::UnicodeString& text) const {
  if (!HasReDigit(text)) return text;
  const Impl& d = *impl_;
  return d.id.ReplaceAllFn(text, [&d](icu::RegexMatcher& m) -> UnicodeString {
    UnicodeString trig = Group(m, d.id_trig), link = Group(m, d.id_link), num = Group(m, d.id_num);
    bool isExplicit = Search(d.explicit_link, link);
    int nDigits = 0;
    for (int32_t i = 0; i < num.length();) {
      UChar32 c = num.char32At(i);
      if (py::IsStrDigit(c)) ++nDigits;
      i += U16_LENGTH(c);
    }
    if (!MatchFrom(d.strong, trig, 0)) {
      if (nDigits < 4 && !isExplicit) return Whole(m);
      if (!isExplicit && FullMatch(d.year_num, num)) return Whole(m);
    }
    if (py::Lower(trig).startsWith(u"ext")) trig = Cap(u"extension", trig);
    link = d.link_hash.ReplaceAll(link, u" number");
    link = d.link_no.ReplaceAll(link, u"number");
    return trig + link + u" " + GroupDigits(num);
  });
}

icu::UnicodeString EnglishContext::HashIds(const icu::UnicodeString& in) const {

  if (!Has(in, u'#')) return in;
  const Impl& d = *impl_;
  UnicodeString text = d.hash_ident.ReplaceAllFn(in, [](icu::RegexMatcher& m) -> UnicodeString {
    UnicodeString ident = Group(m, 1);
    if (py::StrIsDigit(ident)) {

      return ident.length() >= 4 ? UnicodeString(u"number ") + Digits(ident) : Whole(m);
    }
    return UnicodeString(u"number ") + ident;
  });
  return d.bare_hash.ReplaceAll(text, gb_ ? u"hash" : u"pound");
}

icu::UnicodeString EnglishContext::Emergency(const icu::UnicodeString& text) const {

  if (!Has(text, u"112")) return text;
  const Impl& d = *impl_;
  return d.e112.ReplaceAllFn(text, [&d, &text](icu::RegexMatcher& m) -> UnicodeString {
    int32_t start = Start(m);
    int32_t from = text.moveIndex32(start, -30);
    UnicodeString prev = py::Lower(UnicodeString(text, from, start - from));
    if (Search(d.dial, prev)) return u"one one two";
    return Whole(m);
  });
}

namespace {
UnicodeString CompassWord(const UnicodeString& k) {
  if (k == u"N") return u"North";
  if (k == u"S") return u"South";
  if (k == u"E") return u"East";
  if (k == u"W") return u"West";
  if (k == u"NE") return u"Northeast";
  if (k == u"NW") return u"Northwest";
  if (k == u"SE") return u"Southeast";
  if (k == u"SW") return u"Southwest";
  throw std::out_of_range("compass");
}
}

icu::UnicodeString EnglishContext::Directions(const icu::UnicodeString& in) const {

  const Impl& d = *impl_;
  auto word = [](icu::RegexMatcher& m) { return CompassWord(Group(m, 1)); };
  UnicodeString text = d.dir_street.ReplaceAllFn(in, word);
  text = d.dir_after_number.ReplaceAllFn(text, word);
  return d.dir_suffix.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    UnicodeString sep = Group(m, 2);
    sep.findAndReplace(u".", u"");
    return Group(m, 1) + sep + CompassWord(Group(m, 3)) + Group(m, 4);
  });
}

icu::UnicodeString EnglishContext::DrSt(const icu::UnicodeString& text) const {

  if (!Has(text, u"Dr") && !Has(text, u"dr") && !Has(text, u"St") && !Has(text, u"st")) return text;
  const Impl& d = *impl_;
  return d.dr_st.ReplaceAllFn(text, [&d, &text](icu::RegexMatcher& m) -> UnicodeString {
    UnicodeString word = Group(m, 1);
    bool dot = Participated(m, 2);
    int32_t end = End(m);
    PrevTok prev = PrevToken(text, Start(m));
    UnicodeString nxt;
    bool hasNext = NextToken(text, end, &nxt);
    bool isDr = py::Lower(word) == u"dr";
    UnicodeString title = isDr ? u"Doctor" : u"Saint";
    UnicodeString place = isDr ? u"Drive" : u"Street";
    UnicodeString bare = py::Lower(RStripChars(prev.tok, u".,"));
    bool prevComma = prev.tok.endsWith(u",");

    static const std::set<UnicodeString> kGreetings = {
        u"hello", u"hi",    u"hey",   u"dear",    u"thanks",  u"thank", u"you",    u"goodbye", u"bye", u"welcome",
        u"morning", u"evening", u"afternoon", u"night", u"sorry", u"yes",  u"ok",     u"okay",    u"please",
        u"congratulations", u"congrats", u"cheers", u"howdy", u"greetings", u"pardon"};

    static const IcuRegex compass = Re(
        u"[ \\t]+(?:[NSEW]|NE|NW|SE|SW|North|South|East|West|Northeast|Northwest|Southeast|Southwest)\\.?"
        u"(?!\\w)(?!\\s+[A-Z])");
    if (isDr && (!prev.found || kGreetings.count(bare))) return title;
    if (!isDr && MatchFrom(compass, text, end)) return place;
    if (!isDr && d.titles.count(bare) && !prevComma) return title;

    bool streetBefore = false;
    if (prev.found) {
      if (FullMatch(d.ordinal_token, prev.tok)) {
        streetBefore = true;
      } else {
        UnicodeString b = RStripChars(prev.tok, u".");
        streetBefore = !prev.initial && FullMatch(d.street_word, prev.tok) && !d.titles.count(py::Lower(b));
      }
    }
    if (streetBefore) return place + KeepDot(dot, text, end);
    if (Capitalised(hasNext, nxt) && !AtEnd(text, end)) return title;
    if (d.determiners.count(bare) || prevComma) {
      return isDr && py::StrIsLower(word) ? py::Lower(title) : title;
    }
    if (AtEnd(text, end) || !hasNext) return place + KeepDot(dot, text, end);
    return isDr ? title : place;
  });
}

icu::UnicodeString EnglishContext::PlaceWords(const icu::UnicodeString& in) const {
  const Impl& d = *impl_;
  UnicodeString text = in;

  if (Has(text, u"Ms")) text = d.ms.ReplaceAll(text, u"Miz");
  if (Has(text, u"Ft") || Has(text, u"Mt")) {
    text = d.ft_mt.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
      return UnicodeString(Group(m, 1) == u"Ft" ? u"Fort " : u"Mount ");
    });
  }

  if (Has(text, u'\u00a7')) {
    text = d.sections_range.ReplaceAll(text, u"sections $1 to $2");
    text = d.sections.ReplaceAll(text, u"sections ");
    text = d.section.ReplaceAll(text, u"section ");
  }
  if (Has(text, u"ec")) {
    text = d.sec.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return Cap(u"section ", Group(m, 1)); });
  }
  if (Has(text, u"a sec")) text = d.a_sec.ReplaceAll(text, u"a second");

  if (Has(text, u"Fl") || Has(text, u"FL") || Has(text, u"fl")) {
    const UnicodeString src = text;
    text = d.floor_after.ReplaceAllFn(src, [&src](icu::RegexMatcher& m) {
      return UnicodeString(u" floor") + KeepDot(Participated(m, 1), src, End(m));
    });
    text = d.floor_before.ReplaceAll(text, u"floor ");
  }

  if (Has(text, u"os.")) text = d.numbers.ReplaceAll(text, u"numbers ");
  if (Has(text, u"o.")) {

    static const std::set<UnicodeString> kAnswers = {
        u"said", u"say", u"says", u"saying", u"answered", u"answer", u"answers", u"replied", u"reply", u"replies",
        u"told", u"shouted", u"voted", u"vote", u"votes", u"just", u"simply"};
    const UnicodeString src = text;
    text = d.number.ReplaceAllFn(src, [&src](icu::RegexMatcher& m) -> UnicodeString {
      if (Group(m, 0)[0] == u'n' && kAnswers.count(py::Lower(RStripChars(PrevToken(src, Start(m)).tok, u",")))) {
        return Whole(m);
      }
      return u"number ";
    });
  }

  if (Has(text, u"Ste") || Has(text, u"Apt") || Has(text, u"Rm")) {
    text = d.suite.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
      UnicodeString k = Group(m, 1);
      return UnicodeString(k == u"Ste" ? u"Suite " : k == u"Apt" ? u"Apartment " : u"Room ");
    });
  }
  if (Has(text, u"apt.")) text = d.apt.ReplaceAll(text, u"apartment ");

  if (!Has(text, u'/')) return text;
  const UnicodeString src = text;
  return d.per.ReplaceAllFn(src, [&src](icu::RegexMatcher& m) {
    UnicodeString unit = Group(m, 1);
    UnicodeString word = unit == u"hr" ? u"hour" : unit == u"mo" ? u"month" : unit == u"yr" ? u"year"
                       : unit == u"wk" ? u"week" : unit == u"min" ? u"minute"
                       : unit == u"sec" ? u"second" : unit == u"ea" ? u"each" : unit;
    return UnicodeString(u" per ") + word + KeepDot(Participated(m, 2), src, End(m));
  });
}

icu::UnicodeString EnglishContext::Always(const icu::UnicodeString& text) const {
  const Impl& d = *impl_;
  return d.always_re->ReplaceAllFn(text, [&d](icu::RegexMatcher& m) {
    UnicodeString key = Group(m, 1);
    return Cap(d.always.at(py::Lower(key)), key);
  });
}

icu::UnicodeString EnglishContext::Weekdays(const icu::UnicodeString& text) const {

  if (!Has(text, u"Mon") && !Has(text, u"Tue") && !Has(text, u"Wed") && !Has(text, u"Thu") &&
      !Has(text, u"Fri") && !Has(text, u"Sat") && !Has(text, u"Sun")) {
    return text;
  }
  const Impl& d = *impl_;
  Probe before(*d.near_before, text), after(*d.near_after, text), dated(*d.dated, text);
  return d.weekday_re->ReplaceAllFn(text, [&](icu::RegexMatcher& m) -> UnicodeString {
    int32_t start = Start(m), end = End(m);
    bool nearDay = before.SearchIn(0, start) || after.MatchFrom(end);
    bool isDated = dated.MatchFrom(end);
    PrevTok prev = PrevToken(text, start);
    UnicodeString p = py::Lower(prev.tok);
    bool cue = p == u"on" || p == u"every" || p == u"until" || p == u"till" || p == u"by" ||
               p == u"from" || p == u"next" || p == u"last" || p == u"this" || p == u"through" ||
               p == u"thru";
    if (nearDay || isDated || cue) {
      return d.weekdays.at(py::Lower(Group(m, 1))) + KeepDot(Participated(m, 2), text, end);
    }
    return Whole(m);
  });
}

icu::UnicodeString EnglishContext::SlashDates(const icu::UnicodeString& text) const {

  if (!Has(text, u'/')) return text;
  const Impl& d = *impl_;
  bool day_first = gb_;
  if (!day_first) {
    d.slash_day_first.ReplaceAllFn(text, [&](icu::RegexMatcher& m) {

      if (Group(m, 1) != UnicodeString(u"10") ||
          d.date_cues.count(py::Lower(RStripChars(PrevToken(text, Start(m)).tok, u",")))) {
        day_first = true;
      }
      return UnicodeString();
    });
    if (day_first && (Search(d.slash_month_first, text) || Has(py::Lower(text), u"vision"))) day_first = false;
  }
  Probe ends(d.slash_ends, text);
  return d.slash.ReplaceAllFn(text, [&](icu::RegexMatcher& m) -> UnicodeString {
    UnicodeString a = Group(m, 1), b = Group(m, 2);
    int ia = std::stoi(py::IntDigits(a)), ib = std::stoi(py::IntDigits(b));
    int month = day_first ? ib : ia, day = day_first ? ia : ib;
    if (!(1 <= month && month <= 12 && 1 <= day && day <= tables::kCtxDaysInMonth[month - 1])) {
      return Whole(m);
    }
    int32_t start = Start(m);
    UnicodeString prev = py::Lower(RStripChars(PrevToken(text, start).tok, u","));
    UnicodeString prev2 = py::Lower(SecondPrevToken(text, start));
    bool zero = (a.countChar32() == 2 && a[0] == u'0') || (b.countChar32() == 2 && b[0] == u'0');
    bool cue = d.date_cues.count(prev) > 0;
    bool end = ends.MatchFrom(End(m));
    bool ratio = d.ratio_cues.count(prev) || (prev2 != u"a" && prev2 != u"an" && d.ratio_cues.count(prev2));
    if (ratio && !zero) return Whole(m);
    static const std::set<std::pair<int, int>> kFractions = {
        {1, 2}, {1, 3}, {2, 3}, {1, 4}, {3, 4}, {1, 5}, {2, 5}, {3, 5}, {4, 5}, {1, 6}, {1, 8}, {3, 8}};

    static const IcuRegex sentence_end = Re(u"\\s*(?:$|[.!?](?:\\s|$))");
    const bool fraction = kFractions.count({ia, ib}) ||
                          (ia < ib && (ib <= 10 || ib == 12 || ib == 16) && MatchFrom(sentence_end, text, End(m)));
    if (zero || cue || (end && !fraction)) {
      UnicodeString ord = tables::kCtxOrdinals[day];
      UnicodeString name = tables::kCtxMonthNames[month - 1];
      if (day_first) return ord + u" of " + name;
      return name + u" " + ord;
    }
    return Whole(m);
  });
}

}
