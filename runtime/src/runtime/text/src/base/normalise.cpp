#include "normaliser/base/Normaliser.h"

#include <algorithm>
#include <fstream>
#include <sstream>

#include <unicode/uchar.h>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/Symbols.h"

namespace normaliser {

namespace {

IcuRegex PyRe(const icu::UnicodeString& python_pattern) { return py::CompileRegex(python_pattern); }
std::unique_ptr<IcuRegex> MakePyRe(const icu::UnicodeString& python_pattern) {
  return std::make_unique<IcuRegex>(py::TranslateRegex(python_pattern), py::kRegexFlags);
}

icu::UnicodeString FoldFullwidth(const icu::UnicodeString& text) {
  icu::UnicodeString out;
  for (int32_t i = 0; i < text.length(); ++i) {
    UChar32 c = text.char32At(i);
    if (c >= 0xFF01 && c <= 0xFF5E) {
      out.append(static_cast<UChar32>(c - 0xFEE0));
    } else if (c == 0x3000) {
      out.append(static_cast<UChar32>(0x20));
    } else {
      out.append(c);
    }
    if (c > 0xFFFF) ++i;
  }
  return out;
}

int32_t Utf16Advance(const icu::UnicodeString& s, int32_t i) {
  return (s.char32At(i) > 0xFFFF) ? i + 2 : i + 1;
}

}

std::set<icu::UnicodeString> Normaliser::DefaultCapsWordSkip() {
  return {
      u"OK", u"OKAY", u"NO", u"YES", u"GO", u"STOP", u"HELP", u"HI", u"HEY",
      u"WOW", u"OMG", u"LOL", u"HAHA", u"WARNING", u"DANGER", u"CAUTION",
      u"NOTE", u"FREE", u"NEW", u"SALE", u"SOLD", u"OPEN", u"CLOSED", u"EXIT",
      u"PUSH", u"PULL", u"MENU", u"LOVE", u"HATE", u"COOL", u"NICE", u"GOOD",
      u"BAD", u"HOT", u"BIG", u"WIN", u"WINNER", u"END", u"THE", u"AND", u"FOR",
      u"YOU", u"NOW", u"OFF", u"ON", u"UP", u"IN", u"OUT",
  };
}

icu::UnicodeString Normaliser::DefaultQuotePauseChars() {
  return icu::UnicodeString(u"“”„‟«»‹›‚"
                             u"「」『』");
}

icu::UnicodeString Normaliser::DefaultBracketPauseChars() {
  return icu::UnicodeString(u"[]{}"
                             u"［］｛｝"
                             u"〈〉《》【】〔〕"
                             u"〖〗〘〙〚〛");
}

Normaliser::Normaliser() = default;

const IcuRegex& Normaliser::RepeatedPunctRe() { return symbols::RepeatedPunct(); }

const IcuRegex& Normaliser::RomanTokenRe() {
  static const IcuRegex re = PyRe(u"(?<!\\w)([MDCLXVI]{2,})(?!\\w)");
  return re;
}
const std::set<icu::UnicodeString>& Normaliser::RomanDenylist() {
  static const std::set<icu::UnicodeString> s = {
      u"CD", u"DVD", u"MIX", u"ML", u"MC", u"MD", u"DI", u"LI", u"DC",
      u"CIV", u"DID", u"DIM", u"MID", u"MIL", u"LID", u"CILL", u"MILL", u"DILL",
  };
  return s;
}
const IcuRegex& Normaliser::RomanValidatorRe() {
  static const IcuRegex re = PyRe(u"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$");
  return re;
}
const std::set<icu::UnicodeString>& Normaliser::RomanAcronymDenylist() {
  static const std::set<icu::UnicodeString> s = {
      u"MIX", u"MILL", u"DILL", u"CILL", u"DIV", u"CIV", u"LIV", u"DIM", u"MID",
      u"CD", u"DC", u"MD", u"MI", u"CM", u"MC", u"CC",
  };
  return s;
}

bool Normaliser::IsSentenceEndChar(UChar32 c) const {

  return c <= 0xFFFF ? sentence_end_chars_.indexOf(static_cast<char16_t>(c)) >= 0
                     : sentence_end_chars_.indexOf(c) >= 0;
}

icu::UnicodeString Normaliser::UpperRunClass() const { return u"A-Z"; }

icu::UnicodeString Normaliser::EscapeRegexLiteral(const icu::UnicodeString& literal) {
  static const icu::UnicodeString kSpecial(u"\\^$.|?*+()[]{}-");
  icu::UnicodeString out;
  for (int32_t i = 0; i < literal.length(); ++i) {
    UChar32 c = literal.char32At(i);
    if (c <= 0xFFFF && kSpecial.indexOf(static_cast<UChar>(c)) >= 0) out.append(u'\\');
    out.append(c);
    i = Utf16Advance(literal, i) - 1;
  }
  return out;
}

icu::UnicodeString Normaliser::DelimPausePattern() const {

  auto escapeCharClass = [](const icu::UnicodeString& chars) {
    icu::UnicodeString out;
    for (int32_t i = 0; i < chars.length(); ++i) {
      UChar32 c = chars.char32At(i);
      if (c == u'[' || c == u']' || c == u'\\' || c == u'^' || c == u'-') out.append(u'\\');
      out.append(c);
      i = Utf16Advance(chars, i) - 1;
    }
    return out;
  };

  if (keep_marks_.empty()) {
    icu::UnicodeString all = quote_pause_chars_ + bracket_pause_chars_;
    return icu::UnicodeString(u"(?<!\\d)\"|[") + escapeCharClass(all) + u"]";
  }
  icu::UnicodeString quote, bracket;
  for (int32_t i = 0; i < quote_pause_chars_.length(); ++i) {
    UChar32 c = quote_pause_chars_.char32At(i);
    if (!keep_marks_.count(c)) quote.append(c);
    i = Utf16Advance(quote_pause_chars_, i) - 1;
  }
  for (int32_t i = 0; i < bracket_pause_chars_.length(); ++i) {
    UChar32 c = bracket_pause_chars_.char32At(i);
    if (!keep_marks_.count(c)) bracket.append(c);
    i = Utf16Advance(bracket_pause_chars_, i) - 1;
  }
  std::vector<icu::UnicodeString> parts;
  if (!keep_marks_.count(u'"')) parts.push_back(u"(?<!\\d)\"");
  icu::UnicodeString charclass = quote + bracket;
  if (!charclass.isEmpty()) parts.push_back(icu::UnicodeString(u"[") + escapeCharClass(charclass) + u"]");
  if (parts.empty()) return u"(?!x)x";
  icu::UnicodeString result;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) result += u"|";
    result += parts[i];
  }
  return result;
}

void Normaliser::FinalizeSetup() {

  icu::UnicodeString delim = DelimPausePattern();
  delim_pause_re_ = MakePyRe(delim);
  stray_squote_re_ = MakePyRe(stray_squote_pattern_);

  icu::UnicodeString pauseEsc = EscapeRegexLiteral(pause_mark_);
  delim_with_space_re_ = MakePyRe(icu::UnicodeString(u"\\s*(?:") + delim + u")\\s*");
  collapse_pause_re_ = MakePyRe(pauseEsc + u"(\\s*" + pauseEsc + u")+");
  leading_pause_re_ = MakePyRe(icu::UnicodeString(u"^\\s*") + pauseEsc + u"\\s*");
  punct_cleaner_re_ = MakePyRe(punct_cleaner_pattern_);
  acronym_no_period_re_ = MakePyRe(acronym_no_period_pattern_);
  acronym_re_ = MakePyRe(acronym_pattern_);
  hyphenated_re_ = MakePyRe(hyphenated_pattern_);
  trailing_pause_re_ = MakePyRe(trailing_pause_pattern_);

  upper_run_class_ = UpperRunClass();
  acronym_hyphen_re_ =
      MakePyRe(icu::UnicodeString(u"([") + upper_run_class_ + u"]{2,})-(?=[^\\W\\d_])");

  fraction_res_.clear();
  for (const auto& entry : fractions_) {
    fraction_res_.push_back(MakePyRe(icu::UnicodeString(u"(?<!\\d)(?<!\\d/)") + py::EscapeRegex(entry.first) +
                                     u"(?!\\d|/\\d)"));
  }
}

icu::UnicodeString Normaliser::NormaliseQuotes(const icu::UnicodeString& text) const {
  static const IcuRegex curlyApostrophe(u"[‘’ʼ]");
  icu::UnicodeString t = curlyApostrophe.ReplaceAll(text, u"'");
  t = stray_squote_re_->ReplaceAll(t, u"");
  icu::UnicodeString pauseSp = pause_mark_ + u" ";
  t = delim_with_space_re_->ReplaceAllFn(t, [&pauseSp](icu::RegexMatcher&) { return pauseSp; });
  t = collapse_pause_re_->ReplaceAllFn(t, [this](icu::RegexMatcher&) { return pause_mark_; });
  t = leading_pause_re_->ReplaceAll(t, u"");
  return py::RStrip(t);
}

icu::UnicodeString Normaliser::SlashToDisjunction(const icu::UnicodeString& text) const {
  if (disjunction_word_.isEmpty()) return text;
  static const IcuRegex re = PyRe(u"(?<!\\w)([^\\W\\d_]{3,})\\s*/\\s*([^\\W\\d_]{3,})(?!\\w)");
  icu::UnicodeString dw = disjunction_word_;
  return re.ReplaceAllFn(text, [&dw](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString a = m.group(1, status), b = m.group(2, status);
    if (py::Lower(a) == dw || py::Lower(b) == dw) return a + u" " + b;
    return a + u" " + dw + u" " + b;
  });
}

icu::UnicodeString Normaliser::BracketsToPause(const icu::UnicodeString& text) const {

  static const IcuRegex openRe = PyRe(u"\\s*[(\\[{]\\s*");
  static const IcuRegex closeRe = PyRe(u"\\s*[)\\]}]\\s*");
  icu::UnicodeString pauseSp = pause_mark_ + u" ";
  auto lit = [&pauseSp](icu::RegexMatcher&) { return pauseSp; };
  icu::UnicodeString t = openRe.ReplaceAllFn(text, lit);
  t = closeRe.ReplaceAllFn(t, lit);
  return t;
}

namespace {

icu::UnicodeString ReplaceLiteral(icu::UnicodeString t, const icu::UnicodeString& from,
                                  const icu::UnicodeString& to) {
  if (from.isEmpty()) return t;
  int32_t pos = 0;
  while ((pos = t.indexOf(from, pos)) >= 0) {
    t.replace(pos, from.length(), to);
    pos += to.length();
  }
  return t;
}
}

icu::UnicodeString Normaliser::StripProblemPunctuation(const icu::UnicodeString& text) const {
  icu::UnicodeString t = text;
  static const IcuRegex slashBackslash = PyRe(u"[\\\\/]+");
  static const IcuRegex multiSpace = PyRe(u"[ \\t]{2,}");
  t = ReplaceLiteral(t, u"°", icu::UnicodeString(u" ") + degree_word_ + u" ");
  t = ReplaceLiteral(t, u"%", icu::UnicodeString(u" ") + percent_word_ + u" ");
  t = ReplaceLiteral(t, u"&", icu::UnicodeString(u" ") + ampersand_word_ + u" ");
  t = slashBackslash.ReplaceAll(t, u" ");
  t = BracketsToPause(t);
  if (!keep_marks_.count(u';')) t = ReplaceLiteral(t, u";", pause_mark_);
  if (!keep_marks_.count(u':')) t = ReplaceLiteral(t, u":", pause_mark_);

  for (int32_t i = 0; i < extra_pause_chars_.length();) {
    UChar32 ch = extra_pause_chars_.char32At(i);
    i += U16_LENGTH(ch);
    if (!keep_marks_.count(ch)) t = ReplaceLiteral(t, icu::UnicodeString(ch), pause_mark_);
  }
  t = multiSpace.ReplaceAll(t, u" ");
  return t;
}

icu::UnicodeString Normaliser::ApplySentenceFinal(const icu::UnicodeString& result_in) const {
  icu::UnicodeString result = result_in;

  static const IcuRegex redundantDotAfterTerminal = PyRe(u"([!?！？؟۔।。])\\.(?!\\d)");
  result = redundantDotAfterTerminal.ReplaceAll(result, u"$1");

  static const IcuRegex redundantAfterTerminal =
      PyRe(u"([!?۔؟।。！？]|(?<!\\d)\\.)[\\s,،:;]*[,،:;][\\s,،:;]*");
  result = redundantAfterTerminal.ReplaceAll(result, u"$1 ");

  static const IcuRegex gluedPause = PyRe(u"([,،])(?=[^\\s\\d,،])");
  result = gluedPause.ReplaceAll(result, u"$1 ");

  static const IcuRegex spaceBeforePause = PyRe(u"\\s+([,،])");
  result = spaceBeforePause.ReplaceAll(result, u"$1");

  static const IcuRegex leadingPause = PyRe(u"^[\\s,،:;]+");
  result = leadingPause.ReplaceAll(result, u"");

  result = trailing_pause_re_->ReplaceAll(result, u"");

  if (!result.isEmpty() && !IsSentenceEndChar(result.char32At(result.length() - 1))) {
    result += sentence_final_;
  }

  static const IcuRegex redundantBeforeTerminal = PyRe(u"[\\s,،:;\\-]+([.!?。！？۔؟।…])");
  result = redundantBeforeTerminal.ReplaceAll(result, u"$1");

  static const IcuRegex multiSpace = PyRe(u"[ \\t]{2,}");
  result = multiSpace.ReplaceAll(result, u" ");
  return result;
}

icu::UnicodeString Normaliser::ExpandHashtagNumbers(const icu::UnicodeString& text) const {
  icu::UnicodeString prefix = hashtag_prefix_;
  return symbols::HashtagNumber().ReplaceAllFn(text, [this, &prefix](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    std::string digits = ToUtf8(m.group(1, status));
    return prefix + u" " + FromUtf8(utils_->ExpandNumber(digits));
  });
}

icu::UnicodeString Normaliser::ExpandVersionNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString prefix = version_prefix_, sep = version_separator_;

  auto dotted = [this, &sep](const icu::UnicodeString& parts) {
    icu::UnicodeString out;
    int32_t from = 0;
    while (from <= parts.length()) {
      int32_t dot = parts.indexOf(u'.', from);
      if (dot < 0) dot = parts.length();
      std::string part = ToUtf8(icu::UnicodeString(parts, from, dot - from));
      if (from > 0) out += sep;
      size_t z = 0;
      while (z + 1 < part.size() && part[z] == '0') out += FromUtf8(utils_->ExpandNumber("0")) + u" ", ++z;
      out += FromUtf8(utils_->ExpandNumber(part.substr(z)));
      from = dot + 1;
    }
    return out;
  };
  icu::UnicodeString text = text_in;
  text = symbols::VersionNumber().ReplaceAllFn(text, [this, &prefix, &sep](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    std::string parts = ToUtf8(m.group(1, status));
    static const IcuRegex splitRe(u"[.,]");
    icu::UnicodeString out = prefix + u" ";
    bool first = true;

    std::string cur;
    for (char c : parts) {
      if (c == '.' || c == ',') {
        if (!first) out += sep;
        out += FromUtf8(utils_->ExpandNumber(cur));
        first = false;
        cur.clear();
      } else {
        cur += c;
      }
    }
    if (!first) out += sep;
    out += FromUtf8(utils_->ExpandNumber(cur));
    return out;
  });
  if (dotted_numbers_) {

    static const IcuRegex named = py::CompileRegex(
        u"\\b(versi[oó]n|version|Version|versão|firmware|Firmware|iOS|iPadOS|Android|macOS|Python|Windows|Ubuntu|"
        u"Debian|Linux|Bluetooth|USB|HDMI|PHP|Java|Node|Chrome|Firefox|Wi-Fi|WiFi)(\\s+)(\\d+(?:\\.\\d+)+)(?![\\d.,]*\\d)");
    text = named.ReplaceAllFn(text, [&dotted](icu::RegexMatcher& m) {
      UErrorCode s = U_ZERO_ERROR;
      return m.group(1, s) + m.group(2, s) + dotted(m.group(3, s));
    });

    static const IcuRegex multi = py::CompileRegex(u"(?<![\\d.,€$£¥])(\\d+(?:\\.\\d+){2,})(?![\\d.,]*\\d)");
    static const IcuRegex phone = py::CompileRegex(u"^(?:0\\d+(?:\\.\\d{2,})+|\\d{3}\\.\\d{3}\\.\\d{4})$");
    static const IcuRegex thousands = py::CompileRegex(u"^\\d{1,3}(?:\\.\\d{3})+$");
    static const IcuRegex date = py::CompileRegex(u"^\\d{1,2}\\.\\d{1,2}\\.(?:\\d{2}|\\d{4})$");
    text = multi.ReplaceAllFn(text, [&dotted](icu::RegexMatcher& m) {
      UErrorCode s = U_ZERO_ERROR;
      icu::UnicodeString parts = m.group(1, s);
      if (!thousands.FindAll(parts).empty() || !date.FindAll(parts).empty() || !phone.FindAll(parts).empty()) return parts;
      return dotted(parts);
    });
  }
  return text;
}

const icu::UnicodeString* Normaliser::FindFraction(const icu::UnicodeString& key) const {
  for (const auto& entry : fractions_) {
    if (entry.first == key) return &entry.second;
  }
  return nullptr;
}

icu::UnicodeString Normaliser::ExpandFractionTable(const icu::UnicodeString& text) const {
  icu::UnicodeString t = text;

  for (size_t k = 0; k < fractions_.size(); ++k) {
    const icu::UnicodeString& expansion = fractions_[k].second;
    t = fraction_res_[k]->ReplaceAllFn(t, [&expansion](icu::RegexMatcher&) { return expansion; });
  }
  for (const auto& [ch, numDen] : symbols::UnicodeFractions()) {
    icu::UnicodeString chStr(ch);
    if (t.indexOf(chStr) < 0) continue;
    icu::UnicodeString key = icu::UnicodeString() + std::to_string(numDen.first).c_str() +
                              u"/" + std::to_string(numDen.second).c_str();
    const icu::UnicodeString* found = FindFraction(key);
    t = ReplaceLiteral(t, chStr, found ? *found : key);
  }
  return t;
}

icu::UnicodeString Normaliser::ExpandFractions(const icu::UnicodeString& text) const {
  return ExpandFractionTable(text);
}

bool Normaliser::IsRomanNumeral(const icu::UnicodeString& input) const {
  icu::UnicodeString upper = py::Upper(input);
  if (input.length() < 2) return false;
  for (int32_t i = 0; i < input.length(); ++i) {
    if (input.char32At(i) > 0x7F) return false;
  }
  if (RomanAcronymDenylist().count(upper)) return false;
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> m(
      const_cast<icu::RegexPattern&>(RomanValidatorRe().Pattern()).matcher(upper, status));
  return U_SUCCESS(status) && m->find(status) && U_SUCCESS(status);
}

icu::UnicodeString Normaliser::ExpandRomanNumerals(const icu::UnicodeString& text) const {
  return RomanTokenRe().ReplaceAllFn(text, [this, &text](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString tok = m.group(1, status);
    const icu::UnicodeString upper = py::Upper(tok);
    if (RomanDenylist().count(upper)) return tok;

    {
      UErrorCode vs = U_ZERO_ERROR;
      std::unique_ptr<icu::RegexMatcher> v(const_cast<icu::RegexPattern&>(RomanValidatorRe().Pattern()).matcher(upper, vs));
      if (U_FAILURE(vs) || !v->find(vs) || U_FAILURE(vs)) return tok;
      if (upper == u"XL") return tok;
      UErrorCode ps = U_ZERO_ERROR;
      const int32_t a = m.start(1, ps), b = m.end(1, ps);

      if ((a > 0 && u_isdigit(text.charAt(a - 1))) || (a > 1 && text.charAt(a - 1) == u' ' && u_isdigit(text.charAt(a - 2)))) return tok;
      (void) b;
    }
    try {
      std::string n = utils_->ConvertRomanToNumber(ToUtf8(tok));
      return FromUtf8(n);
    } catch (...) {
      return tok;
    }
  });
}

icu::UnicodeString Normaliser::NormalizeNumbers(const icu::UnicodeString& text) const {

  return text;
}

icu::UnicodeString Normaliser::ExpandSigns(const icu::UnicodeString& text) const {
  if (sign_minus_word_.isEmpty()) return text;
  icu::UnicodeString t = text;
  if (!sign_ge_word_.isEmpty()) {
    t.findAndReplace(u"≥", u" " + sign_ge_word_ + u" ");
    t.findAndReplace(u"≤", u" " + sign_le_word_ + u" ");
  }
  const icu::UnicodeString minus = sign_minus_word_;
  static const IcuRegex sum = PyRe(u"(?<=\\d)\\s+-\\s+(?=\\d+(?:[.,]\\d+)?\\s*=)");
  t = sum.ReplaceAllFn(t, [&minus](icu::RegexMatcher&) { return u" " + minus + u" "; });
  static const IcuRegex money = PyRe(u"(?<![\\w\\d])-\\s?(?=\\d[\\d.,]*\\s?(?:€|\\$|£|EUR\\b|USD\\b|CHF\\b)|(?:R\\$|[€$£])\\s?\\d)");
  t = money.ReplaceAllFn(t, [&minus](icu::RegexMatcher&) { return minus + u" "; });
  return t;
}

icu::UnicodeString Normaliser::ExpandYearRanges(const icu::UnicodeString& text) const {
  if (year_range_word_.isEmpty()) return text;
  static const IcuRegex years = PyRe(u"(?<![\\d.,/\\-])((?:1[5-9]|20)\\d\\d)\\s?[-–]\\s?((?:1[5-9]|20)\\d\\d)(?![\\d]|[.,/\\-]\\d)");
  const icu::UnicodeString word = year_range_word_;
  return years.ReplaceAllFn(text, [&word](icu::RegexMatcher& m) {
    UErrorCode s = U_ZERO_ERROR;
    const icu::UnicodeString a = m.group(1, s), b = m.group(2, s);
    if (std::stoi(ToUtf8(b)) <= std::stoi(ToUtf8(a))) return m.group(0, s);
    return a + u" " + word + u" " + b;
  });
}

icu::UnicodeString Normaliser::ExpandAbbreviations(const icu::UnicodeString& text) const {
  icu::UnicodeString t = text;
  if (abbreviations_) for (const auto& [re, replacement] : *abbreviations_) t = re.ReplaceAll(t, replacement);
  if (shortenings_) for (const auto& [re, replacement] : *shortenings_) t = re.ReplaceAll(t, replacement);
  return t;
}

icu::UnicodeString Normaliser::Dehyphen(const icu::UnicodeString& text) const {

  return hyphenated_re_->ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString w = m.group(status);
    w.findAndReplace(u"-", u" ");
    return w;
  });
}

icu::UnicodeString Normaliser::TransliterateForeignAccents(const icu::UnicodeString& text,
                                                             const icu::UnicodeString& keep) {
  icu::UnicodeString out;
  for (int32_t i = 0; i < text.length(); ++i) {
    UChar32 c = text.char32At(i);
    if ((c <= 0xFFFF && keep.indexOf(static_cast<UChar>(c)) >= 0) || (c <= 0x7F)) {
      out.append(c);
      i = Utf16Advance(text, i) - 1;
      continue;
    }
    icu::UnicodeString ch(c);

    const icu::UnicodeString decomposed = py::Nfkd(ch);
    icu::UnicodeString base;
    for (int32_t j = 0; j < decomposed.length(); ++j) {
      UChar32 dc = decomposed.char32At(j);
      if (u_getCombiningClass(dc) == 0) base.append(dc);
      j = Utf16Advance(decomposed, j) - 1;
    }
    bool baseIsAsciiAlpha = !base.isEmpty();
    for (int32_t j = 0; j < base.length(); ++j) {
      UChar32 bc = base.char32At(j);
      if (bc > 0x7F || !u_isalpha(bc)) { baseIsAsciiAlpha = false; break; }
      j = Utf16Advance(base, j) - 1;
    }
    out.append(baseIsAsciiAlpha ? base : ch);
    i = Utf16Advance(text, i) - 1;
  }
  return out;
}

std::map<std::string, std::vector<std::string>> Normaliser::LookupDictionary(
    const std::string& ipa_dict_path) {
  std::map<std::string, std::vector<std::string>> result;
  std::ifstream f(ipa_dict_path);
  std::string line;
  static const IcuRegex parenDigit = PyRe(u"\\(\\d\\)");
  while (std::getline(f, line)) {
    if (line.rfind(";;;", 0) == 0) continue;
    std::istringstream iss(line);
    std::string word, sep, pronun;
    iss >> word >> sep;
    std::getline(iss, pronun);
    if (!pronun.empty() && pronun.front() == ' ') pronun.erase(0, 1);
    for (auto& c : word) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (parenDigit.FindAll(FromUtf8(word)).size() > 0 && word.size() > 3) {
      word = word.substr(0, word.size() - 3);
    }
    result[word].push_back(pronun);
  }
  return result;
}

std::set<std::string> Normaliser::LoadProfanity(const std::string& profanity_path) {
  std::set<std::string> result;
  std::ifstream f(profanity_path);
  std::string line;
  while (std::getline(f, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
      line.pop_back();
    if (!line.empty()) result.insert(line);
  }
  return result;
}

std::map<icu::UnicodeString, icu::UnicodeString> Normaliser::AcronymsDict(
    const std::string& base_acronyms_path, const std::string& language_acronyms_path) {
  auto loadFile = [](const std::string& path) {
    std::map<icu::UnicodeString, icu::UnicodeString> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
      while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
      std::istringstream iss(line);
      std::vector<std::string> parts;
      std::string tok;
      while (iss >> tok) parts.push_back(tok);
      if (parts.size() >= 2) out[FromUtf8(parts.front())] = FromUtf8(parts.back());
    }
    return out;
  };
  std::map<icu::UnicodeString, icu::UnicodeString> result = loadFile(base_acronyms_path);
  for (auto& [k, v] : loadFile(language_acronyms_path)) result[k] = v;
  return result;
}

std::string Normaliser::operator()(const std::string& input) const {
  icu::UnicodeString original = FromUtf8(input);
  try {
    icu::UnicodeString inp = py::Strip(original);

    static const IcuRegex nbsp(u"[\\u00a0\\u202f\\u2009\\u2007\\u2008]");
    inp = nbsp.ReplaceAll(inp, u" ");
    inp.findAndReplace(icu::UnicodeString(u"−"), u"-");
    static const IcuRegex zeroWidth(u"[﻿​‍‎‏⁠]");
    inp = zeroWidth.ReplaceAll(inp, u"");

    inp = NormaliseQuotes(inp);

    inp = FoldFullwidth(inp);

    icu::UnicodeString pauseSp = pause_mark_ + u" ";
    auto pauseLit = [&pauseSp](icu::RegexMatcher&) { return pauseSp; };
    static const IcuRegex ellipsis(u"\\.{3,}|…+");
    inp = ellipsis.ReplaceAllFn(inp, pauseLit);

    if (!skip_nfkc_) {
      inp.findAndReplace(icu::UnicodeString(u"™"), u" trademark");
      inp.findAndReplace(icu::UnicodeString(u"®"), u" registered");
      for (const auto& [ch, numDen] : symbols::UnicodeFractions()) {
        icu::UnicodeString chStr(ch);
        icu::UnicodeString repl = icu::UnicodeString() + std::to_string(numDen.first).c_str() +
                                   u"/" + std::to_string(numDen.second).c_str();
        inp = ReplaceLiteral(inp, chStr, repl);
      }
      inp = py::Nfkc(inp);
    }

    inp = ExpandAbbreviations(inp);
    inp = ExpandSigns(inp);
    inp = SlashToDisjunction(inp);
    inp = NormalizeNumbers(inp);
    inp = Dehyphen(inp);

    inp = ExpandSymbols(inp);
    static const IcuRegex fusionProne = PyRe(u"[@/_\\\\|]+");
    inp = fusionProne.ReplaceAll(inp, u" ");
    static const IcuRegex dashToPause = PyRe(u"\\s+-+\\s+|\\s*[—–‒―]\\s*");
    inp = dashToPause.ReplaceAllFn(inp, pauseLit);

    static const IcuRegex dottedAcronymSuffix = PyRe(u"((?:[A-Za-z]\\.){2,})-(?=[^\\W\\d_])");
    inp = dottedAcronymSuffix.ReplaceAll(inp, u"$1 ");
    inp = RemoveSymbols(inp);

    inp = RepeatedPunctRe().ReplaceAll(inp, u"$1");
    static const IcuRegex doubleComma = PyRe(u"([,،])(?:\\s*[,،])+");
    inp = doubleComma.ReplaceAll(inp, u"$1");

    std::vector<icu::UnicodeString> acronyms = acronym_re_->FindAll(inp);
    std::vector<icu::UnicodeString> acronymsNoPeriod = acronym_no_period_re_->FindAll(inp);

    inp = acronym_hyphen_re_->ReplaceAllFn(inp, [this](icu::RegexMatcher& m) {
      UErrorCode status = U_ZERO_ERROR;
      icu::UnicodeString g1 = m.group(1, status);
      return g1 + (IsRomanNumeral(g1) ? icu::UnicodeString(u"-") : icu::UnicodeString(u" "));
    });

    std::set<icu::UnicodeString> dotted(acronyms.begin(), acronyms.end());
    std::vector<icu::UnicodeString> allAcronyms = acronyms;
    allAcronyms.insert(allAcronyms.end(), acronymsNoPeriod.begin(), acronymsNoPeriod.end());
    std::stable_sort(allAcronyms.begin(), allAcronyms.end(),
                     [](const icu::UnicodeString& a, const icu::UnicodeString& b) {
                       return a.countChar32() > b.countChar32();
                     });
    for (const icu::UnicodeString& acr : allAcronyms) {
      icu::UnicodeString clean = acr;
      clean.findAndReplace(u".", u"");
      if (caps_word_skip_.count(py::Upper(clean))) continue;
      auto it = acronyms_.find(clean);
      const icu::UnicodeString replacement = (it != acronyms_.end()) ? it->second : Speller(clean);

      bool isDotted = dotted.count(acr) > 0;
      icu::UnicodeString pattern;
      if (!isDotted) pattern += icu::UnicodeString(u"(?<![") + upper_run_class_ + u"])";
      pattern += icu::UnicodeString(u"(") + py::EscapeRegex(acr) + u")";
      if (!isDotted) pattern += icu::UnicodeString(u"(?![") + upper_run_class_ + u"])";
      IcuRegex acrRe = PyRe(pattern);
      const icu::UnicodeString subject = inp;
      inp = acrRe.ReplaceAllFn(subject, [&subject, &replacement](icu::RegexMatcher& m) {
        UErrorCode status = U_ZERO_ERROR;
        int32_t start = m.start(status);
        bool prevAlpha = start > 0 && py::IsAlpha(subject.char32At(start - 1));
        return prevAlpha ? icu::UnicodeString(u" ") + replacement : replacement;
      });
    }

    std::vector<icu::UnicodeString> words;
    {
      int32_t from = 0;
      while (true) {
        int32_t sp = inp.indexOf(u' ', from);
        if (sp < 0) {
          words.emplace_back(inp, from);
          break;
        }
        words.emplace_back(inp, from, sp - from);
        from = sp + 1;
      }
    }
    static const icu::UnicodeString kPunctuation = u",.!?-:;\"—";
    std::vector<icu::UnicodeString> normaliseResult;
    for (const icu::UnicodeString& word : words) {
      if (word.isEmpty()) continue;
      bool allPunct = true;
      for (int32_t i = 0; i < word.length(); ++i) {
        UChar32 c = word.char32At(i);
        if (c > 0xFFFF || kPunctuation.indexOf(static_cast<UChar>(c)) < 0) { allPunct = false; break; }
        i = Utf16Advance(word, i) - 1;
      }
      if (allPunct) { normaliseResult.push_back(word); continue; }

      UErrorCode status = U_ZERO_ERROR;
      std::unique_ptr<icu::RegexMatcher> m(
          const_cast<icu::RegexPattern&>(punct_cleaner_re_->Pattern()).matcher(word, status));
      if (U_FAILURE(status) || !m->lookingAt(status) || U_FAILURE(status)) {
        normaliseResult.push_back(word);
        continue;
      }
      UErrorCode gs = U_ZERO_ERROR;
      icu::UnicodeString g1 = m->group(1, gs), g2 = m->group(2, gs), g4 = m->group(4, gs);
      int32_t matchEnd = m->end(gs);
      if (!g1.isEmpty()) normaliseResult.push_back(g1);
      if (!g4.isEmpty()) normaliseResult.push_back(g2 + g4);
      else normaliseResult.push_back(g2);

      if (matchEnd < word.length()) {
        icu::UnicodeString tail(word, matchEnd);
        if (py::IsAlnum(tail.char32At(0))) normaliseResult.push_back(tail);
        else normaliseResult.back() += tail;
      }
    }
    icu::UnicodeString result;
    for (size_t i = 0; i < normaliseResult.size(); ++i) {
      if (i > 0) result += u" ";
      result += normaliseResult[i];
    }

    static const IcuRegex spaceBeforeTerminal(u" +([.!?])");
    result = spaceBeforeTerminal.ReplaceAll(result, u"$1");
    static const IcuRegex commaRun = PyRe(u",(\\s*,)+");
    result = commaRun.ReplaceAll(result, u",");
    static const IcuRegex commaBeforeKept = PyRe(u"[,،]\\s*([;:])");
    result = commaBeforeKept.ReplaceAll(result, u"$1");
    static const IcuRegex commaAfterKept = PyRe(u"([;:])\\s*[,،]");
    result = commaAfterKept.ReplaceAll(result, u"$1");

    if (cap_initial_number_) {
      icu::UnicodeString trimmedOriginal = py::Strip(original);
      if (!trimmedOriginal.isEmpty() && py::IsStrDigit(trimmedOriginal.char32At(0))) {
        for (int32_t i = 0; i < result.length(); ++i) {
          UChar c = result.charAt(i);
          if ((c >= u'a' && c <= u'z') || (c >= u'A' && c <= u'Z')) {
            if (c >= u'a') result.setCharAt(i, static_cast<UChar>(c - u'a' + u'A'));
            break;
          }
        }
      }
    }

    result = ApplySentenceFinal(result);
    return ToUtf8(result);
  } catch (const std::exception&) {
    return ToUtf8(original);
  }
}

std::string Normaliser::Process(const std::string& input, bool with_frontend) const {
  std::string out = (*this)(input);
  if (with_frontend) {
    out = ToUtf8(ApplyFrontend(FromUtf8(out)));
  }
  return out;
}

icu::UnicodeString Normaliser::ApplyFrontend(const icu::UnicodeString& text) const {

  icu::UnicodeString folded = text;
  folded.findAndReplace(icu::UnicodeString(u"‘"), u"'");
  folded.findAndReplace(icu::UnicodeString(u"’"), u"'");
  folded.findAndReplace(icu::UnicodeString(u"“"), u"\"");
  folded.findAndReplace(icu::UnicodeString(u"”"), u"\"");
  return Frontend(folded);
}

icu::UnicodeString Normaliser::Frontend(const icu::UnicodeString& text) const { return py::Nfkc(text); }

}
