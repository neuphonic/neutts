#include "normaliser/base/LightNormaliser.h"

#include <stdexcept>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/num2words/Num2Words.h"

namespace normaliser {

namespace {

IcuRegex PyRe(const icu::UnicodeString& p) { return py::CompileRegex(p); }

icu::UnicodeString Group(icu::RegexMatcher& m, int32_t g) {
  UErrorCode st = U_ZERO_ERROR;
  icu::UnicodeString out = m.group(g, st);
  return out;
}

bool GroupMatched(icu::RegexMatcher& m, int32_t g) {
  UErrorCode st = U_ZERO_ERROR;
  return m.start(g, st) >= 0;
}

icu::UnicodeString Utf8(const std::optional<std::string>& s) { return FromUtf8(*s); }

icu::UnicodeString DashesToSpaces(icu::UnicodeString s) {
  s.findAndReplace(u"-", u" ");
  return s;
}

}

LightNormaliser::LightNormaliser() {

  punct_cleaner_pattern_.remove();
  acronym_no_period_pattern_.remove();
}

void LightNormaliser::FinalizeSetup() {
  if (acronym_no_period_pattern_.isEmpty()) {

    const icu::UnicodeString& latin = py::LatinUpper();
    switch (acronym_script_) {
      case AcronymScript::kLatin:
        acronym_no_period_pattern_ = u"(?:[" + latin + u"]){2,}";
        break;
      case AcronymScript::kCyrillic:
        acronym_no_period_pattern_ =
            u"(?:[" + py::CyrillicUpper() + u"]){2,}|(?:[" + latin + u"]){2,}";
        break;
      case AcronymScript::kGreek:
        acronym_no_period_pattern_ = u"(?:[" + py::GreekUpper() + u"]){2,}|(?:[" + latin + u"]){2,}";
        break;
    }
  }
  if (punct_cleaner_pattern_.isEmpty()) {

    punct_cleaner_pattern_ = keep_hyphen_
        ? icu::UnicodeString(u"([\\.,!\\?:;—]*)(([^!\\.,\\?:;—]+[.,]{0,1})+)([\\.,!\\?:;\"—]*)")
        : DefaultPunctCleanerPattern();
  }
  allowed_re_ = PyRegex(allowed_pattern_);
  word_hyphen_digit_re_ = PyRegex(u"(?<=[^\\W\\d_])-(?=\\d)");

  icu::UnicodeString ds = py::EscapeRegex(decimal_sep_);
  icu::UnicodeString ts = py::EscapeRegex(thousands_sep_);
  icu::UnicodeString intGrp = u"\\d{1,3}(?:" + ts + u"\\d{3})+|\\d+";
  number_re_ = PyRegex(u"(?<!\\d)(" + intGrp + u")(?:" + ds + u"(\\d+))?(?!\\d)");
  hyphen_prefix_re_.reset();
  if (keep_hyphen_ && !hyphen_prefixes_.empty()) {

    icu::UnicodeString pat;
    for (const auto& p : hyphen_prefixes_) {
      if (!pat.isEmpty()) pat += u"|";
      pat += py::EscapeRegex(p);
    }
    hyphen_prefix_re_ = PyRegex(u"(?<!\\w)(" + pat + u")\\s+-\\s+(?=\\w)");
  }
  Normaliser::FinalizeSetup();
}

std::unique_ptr<IcuRegex> LightNormaliser::PyRegex(const icu::UnicodeString& python_pattern) {
  return std::make_unique<IcuRegex>(py::TranslateRegex(python_pattern), py::kRegexFlags);
}

icu::UnicodeString LightNormaliser::UpperRunClass() const {

  switch (acronym_script_) {
    case AcronymScript::kCyrillic: return py::CyrillicUpper() + py::LatinUpper();
    case AcronymScript::kGreek: return py::GreekUpper() + py::LatinUpper();
    case AcronymScript::kLatin: break;
  }
  return py::LatinUpper();
}

icu::UnicodeString LightNormaliser::Cardinal(const std::string& n) const {
  if (!num_lang_) return Digits(FromUtf8(n));
  auto words = num2words::Cardinal(*num_lang_, n);
  if (!words) return Digits(FromUtf8(n));
  return DashesToSpaces(Utf8(words));
}

icu::UnicodeString LightNormaliser::Ordinal(const std::string& n) const {
  if (!num_lang_) return Cardinal(n);
  auto words = num2words::Ordinal(*num_lang_, n);
  if (!words) return Cardinal(n);
  return DashesToSpaces(Utf8(words));
}

icu::UnicodeString LightNormaliser::ExpandOrdinals(const icu::UnicodeString& text) const {
  return text;
}

icu::UnicodeString LightNormaliser::Digits(const icu::UnicodeString& s) const {
  icu::UnicodeString out;
  bool first = true;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    i += U16_LENGTH(c);
    if (!py::IsStrDigit(c)) continue;
    if (!first) out += u" ";
    first = false;
    out += DigitWord(icu::UnicodeString(c));
  }
  return out;
}

icu::UnicodeString LightNormaliser::DigitWord(const icu::UnicodeString& d) const {
  if (!num_lang_) return d;
  std::string n;
  try {
    n = py::IntDigits(d);
  } catch (const std::invalid_argument&) {
    return d;
  }
  auto words = num2words::Cardinal(*num_lang_, n);
  if (!words) return d;
  return Utf8(words);
}

icu::UnicodeString LightNormaliser::ExpandNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;

  text = word_hyphen_digit_re_->ReplaceAll(text, u" ");

  static const IcuRegex serial = PyRe(u"(?<!\\d)\\d{7,}(?!\\d)");
  text = serial.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return Digits(Group(m, 0)); });

  static const IcuRegex range = PyRe(u"(?<!\\d)(\\d+)\\s*[-–—]\\s*(\\d+)(?!\\d)");
  text = range.ReplaceAllFn(text, [this](icu::RegexMatcher& m) {
    icu::UnicodeString a = Cardinal(py::IntDigits(Group(m, 1)));
    icu::UnicodeString b = Cardinal(py::IntDigits(Group(m, 2)));
    return a + u" " + range_word_ + u" " + b;
  });

  text = number_re_->ReplaceAllFn(text, [this](icu::RegexMatcher& m) {
    icu::UnicodeString intpart = Group(m, 1);
    intpart.findAndReplace(thousands_sep_, u"");
    icu::UnicodeString words = Cardinal(py::IntDigits(intpart));
    if (GroupMatched(m, 2) && !Group(m, 2).isEmpty()) {
      words += u" " + decimal_word_ + u" " + Digits(Group(m, 2));
    }
    return words;
  });
  return text;
}

icu::UnicodeString LightNormaliser::NormalizeNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  if (!digit_translate_.empty()) {
    icu::UnicodeString out;
    for (int32_t i = 0; i < text.length();) {
      UChar32 c = text.char32At(i);
      i += U16_LENGTH(c);
      auto it = digit_translate_.find(c);
      if (it != digit_translate_.end()) out += it->second;
      else out.append(c);
    }
    text = out;
  }
  text = ExpandOrdinals(text);

  static const IcuRegex minus = PyRe(u"(?<![\\w\\d])[-−](?=\\d)");
  icu::UnicodeString repl = minus_word_.isEmpty() ? icu::UnicodeString() : minus_word_ + u" ";
  text = minus.ReplaceAllFn(text, [&repl](icu::RegexMatcher&) { return repl; });
  if (!verbalise_digits_) {

    if (!range_word_.isEmpty()) {
      static const IcuRegex dashRange = PyRe(u"(?<!\\d)(\\d+)\\s*[–—]\\s*(\\d+)(?!\\d)");
      text = dashRange.ReplaceAllFn(text, [this](icu::RegexMatcher& m) {
        return Group(m, 1) + u" " + range_word_ + u" " + Group(m, 2);
      });
    }
    return text;
  }
  return ExpandNumbers(text);
}

icu::UnicodeString LightNormaliser::LanguageSymbols(const icu::UnicodeString& text) const {
  return text;
}

icu::UnicodeString LightNormaliser::ExpandSymbols(const icu::UnicodeString& text) const {
  return StripProblemPunctuation(LanguageSymbols(text));
}

icu::UnicodeString LightNormaliser::RemoveSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = allowed_re_->ReplaceAll(text_in, u" ");
  static const IcuRegex dashes(u"[—–]");
  text = dashes.ReplaceAll(text, u"");
  static const IcuRegex ws = PyRe(u"\\s+");
  text = ws.ReplaceAll(text, u" ");
  return text;
}

icu::UnicodeString LightNormaliser::SpellNames(const icu::UnicodeString& input) const {
  icu::UnicodeString out;
  bool first = true;
  for (int32_t i = 0; i < input.length();) {
    UChar32 c = input.char32At(i);
    i += U16_LENGTH(c);
    icu::UnicodeString ch(c);
    if (!first) out += u" ";
    first = false;
    auto it = letter_names_.find(py::Upper(ch));
    out += (it != letter_names_.end()) ? it->second : py::Lower(ch);
  }
  return out;
}

icu::UnicodeString LightNormaliser::Speller(const icu::UnicodeString& input) const {

  if (IsRomanNumeral(input)) return input;

  if (acronym_script_ != AcronymScript::kLatin) {
    bool allAsciiOrNonAlpha = true;
    for (int32_t i = 0; i < input.length();) {
      UChar32 c = input.char32At(i);
      i += U16_LENGTH(c);
      if (!(py::IsAscii(c) || !py::IsAlpha(c))) {
        allAsciiOrNonAlpha = false;
        break;
      }
    }
    if (allAsciiOrNonAlpha) return SpellNames(input);
  }
  if (acronym_method_ == AcronymMethod::kCaps) {

    icu::UnicodeString out;
    for (int32_t i = 0; i < input.length();) {
      UChar32 c = input.char32At(i);
      if (i > 0) out += u" ";
      out.append(c);
      i += U16_LENGTH(c);
    }
    return out;
  }
  return SpellNames(input);
}

icu::UnicodeString LightNormaliser::Dehyphen(const icu::UnicodeString& text) const {
  if (keep_hyphen_) {

    if (hyphen_prefix_re_) {
      return hyphen_prefix_re_->ReplaceAllFn(text, [](icu::RegexMatcher& m) { return Group(m, 1) + u"-"; });
    }
    return text;
  }
  return Normaliser::Dehyphen(text);
}

std::string LightNormaliser::operator()(const std::string& input) const {
  if (!lowercase_) return Normaliser::operator()(input);

  static const IcuRegex keep = PyRe(u"[^\\W\\d_]+");
  icu::UnicodeString text = keep.ReplaceAllFn(FromUtf8(input), [](icu::RegexMatcher& m) {
    icu::UnicodeString g = Group(m, 0);
    if (g.countChar32() >= 2 && py::StrIsUpper(g) && py::StrIsAscii(g)) return g;
    return py::Lower(g);
  });
  return Normaliser::operator()(ToUtf8(text));
}

}
