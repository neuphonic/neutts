#include "normaliser/japanese/normalise.h"

#include <map>

#include <stdexcept>
#include <string>
#include <vector>

#include <unicode/uniset.h>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/Symbols.h"

namespace normaliser::japanese {

namespace {

const icu::UnicodeString kOnes[10] = {u"",     u"いち", u"に",   u"さん", u"よん",
                                       u"ご",   u"ろく", u"なな", u"はち", u"きゅう"};
const icu::UnicodeString kHundreds[10] = {u"",       u"ひゃく",   u"にひゃく", u"さんびゃく",
                                           u"よんひゃく", u"ごひゃく", u"ろっぴゃく", u"ななひゃく",
                                           u"はっぴゃく", u"きゅうひゃく"};
const icu::UnicodeString kThousands[10] = {u"",     u"せん",   u"にせん", u"さんぜん", u"よんせん",
                                            u"ごせん", u"ろくせん", u"ななせん", u"はっせん",
                                            u"きゅうせん"};

icu::UnicodeString IntToKana(int n) {
  if (n <= 0) return u"";
  icu::UnicodeString result;
  if (n >= 1000) {
    result += kThousands[n / 1000];
    n %= 1000;
  }
  if (n >= 100) {
    result += kHundreds[n / 100];
    n %= 100;
  }
  if (n >= 10) {
    int t = n / 10;
    result += (t == 1) ? icu::UnicodeString(u"じゅう") : (kOnes[t] + u"じゅう");
    n %= 10;
  }
  if (n) result += kOnes[n];
  return result;
}

const std::vector<std::pair<icu::UnicodeString, icu::UnicodeString>>& FractionsTable() {
  static const std::vector<std::pair<icu::UnicodeString, icu::UnicodeString>> table = {
      {u"1/2", u"にぶんのいち"}, {u"1/3", u"さんぶんのいち"}, {u"2/3", u"さんぶんのに"},
      {u"1/4", u"よんぶんのいち"}, {u"3/4", u"よんぶんのさん"}, {u"1/5", u"ごぶんのいち"},
      {u"2/5", u"ごぶんのに"},   {u"1/8", u"はちぶんのいち"}, {u"3/8", u"はちぶんのさん"},
  };
  return table;
}

bool IsAsciiDigit(UChar c) { return c >= u'0' && c <= u'9'; }

icu::UnicodeString SpaceJoinChars(const icu::UnicodeString& s) {
  icu::UnicodeString out;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    if (i > 0) out += u" ";
    out.append(c);
    i += U16_LENGTH(c);
  }
  return out;
}

std::vector<icu::UnicodeString> SplitOnPhoneDelims(const icu::UnicodeString& s) {
  auto isDelim = [](UChar32 c) {
    return c == u'-' || c == u'.' || c == u'(' || c == u')' || py::IsReSpace(c);
  };
  std::vector<icu::UnicodeString> out;
  icu::UnicodeString cur;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    i += U16_LENGTH(c);
    if (isDelim(c)) {
      if (!cur.isEmpty()) out.push_back(cur);
      cur.remove();
    } else {
      cur.append(c);
    }
  }
  if (!cur.isEmpty()) out.push_back(cur);
  return out;
}

icu::UnicodeString ExpandPhoneMatch(icu::RegexMatcher& m) {

  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString raw = py::Strip(m.group(status));

  icu::UnicodeString cc;
  bool hasCc = false;
  if (!raw.isEmpty() && raw[0] == u'+' && raw.length() > 1 && IsAsciiDigit(raw[1])) {
    hasCc = true;
    int32_t i = 1;
    while (i < raw.length() && i <= 3 && IsAsciiDigit(raw[i])) {
      cc += raw[i];
      ++i;
    }
  }

  icu::UnicodeString afterCc = hasCc ? icu::UnicodeString(raw, 1 + cc.length()) : raw;
  afterCc = py::Strip(afterCc);

  std::vector<icu::UnicodeString> groups = SplitOnPhoneDelims(afterCc);

  std::vector<icu::UnicodeString> parts;
  if (hasCc) parts.push_back(icu::UnicodeString(u"ぷらす ") + SpaceJoinChars(cc));
  for (const auto& g : groups) parts.push_back(SpaceJoinChars(g));

  icu::UnicodeString out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out += u" の ";
    out += parts[i];
  }
  return out;
}

icu::UnicodeString ExpandIntlBareMatch(icu::RegexMatcher& m) {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString cc = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString rest = m.group(2, s2);
  return icu::UnicodeString(u"ぷらす ") + SpaceJoinChars(cc + rest);
}

icu::UnicodeString ExpandTimeColonMatch(icu::RegexMatcher& m) {
  UErrorCode s1 = U_ZERO_ERROR;
  int h = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int mi = std::stoi(ToUtf8(m.group(2, s2)));
  icu::UnicodeString out = IntToKana(h) + u"じ";
  if (mi != 0) out += IntToKana(mi) + u"ふん";
  return out;
}

icu::UnicodeString ExpandSlashDateMatch(icu::RegexMatcher& m) {
  UErrorCode s1 = U_ZERO_ERROR;
  std::string y = py::IntDigits(m.group(1, s1));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string mo = py::IntDigits(m.group(2, s2));
  UErrorCode s3 = U_ZERO_ERROR;
  std::string d = py::IntDigits(m.group(3, s3));
  return FromUtf8(y) + u"年" + FromUtf8(mo) + u"月" + FromUtf8(d) + u"日";
}

icu::UnicodeString ExpandCurrencyMatch(icu::RegexMatcher& m, const icu::UnicodeString& word) {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString amount = m.group(1, status);
  icu::UnicodeString noComma;
  for (int32_t i = 0; i < amount.length(); ++i) {
    if (amount[i] != u',') noComma += amount[i];
  }
  return noComma + word;
}

void ReplaceLiteral(icu::UnicodeString& text, const icu::UnicodeString& from, const icu::UnicodeString& to) {
  text.findAndReplace(from, to);
}

}

JapaneseNormaliser::JapaneseNormaliser() {

  skip_nfkc_ = true;
  sentence_final_ = u"。";
  pause_mark_ = u"、";

  FinalizeSetup();
}

icu::UnicodeString JapaneseNormaliser::ExpandSymbols(const icu::UnicodeString&) const {
  throw std::logic_error(
      "JapaneseNormaliser::ExpandSymbols is unreachable: Japanese's operator() fully replaces "
      "the base pipeline and never calls this hook (mirrors Python's NotImplementedError, which "
      "is likewise never triggered because JapaneseNormaliser never calls expand_symbols).");
}

icu::UnicodeString JapaneseNormaliser::RemoveSymbols(const icu::UnicodeString&) const {
  throw std::logic_error("JapaneseNormaliser::RemoveSymbols is unreachable -- see ExpandSymbols.");
}

icu::UnicodeString JapaneseNormaliser::Speller(const icu::UnicodeString&) const {
  throw std::logic_error("JapaneseNormaliser::Speller is unreachable -- see ExpandSymbols.");
}

icu::UnicodeString JapaneseNormaliser::Preprocess(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;

  static const IcuRegex ellipsis = py::CompileRegex(u"\\.{3,}|…+|。{3,}");
  text = ellipsis.ReplaceAll(text, u"、");

  static const IcuRegex dashes = py::CompileRegex(u"\\s+-+\\s+|[—–‒‑―〜~]");
  text = dashes.ReplaceAll(text, u"、");

  static const IcuRegex parens = py::CompileRegex(u"\\s*[()]\\s*");
  text = parens.ReplaceAll(text, u"、");
  static const IcuRegex collapsePause = py::CompileRegex(u"、{2,}");
  text = collapsePause.ReplaceAll(text, u"、");

  static const IcuRegex timeColon = py::CompileRegex(u"(?<![0-9])([0-9]{1,2}):([0-9]{2})(?![0-9])");
  text = timeColon.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return ExpandTimeColonMatch(m); });

  static const IcuRegex ratio = py::CompileRegex(u"([0-9]+)\\s*[：:]\\s*([0-9]+)");
  text = ratio.ReplaceAll(text, u"$1 たい $2");

  static const IcuRegex bareColon = py::CompileRegex(u"[：:；;]");
  text = bareColon.ReplaceAll(text, u"、");

  static const IcuRegex scoreDash = py::CompileRegex(u"([0-9]+)\\s*-\\s*([0-9]+)(?=[でにをがはもの])");
  text = scoreDash.ReplaceAll(text, u"$1 たい $2");

  text = symbols::RepeatedPunct().ReplaceAll(text, u"$1");
  static const IcuRegex fullwidthExclaim = py::CompileRegex(u"！{2,}");
  text = fullwidthExclaim.ReplaceAll(text, u"！");
  static const IcuRegex fullwidthQuestion = py::CompileRegex(u"？{2,}");
  text = fullwidthQuestion.ReplaceAll(text, u"？");

  for (const auto& [ch, numDen] : symbols::UnicodeFractions()) {
    icu::UnicodeString chStr(ch);
    if (text.indexOf(chStr) < 0) continue;
    icu::UnicodeString ascii = icu::UnicodeString() + std::to_string(numDen.first).c_str() + u"/" +
                                std::to_string(numDen.second).c_str();
    icu::UnicodeString repl = ascii;
    for (const auto& [frac, word] : FractionsTable()) {
      if (frac == ascii) {
        repl = word;
        break;
      }
    }
    ReplaceLiteral(text, chStr, repl);
  }

  for (const auto& [frac, word] : FractionsTable()) ReplaceLiteral(text, frac, word);

  text = symbols::Multiply().ReplaceAll(text, u"かける");
  text = symbols::Divide().ReplaceAll(text, u"わる");
  text = symbols::Equals().ReplaceAll(text, u"は");
  text = symbols::LessThan().ReplaceAll(text, u"しょうなり");
  text = symbols::GreaterThan().ReplaceAll(text, u"だいなり");

  text = symbols::PlusMinus().ReplaceAll(text, u"ぷらすまいなす");
  text = symbols::Pi().ReplaceAll(text, u"ぱい");
  text = symbols::Infinity().ReplaceAll(text, u"むげんだい");
  text = symbols::Copyright().ReplaceAll(text, u"ちょさくけん");
  text = symbols::Trademark().ReplaceAll(text, u"しょうひょう");
  text = symbols::Registered().ReplaceAll(text, u"とうろくしょうひょう");

  static const IcuRegex celsius = py::CompileRegex(u"([0-9])\\s?°\\s?[CF](?![A-Za-z])");
  text = celsius.ReplaceAll(text, u"$1度");

  static const IcuRegex dai = py::CompileRegex(u"第([0-9]{1,4})(?=\\p{Katakana})");
  text = dai.ReplaceAll(text, u"第$1 ");
  ReplaceLiteral(text, u"°", u"ど");

  static const IcuRegex leadingMinus = py::CompileRegex(u"(?<![0-9A-Za-z])[-−–](?=[0-9])");
  text = leadingMinus.ReplaceAll(text, u"まいなす");

  text = symbols::HashtagNumber().ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    UErrorCode s1 = U_ZERO_ERROR;
    return icu::UnicodeString(u"なんばー") + m.group(1, s1);
  });

  text = symbols::VersionNumber().ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    UErrorCode s1 = U_ZERO_ERROR;
    return icu::UnicodeString(u"ばーじょん") + m.group(1, s1);
  });

  static const IcuRegex yenRe = py::CompileRegex(u"¥([0-9,]+)");
  text = yenRe.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return ExpandCurrencyMatch(m, u"円"); });
  static const IcuRegex dollarRe = py::CompileRegex(u"\\$([0-9,]+(?:\\.[0-9]+)?)");
  text = dollarRe.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return ExpandCurrencyMatch(m, u"ドル"); });
  static const IcuRegex euroRe = py::CompileRegex(u"€([0-9,]+(?:\\.[0-9]+)?)");
  text = euroRe.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return ExpandCurrencyMatch(m, u"ユーロ"); });
  static const IcuRegex poundRe = py::CompileRegex(u"£([0-9,]+(?:\\.[0-9]+)?)");
  text = poundRe.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return ExpandCurrencyMatch(m, u"ポンド"); });

  static const IcuRegex slashDate = py::CompileRegex(
      u"\\b((?:19|20)\\d{2})[/\\-](0?[1-9]|1[0-2])[/\\-](0?[1-9]|[12]\\d|3[01])(?![0-9])");
  text = slashDate.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return ExpandSlashDateMatch(m); });

  static const IcuRegex phoneRe = py::CompileRegex(
      u"(\\+[0-9]{1,3})?\\s*"
      u"(\\([0-9]{2,4}\\)\\s*[-\\.]?|[0-9]{2,4}[-\\.])"
      u"([0-9]{3,4})"
      u"[-\\.]"
      u"([0-9]{4})");
  text = phoneRe.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return ExpandPhoneMatch(m); });
  static const IcuRegex intlBareRe = py::CompileRegex(u"\\+([0-9]{1,3})([0-9]{6,12})\\b");
  text = intlBareRe.ReplaceAllFn(text, [](icu::RegexMatcher& m) { return ExpandIntlBareMatch(m); });

  static const IcuRegex slashBackslash = py::CompileRegex(u"[\\\\/]+");
  text = slashBackslash.ReplaceAll(text, u" ");
  static const IcuRegex multiSpace = py::CompileRegex(u"[ \\t]{2,}");
  text = multiSpace.ReplaceAll(text, u" ");

  return text;
}

std::string JapaneseNormaliser::operator()(const std::string& input) const {

  icu::UnicodeString text = FromUtf8(input);

  if (py::Strip(text).isEmpty()) return "";

  static const IcuRegex invisible = py::CompileRegex(u"[​﻿]");
  text = invisible.ReplaceAll(text, u"");
  text = NormaliseQuotes(text);
  for (const auto& [ch, numDen] : symbols::UnicodeFractions()) {
    icu::UnicodeString repl =
        icu::UnicodeString() + std::to_string(numDen.first).c_str() + u"/" + std::to_string(numDen.second).c_str();
    ReplaceLiteral(text, icu::UnicodeString(ch), repl);
  }
  text = py::Nfkc(text);
  text = Preprocess(text);

  return ToUtf8(ApplySentenceFinal(text));
}

}
