#include "normaliser/IcuRegex.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <unicode/ustring.h>

namespace normaliser {

#ifdef NORMALISER_REGEX_SELF_CHECK

namespace {
std::vector<std::pair<int32_t, int32_t>> SlowSpans(const icu::RegexPattern& pat,
                                                   const icu::UnicodeString& text) {
  std::vector<std::pair<int32_t, int32_t>> spans;
  UErrorCode s = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> m(pat.matcher(text, s));
  while (m->find(s) && U_SUCCESS(s)) spans.push_back({m->start(s), m->end(s)});
  return spans;
}
[[noreturn]] void SelfCheckFailed(const icu::RegexPattern& pat, const icu::UnicodeString& text) {
  std::string p, t;
  pat.pattern().toUTF8String(p);
  text.toUTF8String(t);
  std::fprintf(stderr, "NORMALISER_REGEX_SELF_CHECK mismatch\npattern: %s\ntext: %s\n", p.c_str(), t.c_str());
  std::abort();
}
}
#endif

namespace {
void ThrowOnFailure(UErrorCode status, const char* what) {
  if (U_FAILURE(status)) {
    throw std::runtime_error(std::string(what) + ": " + u_errorName(status));
  }
}
}

IcuRegex::IcuRegex(const icu::UnicodeString& pattern, uint32_t flags) {
  UErrorCode status = U_ZERO_ERROR;
  UParseError parseError;
  pattern_.reset(icu::RegexPattern::compile(pattern, flags, parseError, status));
  ThrowOnFailure(status, "IcuRegex: pattern compile failed");
}

bool IcuRegex::NextMatch(icu::RegexMatcher& m, const icu::UnicodeString& text, int32_t from,
                         UErrorCode& status) const {
  if (!first_) return m.find(status) && U_SUCCESS(status);
  const UChar* buf = text.getBuffer();
  const int32_t len = text.length();
  int32_t p = from;
  while (p < len) {
    p += first_->span(buf + p, len - p, USET_SPAN_NOT_CONTAINED);
    if (p >= len) return false;

    if (m.lookingAt(p, status) && U_SUCCESS(status)) return true;
    if (U_FAILURE(status)) return false;
    p += U16_LENGTH(text.char32At(p));
  }
  return false;
}

namespace {

icu::UnicodeString ExpandTemplate(icu::RegexMatcher& m, const icu::UnicodeString& tpl) {
  if (tpl.indexOf(u'$') < 0 && tpl.indexOf(u'\\') < 0) return tpl;
  icu::UnicodeString out;
  const int32_t groups = m.groupCount();
  for (int32_t i = 0; i < tpl.length();) {
    UChar32 c = tpl.char32At(i);
    i += U16_LENGTH(c);
    if (c == u'\\' && i < tpl.length()) {
      UChar32 n = tpl.char32At(i);
      i += U16_LENGTH(n);
      out.append(n);
      continue;
    }
    if (c != u'$' || i >= tpl.length()) {
      out.append(c);
      continue;
    }
    UErrorCode status = U_ZERO_ERROR;
    if (tpl[i] == u'{') {
      int32_t close = tpl.indexOf(u'}', i);
      if (close < 0) throw std::runtime_error("IcuRegex: bad ${name} in replacement");
      int32_t g = m.pattern().groupNumberFromName(icu::UnicodeString(tpl, i + 1, close - i - 1), status);
      ThrowOnFailure(status, "IcuRegex: unknown group in replacement");
      out += m.group(g, status);
      i = close + 1;
      continue;
    }
    int32_t g = 0, digits = 0;
    while (i < tpl.length() && tpl[i] >= u'0' && tpl[i] <= u'9') {
      int32_t next = g * 10 + (tpl[i] - u'0');
      if (next > groups) break;
      g = next;
      ++digits;
      ++i;
    }
    if (digits == 0) throw std::runtime_error("IcuRegex: bad $ in replacement");
    out += m.group(g, status);
  }
  return out;
}

}

icu::UnicodeString IcuRegex::ReplaceAll(const icu::UnicodeString& text,
                                         const icu::UnicodeString& replacement) const {
#ifdef NORMALISER_REGEX_SELF_CHECK
  ReplaceAllFn(text, [](icu::RegexMatcher&) { return icu::UnicodeString(); });
#endif
  if (!MayMatch(text)) return text;
  if (first_) {
    return ReplaceAllFn(text, [&replacement](icu::RegexMatcher& m) { return ExpandTemplate(m, replacement); });
  }
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(text, status));
  ThrowOnFailure(status, "IcuRegex::ReplaceAll: matcher() failed");
  icu::UnicodeString result = matcher->replaceAll(replacement, status);
  ThrowOnFailure(status, "IcuRegex::ReplaceAll: replaceAll() failed");
  return result;
}

icu::UnicodeString IcuRegex::ReplaceAllFn(
    const icu::UnicodeString& text,
    const std::function<icu::UnicodeString(icu::RegexMatcher&)>& replacer) const {
#ifdef NORMALISER_REGEX_SELF_CHECK
  std::vector<std::pair<int32_t, int32_t>> fastSpans;
  {
    UErrorCode s = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> m(pattern_->matcher(text, s));
    for (int32_t from = 0; MayMatch(text) && NextMatch(*m, text, from, s);) {
      fastSpans.push_back({m->start(s), m->end(s)});
      if (!first_) continue;
      from = m->end(s);
    }
    if ((first_ || !required_.isEmpty()) && fastSpans != SlowSpans(*pattern_, text)) {
      SelfCheckFailed(*pattern_, text);
    }
  }
#endif
  if (!MayMatch(text)) return text;
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(text, status));
  ThrowOnFailure(status, "IcuRegex::ReplaceAllFn: matcher() failed");

  icu::UnicodeString result;
  int32_t lastEnd = 0;
  bool matched = false;
  while (NextMatch(*matcher, text, lastEnd, status)) {
    matched = true;
    int32_t start = matcher->start(status);
    int32_t end = matcher->end(status);
    ThrowOnFailure(status, "IcuRegex::ReplaceAllFn: start/end failed");
    result.append(text, lastEnd, start - lastEnd);
    result.append(replacer(*matcher));
    lastEnd = end;
    if (end == start) {
      if (end < text.length()) {
        result.append(text, end, 1);
        lastEnd = end + 1;
      } else {
        break;
      }
    }
  }
  ThrowOnFailure(status, "IcuRegex::ReplaceAllFn: find() failed");
  if (!matched) return text;
  result.append(text, lastEnd, text.length() - lastEnd);
  return result;
}

std::vector<icu::UnicodeString> IcuRegex::FindAll(const icu::UnicodeString& text) const {
#ifdef NORMALISER_REGEX_SELF_CHECK
  ReplaceAllFn(text, [](icu::RegexMatcher&) { return icu::UnicodeString(); });
#endif
  if (!MayMatch(text)) return {};
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(text, status));
  ThrowOnFailure(status, "IcuRegex::FindAll: matcher() failed");

  std::vector<icu::UnicodeString> results;
  int32_t from = 0;
  while (NextMatch(*matcher, text, from, status)) {
    UErrorCode groupStatus = U_ZERO_ERROR;
    results.push_back(matcher->group(groupStatus));
    ThrowOnFailure(groupStatus, "IcuRegex::FindAll: group() failed");
    from = matcher->end(status);
  }
  ThrowOnFailure(status, "IcuRegex::FindAll: find() failed");
  return results;
}

icu::UnicodeString FromUtf8(const std::string& s) {
  return icu::UnicodeString::fromUTF8(icu::StringPiece(s.data(), static_cast<int32_t>(s.size())));
}

std::string ToUtf8(const icu::UnicodeString& s) {
  std::string out;
  s.toUTF8String(out);
  return out;
}

}
