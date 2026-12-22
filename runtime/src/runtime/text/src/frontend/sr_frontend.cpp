#include "normaliser/frontend/SrFrontend.h"

#include <vector>

#include <unicode/unistr.h>

#include "frontend/py_unicode.h"

namespace normaliser::frontend {

namespace {

struct Latin {
  const char16_t* lower;
  const char16_t* upper;
  const char16_t* title;
};

const Latin* Lookup(UChar32 lowerCyr) {
  static const Latin kA{u"a", u"A", u"A"}, kB{u"b", u"B", u"B"}, kV{u"v", u"V", u"V"},
      kG{u"g", u"G", u"G"}, kD{u"d", u"D", u"D"}, kDj{u"đ", u"Đ", u"Đ"}, kE{u"e", u"E", u"E"},
      kZh{u"ž", u"Ž", u"Ž"}, kZ{u"z", u"Z", u"Z"}, kI{u"i", u"I", u"I"}, kJ{u"j", u"J", u"J"},
      kK{u"k", u"K", u"K"}, kL{u"l", u"L", u"L"}, kLj{u"lj", u"LJ", u"Lj"}, kM{u"m", u"M", u"M"},
      kN{u"n", u"N", u"N"}, kNj{u"nj", u"NJ", u"Nj"}, kO{u"o", u"O", u"O"}, kP{u"p", u"P", u"P"},
      kR{u"r", u"R", u"R"}, kS{u"s", u"S", u"S"}, kT{u"t", u"T", u"T"}, kC1{u"ć", u"Ć", u"Ć"},
      kU{u"u", u"U", u"U"}, kF{u"f", u"F", u"F"}, kH{u"h", u"H", u"H"}, kC{u"c", u"C", u"C"},
      kCh{u"č", u"Č", u"Č"}, kDzh{u"dž", u"DŽ", u"Dž"}, kSh{u"š", u"Š", u"Š"};
  switch (lowerCyr) {
    case 0x0430: return &kA;
    case 0x0431: return &kB;
    case 0x0432: return &kV;
    case 0x0433: return &kG;
    case 0x0434: return &kD;
    case 0x0452: return &kDj;
    case 0x0435: return &kE;
    case 0x0436: return &kZh;
    case 0x0437: return &kZ;
    case 0x0438: return &kI;
    case 0x0458: return &kJ;
    case 0x043A: return &kK;
    case 0x043B: return &kL;
    case 0x0459: return &kLj;
    case 0x043C: return &kM;
    case 0x043D: return &kN;
    case 0x045A: return &kNj;
    case 0x043E: return &kO;
    case 0x043F: return &kP;
    case 0x0440: return &kR;
    case 0x0441: return &kS;
    case 0x0442: return &kT;
    case 0x045B: return &kC1;
    case 0x0443: return &kU;
    case 0x0444: return &kF;
    case 0x0445: return &kH;
    case 0x0446: return &kC;
    case 0x0447: return &kCh;
    case 0x045F: return &kDzh;
    case 0x0448: return &kSh;
    default: return nullptr;
  }
}

UChar32 LowerCyr(UChar32 c, bool* wasUpper) {
  *wasUpper = false;
  if (c >= 0x0410 && c <= 0x042F) { *wasUpper = true; return c + 0x20; }
  if (c >= 0x0400 && c <= 0x040F) { *wasUpper = true; return c + 0x50; }
  return c;
}

icu::UnicodeString RepairMisencoded(const icu::UnicodeString& t) {
  icu::UnicodeString out;
  const int32_t n = t.length();
  int32_t i = 0;
  while (i < n) {
    if (i + 2 < n) {
      UChar a = t.charAt(i), b = t.charAt(i + 1), next = t.charAt(i + 2);
      bool lowerNext = next >= 0x0430 && next <= 0x045F;
      UChar rep = 0;
      if (a == 0x041B && b == 0x0408) rep = 0x0409;
      else if (a == 0x041D && b == 0x0408) rep = 0x040A;
      else if (a == 0x0414 && b == 0x0416) rep = 0x040F;
      if (rep != 0 && lowerNext) {
        out.append(rep);
        i += 2;
        continue;
      }
    }
    out.append(t.charAt(i));
    ++i;
  }
  return out;
}

}

std::string SerbianToLatin(const std::string& text) {
  icu::UnicodeString t = icu::UnicodeString::fromUTF8(text);
  if (py::IsBlank(t)) return "";
  t = py::Nfkc(t);
  t = RepairMisencoded(t);
  t = py::Nfd(t);

  std::vector<UChar32> cps;
  cps.reserve(t.length());
  for (int32_t i = 0; i < t.length(); i = t.moveIndex32(i, 1)) cps.push_back(t.char32At(i));

  icu::UnicodeString out;
  for (size_t i = 0; i < cps.size(); ++i) {
    UChar32 ch = cps[i];
    bool upper = false;
    const Latin* latin = Lookup(LowerCyr(ch, &upper));
    if (latin == nullptr) {
      out.append(ch);
      continue;
    }
    if (!upper) {
      out.append(latin->lower);
    } else if (latin->upper == latin->title ||
               icu::UnicodeString(latin->upper) == icu::UnicodeString(latin->title)) {
      out.append(latin->upper);
    } else {

      bool hasNext = i + 1 < cps.size();
      bool nextUpper = hasNext && py::IsUpper(cps[i + 1]);
      bool nextAlpha = hasNext && py::IsAlpha(cps[i + 1]);
      bool prevUpper = i > 0 && py::IsUpper(cps[i - 1]);
      bool allCaps = nextUpper || (!nextAlpha && prevUpper);
      out.append(allCaps ? latin->upper : latin->title);
    }
  }
  std::string result;
  py::Nfc(out).toUTF8String(result);
  return result;
}

std::string SrFrontend::operator()(const std::string& text) const { return SerbianToLatin(text); }

}
