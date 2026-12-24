#include "written_text.h"

#include "normaliser/IcuRegex.h"

#include <unicode/regex.h>
#include <unicode/uchar.h>

#include <initializer_list>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

#include "caps_words.inc"

using Text = icu::UnicodeString;
using Match = icu::RegexMatcher;
using Regex = normaliser::IcuRegex;

enum Lang { EN, FR, DE, ES, PT, IT, KO, ZH, JA, LANGS };

int lang_of(const std::string & iso) {
    static const char * const names[LANGS] = {"en", "fr", "de", "es", "pt", "it", "ko", "zh", "ja"};
    for (int i = 0; i < LANGS; ++i) {
        if (iso == names[i]) return i;
    }
    return LANGS;
}

bool cjk(int l) { return l >= KO; }

Text group(Match & m, int g) {
    UErrorCode s = U_ZERO_ERROR;
    return m.start(g, s) < 0 ? Text() : m.group(g, s);
}

int32_t end_of(Match & m) {
    UErrorCode s = U_ZERO_ERROR;
    return m.end(s);
}

template <typename F> void rewrite(Text & t, const Regex & re, F f) { t = re.ReplaceAllFn(t, f); }

bool is_digit(char16_t c) { return c >= u'0' && c <= u'9'; }

// ---------------------------------------------------------------------------------------------------------------- numbers

// A number as written, in either convention: 1,500.25 or 1.500,25.
struct Number {
    Text whole, fraction;
    bool one() const { return fraction.isEmpty() && whole == u"1"; }
    bool below_two() const { return whole == u"0" || whole == u"1"; }
};

Number read_number(const Text & s) {
    const int32_t dot = s.lastIndexOf(u'.'), comma = s.lastIndexOf(u',');
    int32_t point = -1;
    if (dot >= 0 && comma >= 0) {
        point = dot > comma ? dot : comma;
    } else if (dot >= 0 || comma >= 0) {
        const int32_t at = dot >= 0 ? dot : comma;
        const bool thousands = s.length() - at == 4 && at <= 3 && s[0] != u'0';
        if (s.indexOf(s[at]) == at && !thousands) point = at;
    }
    Number n;
    for (int32_t i = 0; i < s.length(); ++i) {
        if (is_digit(s[i])) (point >= 0 && i > point ? n.fraction : n.whole) += s[i];
    }
    return n;
}

// The digits as the language's normaliser reads them.
Text write_number(int l, const Number & n) {
    Text out = n.whole;
    if (!n.fraction.isEmpty()) out += Text(l == EN || cjk(l) ? u'.' : u',') + n.fraction;
    return out;
}

Text shift(Number n, int zeros) {   // n * 10^zeros
    for (int i = 0; i < zeros; ++i) {
        n.whole += n.fraction.isEmpty() ? u'0' : n.fraction[0];
        if (!n.fraction.isEmpty()) n.fraction.remove(0, 1);
    }
    while (n.whole.length() > 1 && n.whole[0] == u'0') n.whole.remove(0, 1);
    return write_number(KO, n);
}

Text one_word(int l, bool feminine) {
    static const char16_t * const words[KO][2] = {{u"one", u"one"}, {u"un", u"une"}, {u"ein", u"eine"},
                                                  {u"un", u"una"},  {u"um", u"uma"}, {u"un", u"una"}};
    return words[l][feminine];
}

Text digit_words(int l, const Text & digits) {
    static const char16_t * const words[LANGS][10] = {
        {u"zero", u"one", u"two", u"three", u"four", u"five", u"six", u"seven", u"eight", u"nine"},
        {u"zéro", u"un", u"deux", u"trois", u"quatre", u"cinq", u"six", u"sept", u"huit", u"neuf"},
        {u"null", u"eins", u"zwei", u"drei", u"vier", u"fünf", u"sechs", u"sieben", u"acht", u"neun"},
        {u"cero", u"uno", u"dos", u"tres", u"cuatro", u"cinco", u"seis", u"siete", u"ocho", u"nueve"},
        {u"zero", u"um", u"dois", u"três", u"quatro", u"cinco", u"seis", u"sete", u"oito", u"nove"},
        {u"zero", u"uno", u"due", u"tre", u"quattro", u"cinque", u"sei", u"sette", u"otto", u"nove"},
        {u"공", u"일", u"이", u"삼", u"사", u"오", u"육", u"칠", u"팔", u"구"},
        {u"零", u"一", u"二", u"三", u"四", u"五", u"六", u"七", u"八", u"九"},
        {u"ゼロ", u"イチ", u"ニ", u"サン", u"ヨン", u"ゴ", u"ロク", u"ナナ", u"ハチ", u"キュー"}};
    Text out;
    for (int32_t i = 0; i < digits.length(); ++i) {
        if (!out.isEmpty() && l != ZH) out += u' ';
        out += is_digit(digits[i]) ? Text(words[l][digits[i] - u'0']) : Text(u"X");
    }
    return out;
}

// ISBN 978-3-16-148410-0: digit by digit, with its groups
void isbn(Text & t, int l) {
    static const Regex named(u"(?<![\\p{L}])(?i:ISBN)([- ]?1[03](?=[:\\s]))?:?\\s*"
                             u"((?:97[89][-–\\s]?)?[0-9](?:[-–\\s]?[0-9]){8}[-–\\s]?[0-9Xx])(?![-–]?[0-9])");
    static const Regex bare(u"(?<![0-9\\p{L}-])()(97[89]-[0-9]{1,5}-[0-9]{1,7}-[0-9]{1,6}-[0-9])(?![-0-9])");
    const auto read = [l](Match & m) {
        const Text digits = group(m, 2);
        const bool grouped = digits.indexOf(u'-') >= 0 || digits.indexOf(u'–') >= 0 || digits.indexOf(u' ') >= 0;
        Text out, part;
        int32_t count = 0;
        const auto flush = [&] {
            if (part.isEmpty()) return;
            if (!out.isEmpty()) out += l == ZH ? Text(u"，") : l == JA ? Text(u"、") : Text(u", ");
            out += digit_words(l, part);
            part.remove();
        };
        for (int32_t i = 0; i < digits.length(); ++i) {
            const char16_t c = digits[i];
            if (is_digit(c) || c == u'X' || c == u'x') {
                part += c;
                ++count;
            } else {
                flush();
            }
            if (!grouped && part.length() == 3 && i + 2 < digits.length()) flush();
        }
        flush();
        if (count != 10 && count != 13) return group(m, 0);
        return Text(u_isalpha(group(m, 0)[0]) ? u"ISBN " : u"") + out;
    };
    rewrite(t, named, read);
    rewrite(t, bare, read);
}

void long_numbers(Text & t, int l) {
    if (l != EN && l != IT) {   // these two read them digit by digit
        static const Regex digits(u"(?<![0-9.,])[0-9]{16,}(?![0-9])");
        rewrite(t, digits, [l](Match & m) { return digit_words(l, group(m, 0)); });
    }
    if (l == EN || l == IT || l == DE || cjk(l)) {   // 1 000 000
        static const Regex spaced(u"(?<![0-9+.,])(?<![0-9]\\s)([1-9][0-9]{0,2})((?:[ \\u00A0\\u202F\\u2009][0-9]{3})+)"
                                  u"(?<=000)(?!\\s?[0-9])");
        rewrite(t, spaced, [l](Match & m) {
            Text out = group(m, 1);
            const Text rest = group(m, 2);
            if (rest.length() < 8) return group(m, 0);
            for (int32_t i = 0; i < rest.length(); ++i) {
                if (is_digit(rest[i])) out += rest[i];
                else if (l == EN) out += u',';
                else if (l == IT) out += u'.';
            }
            return out;
        });
    }
}

// 5², 10⁶, x²
void powers(Text & t, int l) {
    static const Regex power(u"(?<![\\p{L}0-9])(?<!/)([0-9]{1,3}|[0-9]+[.,][0-9]+|\\p{Latin}{1,2}|[0-9]{1,3}\\p{Latin})"
                             u"([⁺⁻]?[⁰¹²³⁴-⁹]+)(?![\\p{L}0-9/])");
    static const char16_t * const square[LANGS] = {u" squared", u" au carré", u" hoch 2", u" al cuadrado",
        u" ao quadrado", u" al quadrato", u"의 제곱", u"的平方", u"の2乗"};
    static const char16_t * const cube[LANGS] = {u" cubed", u" au cube", u" hoch 3", u" al cubo", u" ao cubo",
        u" al cubo", u"의 세제곱", u"的立方", u"の3乗"};
    static const char16_t * const to[LANGS] = {u" to the power of ", u" puissance ", u" hoch ", u" elevado a ",
        u" elevado a ", u" elevato a ", u"의 ", u"的", u"の"};
    static const char16_t * const minus[LANGS] = {u"minus ", u"moins ", u"minus ", u"menos ", u"menos ", u"meno ",
        u"마이너스 ", u"负", u"マイナス"};
    static const char16_t * const after[LANGS] = {u"", u"", u"", u"", u"", u"", u"제곱", u"次方", u"乗"};
    rewrite(t, power, [l](Match & m) {
        const Text base = group(m, 1), raised = group(m, 2);
        static const std::unordered_set<std::string> units = {"m", "km", "cm", "mm", "dm", "ft", "in", "yd", "mi", "s"};
        if (units.count(normaliser::ToUtf8(base))) return group(m, 0);
        if (raised == u"²") return base + square[l];
        if (raised == u"³") return base + cube[l];
        if (raised.length() == 1 && !is_digit(base[base.length() - 1])) return group(m, 0);   // a footnote's mark
        Text out = base + to[l];
        static const Text figures(u"⁰¹²³⁴⁵⁶⁷⁸⁹");
        for (int32_t i = 0; i < raised.length(); ++i) {
            const int32_t d = figures.indexOf(raised[i]);
            if (d >= 0) out += (char16_t) (u'0' + d);
            else if (raised[i] == u'⁻') out += minus[l];
        }
        return out + after[l];
    });
}

// ------------------------------------------------------------------------------------------------------------------ units

struct Noun {
    const char16_t *one, *many;
    bool feminine;
};

Text counted(int l, const Text & number, const Noun & noun, const char16_t * before = u"", const char16_t * after = u"") {
    const Text many = Text(before) + noun.many + after, one = Text(before) + noun.one + after;
    if (number.isEmpty()) return many;
    if (l == ZH || l == JA) return number + many;
    if (l == KO) return number + u" " + many;
    const Number n = read_number(number);
    if (n.one()) return one_word(l, noun.feminine) + u" " + one;
    if (l == PT && noun.feminine && number == u"2") return u"duas " + many;
    return number + u" " + (l == FR && n.below_two() ? one : many);
}

// 5 µg, 3 µm, 10 kΩ, µg/m³
void micro_and_ohm(Text & t, int l) {
    static const char * const symbols = "gmlsVAWF";
    static const Noun micro[LANGS][8] = {
        {{u"microgram", u"micrograms", 0}, {u"micrometer", u"micrometers", 0}, {u"microliter", u"microliters", 0},
         {u"microsecond", u"microseconds", 0}, {u"microvolt", u"microvolts", 0}, {u"microamp", u"microamps", 0},
         {u"microwatt", u"microwatts", 0}, {u"microfarad", u"microfarads", 0}},
        {{u"microgramme", u"microgrammes", 0}, {u"micromètre", u"micromètres", 0}, {u"microlitre", u"microlitres", 0},
         {u"microseconde", u"microsecondes", 1}, {u"microvolt", u"microvolts", 0}, {u"microampère", u"microampères", 0},
         {u"microwatt", u"microwatts", 0}, {u"microfarad", u"microfarads", 0}},
        {{u"Mikrogramm", u"Mikrogramm", 0}, {u"Mikrometer", u"Mikrometer", 0}, {u"Mikroliter", u"Mikroliter", 0},
         {u"Mikrosekunde", u"Mikrosekunden", 1}, {u"Mikrovolt", u"Mikrovolt", 0}, {u"Mikroampere", u"Mikroampere", 0},
         {u"Mikrowatt", u"Mikrowatt", 0}, {u"Mikrofarad", u"Mikrofarad", 0}},
        {{u"microgramo", u"microgramos", 0}, {u"micrómetro", u"micrómetros", 0}, {u"microlitro", u"microlitros", 0},
         {u"microsegundo", u"microsegundos", 0}, {u"microvoltio", u"microvoltios", 0},
         {u"microamperio", u"microamperios", 0}, {u"microvatio", u"microvatios", 0},
         {u"microfaradio", u"microfaradios", 0}},
        {{u"micrograma", u"microgramas", 0}, {u"micrômetro", u"micrômetros", 0}, {u"microlitro", u"microlitros", 0},
         {u"microssegundo", u"microssegundos", 0}, {u"microvolt", u"microvolts", 0}, {u"microampere", u"microamperes", 0},
         {u"microwatt", u"microwatts", 0}, {u"microfarad", u"microfarads", 0}},
        {{u"microgrammo", u"microgrammi", 0}, {u"micrometro", u"micrometri", 0}, {u"microlitro", u"microlitri", 0},
         {u"microsecondo", u"microsecondi", 0}, {u"microvolt", u"microvolt", 0}, {u"microampere", u"microampere", 0},
         {u"microwatt", u"microwatt", 0}, {u"microfarad", u"microfarad", 0}},
        {{u"", u"마이크로그램", 0}, {u"", u"마이크로미터", 0}, {u"", u"마이크로리터", 0}, {u"", u"마이크로초", 0},
         {u"", u"마이크로볼트", 0}, {u"", u"마이크로암페어", 0}, {u"", u"마이크로와트", 0}, {u"", u"마이크로패럿", 0}},
        {{u"", u"微克", 0}, {u"", u"微米", 0}, {u"", u"微升", 0}, {u"", u"微秒", 0}, {u"", u"微伏", 0}, {u"", u"微安", 0},
         {u"", u"微瓦", 0}, {u"", u"微法", 0}},
        {{u"", u"マイクログラム", 0}, {u"", u"マイクロメートル", 0}, {u"", u"マイクロリットル", 0},
         {u"", u"マイクロ秒", 0}, {u"", u"マイクロボルト", 0}, {u"", u"マイクロアンペア", 0}, {u"", u"マイクロワット", 0},
         {u"", u"マイクロファラド", 0}}};
    static const char * const denominators[] = {"m3", "ml", "dl", "l", "kg", "g"};
    static const char16_t * const per[LANGS][6] = {
        {u" per cubic meter", u" per milliliter", u" per deciliter", u" per liter", u" per kilogram", u" per gram"},
        {u" par mètre cube", u" par millilitre", u" par décilitre", u" par litre", u" par kilogramme", u" par gramme"},
        {u" pro Kubikmeter", u" pro Milliliter", u" pro Deziliter", u" pro Liter", u" pro Kilogramm", u" pro Gramm"},
        {u" por metro cúbico", u" por mililitro", u" por decilitro", u" por litro", u" por kilogramo", u" por gramo"},
        {u" por metro cúbico", u" por mililitro", u" por decilitro", u" por litro", u" por quilograma", u" por grama"},
        {u" per metro cubo", u" per millilitro", u" per decilitro", u" per litro", u" per chilogrammo", u" per grammo"},
        {u" 퍼 세제곱미터", u" 퍼 밀리리터", u" 퍼 데시리터", u" 퍼 리터", u" 퍼 킬로그램", u" 퍼 그램"},
        {u"每立方米", u"每毫升", u"每分升", u"每升", u"每千克", u"每克"},
        {u"毎立方メートル", u"毎ミリリットル", u"毎デシリットル", u"毎リットル", u"毎キログラム", u"毎グラム"}};
    static const Regex micro_re(u"(?<![\\p{L}0-9.,])(?:([0-9]+(?:[.,][0-9]+)*)\\s?)?[µμ]([gmlLsVAWF])"
                                u"(?:/(m³|m3|m[lL]|d[lL]|[lL]|kg|g))?(?![\\p{L}\\p{N}²³])");
    static const Regex cjk_micro_re(u"(?<![A-Za-z0-9.,])(?:([0-9]+(?:[.,][0-9]+)*)\\s?)?[µμ]([gmlLsVAWF])"
                                    u"(?:/(m³|m3|m[lL]|d[lL]|[lL]|kg|g))?(?![A-Za-z0-9²³])");
    rewrite(t, cjk(l) ? cjk_micro_re : micro_re, [l](Match & m) {
        const char c = (char) group(m, 2)[0];
        const size_t at = std::string(symbols).find(c == 'L' ? 'l' : c);
        Text out = counted(l, group(m, 1), micro[l][at]);
        std::string below = normaliser::ToUtf8(group(m, 3).toLower());
        if (below == "m³") below = "m3";
        for (int i = 0; i < 6; ++i) {
            if (below == denominators[i]) out += per[l][i];
        }
        return out;
    });

    static const Noun ohm[LANGS] = {{u"ohm", u"ohms", 0}, {u"ohm", u"ohms", 0}, {u"Ohm", u"Ohm", 0},
        {u"ohmio", u"ohmios", 0}, {u"ohm", u"ohms", 0}, {u"ohm", u"ohm", 0}, {u"", u"옴", 0}, {u"", u"欧姆", 0},
        {u"", u"オーム", 0}};
    static const char16_t * const scale[LANGS][4] = {{u"milli", u"kil", u"meg", u"giga"},
        {u"milli", u"kil", u"még", u"giga"}, {u"Milli", u"Kilo", u"Mega", u"Giga"}, {u"mili", u"kilo", u"mega", u"giga"},
        {u"mili", u"quilo", u"mega", u"giga"}, {u"milli", u"kilo", u"mega", u"giga"}, {u"밀리", u"킬로", u"메가", u"기가"},
        {u"毫", u"千", u"兆", u"吉"}, {u"ミリ", u"キロ", u"メガ", u"ギガ"}};
    static const Regex ohm_re(u"(?<![\\p{Latin}0-9.,])(?:([0-9]+(?:[.,][0-9]+)*)\\s?)?([mkKMG])?[ΩΩ](?![\\p{L}\\p{N}&&[\\p{Latin}\\p{Greek}0-9]])");
    rewrite(t, ohm_re, [l](Match & m) {
        const Text number = group(m, 1), prefix = group(m, 2);
        if (prefix.isEmpty()) return counted(l, number, ohm[l]);
        const char16_t p = prefix[0];
        Noun noun = ohm[l];
        if (l == DE) noun = {u"ohm", u"ohm", 0};
        return counted(l, number, noun, scale[l][p == u'm' ? 0 : p == u'M' ? 2 : p == u'G' ? 3 : 1]);
    });
}

// The squares and cubes of metres the normalisers have no words for.
void areas_and_volumes(Text & t, int l) {
    if (l == JA) return;
    static const char * const names[] = {"mm", "cm", "dm", "m", "km"};
    static const Noun metre[ZH][5] = {
        {{u"millimeter", u"millimeters", 0}, {u"centimeter", u"centimeters", 0}, {u"decimeter", u"decimeters", 0},
         {u"meter", u"meters", 0}, {u"kilometer", u"kilometers", 0}},
        {{u"millimètre", u"millimètres", 0}, {u"centimètre", u"centimètres", 0}, {u"décimètre", u"décimètres", 0},
         {u"mètre", u"mètres", 0}, {u"kilomètre", u"kilomètres", 0}},
        {{u"millimeter", u"millimeter", 0}, {u"zentimeter", u"zentimeter", 0}, {u"dezimeter", u"dezimeter", 0},
         {u"meter", u"meter", 0}, {u"kilometer", u"kilometer", 0}},
        {{u"milímetro", u"milímetros", 0}, {u"centímetro", u"centímetros", 0}, {u"decímetro", u"decímetros", 0},
         {u"metro", u"metros", 0}, {u"kilómetro", u"kilómetros", 0}},
        {{u"milímetro", u"milímetros", 0}, {u"centímetro", u"centímetros", 0}, {u"decímetro", u"decímetros", 0},
         {u"metro", u"metros", 0}, {u"quilômetro", u"quilômetros", 0}},
        {{u"millimetro", u"millimetri", 0}, {u"centimetro", u"centimetri", 0}, {u"decimetro", u"decimetri", 0},
         {u"metro", u"metri", 0}, {u"chilometro", u"chilometri", 0}},
        {{u"", u"밀리미터", 0}, {u"", u"센티미터", 0}, {u"", u"데시미터", 0}, {u"", u"미터", 0}, {u"", u"킬로미터", 0}}};
    static const char16_t * const chinese[5] = {u"毫米", u"厘米", u"分米", u"米", u"千米"};
    static const Regex re(u"(?<![\\p{Latin}0-9.,])([0-9]+(?:[.,][0-9]+)*)\\s?(mm|cm|dm|km|m)([²³])(?![\\p{Latin}0-9])");
    rewrite(t, re, [l](Match & m) {
        const Text number = group(m, 1);
        const std::string unit = normaliser::ToUtf8(group(m, 2));
        const bool cubic = group(m, 3) == u"³";
        const bool known = l != IT && (unit == "m" ? !(cubic && l == PT) : unit == "km" && l != KO && !(cubic && l == PT));
        if (known) return group(m, 0);
        size_t i = 0;
        while (unit != names[i]) ++i;
        const Number n = read_number(number);
        if (l == ZH) return number + (cubic ? u"立方" : u"平方") + chinese[i];
        const Noun & noun = metre[l][i];
        if (l == EN) return counted(l, number, noun, cubic ? u"cubic " : u"square ");
        if (l == DE) return counted(l, number, noun, cubic ? u"Kubik" : u"Quadrat");
        if (l == KO) return counted(l, number, noun, cubic ? u"세제곱" : u"제곱");
        static const char16_t * const after[IT + 1][4] = {{}, {u" carré", u" carrés", u" cube", u" cubes"}, {},
            {u" cuadrado", u" cuadrados", u" cúbico", u" cúbicos"}, {u" quadrado", u" quadrados", u" cúbico", u" cúbicos"},
            {u" quadrato", u" quadrati", u" cubo", u" cubi"}};
        const bool one = n.one() || (l == FR && n.below_two());
        return counted(l, number, noun, u"", after[l][(cubic ? 2 : 0) + (one ? 0 : 1)]);
    });
}

void per_mille(Text & t, int l) {
    if (l == JA) return;
    if (l == ZH) {
        static const Regex re(u"([0-9]+(?:\\.[0-9]+)?)\\s?‰");
        rewrite(t, re, [](Match & m) { return u"千分之" + group(m, 1); });
        return;
    }
    static const char16_t * const words[ZH] = {u" per mille", u" pour mille", u" Promille", u" por mil", u" por mil",
        u" per mille", u" 퍼밀"};
    static const Regex re(u"(?<=[0-9])\\s?‰");
    rewrite(t, re, [l](Match &) { return Text(words[l]); });
}

// 5G networks: the letter, not grams
void mobile_generation(Text & t, int l) {
    if (l == IT || l == KO || l == JA) return;
    static const char16_t * const digits[6][5] = {{u"two", u"three", u"four", u"five", u"six"},
        {u"deux", u"trois", u"quatre", u"cinq", u"six"}, {u"zwei", u"drei", u"vier", u"fünf", u"sechs"},
        {u"dos", u"tres", u"cuatro", u"cinco", u"seis"}, {u"dois", u"três", u"quatro", u"cinco", u"seis"},
        {u"二", u"三", u"四", u"五", u"六"}};
    static const Regex re(u"(?<![\\p{Latin}0-9.,/+-])([2-6])G(?![\\p{Latin}0-9]| of\\b)");
    rewrite(t, re, [l](Match & m) {
        const Text d = digits[l == ZH ? 5 : l][group(m, 1)[0] - u'2'];
        return l == ZH ? d + u"G" : d + (l == ES ? u" ge" : l == PT ? u" gê" : u" G");
    });
}

// ------------------------------------------------------------------------------------------------------------- currencies

struct Currency {
    char16_t sign;
    Noun names[LANGS];
};

const Currency kCurrencies[] = {
    {u'$', {{u"dollar", u"dollars", 0}, {u"dollar", u"dollars", 0}, {u"Dollar", u"Dollar", 0}, {u"dólar", u"dólares", 0},
            {u"dólar", u"dólares", 0}, {u"dollaro", u"dollari", 0}, {u"", u"달러", 0}, {u"", u"美元", 0}, {u"", u"ドル", 0}}},
    {u'€', {{u"euro", u"euros", 0}, {u"euro", u"euros", 0}, {u"Euro", u"Euro", 0}, {u"euro", u"euros", 0},
            {u"euro", u"euros", 0}, {u"euro", u"euro", 0}, {u"", u"유로", 0}, {u"", u"欧元", 0}, {u"", u"ユーロ", 0}}},
    {u'£', {{u"pound", u"pounds", 0}, {u"livre", u"livres", 1}, {u"Pfund", u"Pfund", 0}, {u"libra", u"libras", 1},
            {u"libra", u"libras", 1}, {u"sterlina", u"sterline", 1}, {u"", u"파운드", 0}, {u"", u"英镑", 0}, {u"", u"ポンド", 0}}},
    {u'¥', {{u"yen", u"yen", 0}, {u"yen", u"yens", 0}, {u"Yen", u"Yen", 0}, {u"yen", u"yenes", 0}, {u"iene", u"ienes", 0},
            {u"yen", u"yen", 0}, {u"", u"엔", 0}, {u"", u"元", 0}, {u"", u"円", 0}}},
    {u'₩', {{u"won", u"won", 0}, {u"won", u"wons", 0}, {u"Won", u"Won", 0}, {u"won", u"wones", 0}, {u"won", u"wons", 0},
            {u"won", u"won", 0}, {u"", u"원", 0}, {u"", u"韩元", 0}, {u"", u"ウォン", 0}}},
    {u'₹', {{u"rupee", u"rupees", 0}, {u"roupie", u"roupies", 1}, {u"Rupie", u"Rupien", 1}, {u"rupia", u"rupias", 1},
            {u"rupia", u"rupias", 1}, {u"rupia", u"rupie", 1}, {u"", u"루피", 0}, {u"", u"卢比", 0}, {u"", u"ルピー", 0}}},
    {u'₽', {{u"ruble", u"rubles", 0}, {u"rouble", u"roubles", 0}, {u"Rubel", u"Rubel", 0}, {u"rublo", u"rublos", 0},
            {u"rublo", u"rublos", 0}, {u"rublo", u"rubli", 0}, {u"", u"루블", 0}, {u"", u"卢布", 0}, {u"", u"ルーブル", 0}}},
    {u'₺', {{u"lira", u"lira", 0}, {u"livre turque", u"livres turques", 1}, {u"Lira", u"Lira", 1}, {u"lira", u"liras", 1},
            {u"lira", u"liras", 1}, {u"lira", u"lire", 1}, {u"", u"리라", 0}, {u"", u"里拉", 0}, {u"", u"リラ", 0}}},
    {u'₪', {{u"shekel", u"shekels", 0}, {u"shekel", u"shekels", 0}, {u"Schekel", u"Schekel", 0}, {u"séquel", u"séqueles", 0},
            {u"shekel", u"shekels", 0}, {u"shekel", u"shekel", 0}, {u"", u"셰켈", 0}, {u"", u"谢克尔", 0}, {u"", u"シェケル", 0}}},
    {u'฿', {{u"baht", u"baht", 0}, {u"baht", u"bahts", 0}, {u"Baht", u"Baht", 0}, {u"baht", u"bahts", 0},
            {u"baht", u"bahts", 0}, {u"baht", u"baht", 0}, {u"", u"바트", 0}, {u"", u"泰铢", 0}, {u"", u"バーツ", 0}}},
    {u'₫', {{u"dong", u"dong", 0}, {u"dong", u"dongs", 0}, {u"Dong", u"Dong", 0}, {u"dong", u"dongs", 0},
            {u"dong", u"dongs", 0}, {u"dong", u"dong", 0}, {u"", u"동", 0}, {u"", u"越南盾", 0}, {u"", u"ドン", 0}}},
    {u'₴', {{u"hryvnia", u"hryvnias", 0}, {u"hryvnia", u"hryvnias", 1}, {u"Hrywnja", u"Hrywnja", 1}, {u"grivna", u"grivnas", 1},
            {u"hryvnia", u"hryvnias", 1}, {u"grivnia", u"grivnie", 1}, {u"", u"흐리우냐", 0}, {u"", u"格里夫纳", 0},
            {u"", u"フリヴニャ", 0}}},
};

const Noun & currency(char16_t sign, int l) {
    for (const Currency & c : kCurrencies) {
        if (c.sign == sign) return c.names[l];
    }
    return kCurrencies[0].names[l];
}

int zeros_of(const Text & suffix) {   // k, M, bn... as powers of ten
    std::string s = normaliser::ToUtf8(Text(suffix).toLower());
    if (!s.empty() && s.back() == '.') s.pop_back();
    if (s == "k") return 3;
    if (s == "m" || s == "mn" || s == "mio" || s == "mln") return 6;
    if (s == "tn" || s == "t") return 12;
    return 9;
}

// An amount with a k, M or bn: 1.5 million dollars
Text large_amount(int l, const Number & n, int zeros, char16_t sign) {
    const Noun & noun = currency(sign, l);
    if (cjk(l)) return shift(n, zeros) + (l == KO ? u" " : u"") + noun.many;
    static const Noun scale[KO][3] = {
        {{u"million", u"million", 0}, {u"billion", u"billion", 0}, {u"trillion", u"trillion", 0}},
        {{u"million", u"millions", 0}, {u"milliard", u"milliards", 0}, {u"billion", u"billions", 0}},
        {{u"Million", u"Millionen", 1}, {u"Milliarde", u"Milliarden", 1}, {u"Billion", u"Billionen", 1}},
        {{u"millón", u"millones", 0}, {u"", u"mil millones", 0}, {u"billón", u"billones", 0}},
        {{u"milhão", u"milhões", 0}, {u"bilhão", u"bilhões", 0}, {u"trilhão", u"trilhões", 0}},
        {{u"milione", u"milioni", 0}, {u"miliardo", u"miliardi", 0}, {u"bilione", u"bilioni", 0}}};
    const Text number = write_number(l, n);
    if (zeros == 3) {
        static const char16_t * const thousand[KO] = {u"thousand", u"mille", u"Tausend", u"mil", u"mil", u"mila"};
        if (l != EN && n.fraction.isEmpty()) return shift(n, 3) + u" " + noun.many;
        return number + u" " + thousand[l] + u" " + noun.many;
    }
    const Noun & word = scale[l][zeros / 3 - 2];
    Text out;
    if (l == ES && zeros == 9) out = (n.one() ? Text(u"mil millones") : number + u" " + word.many);
    else if (n.one()) out = one_word(l, word.feminine) + u" " + word.one;
    else out = number + u" " + ((l == FR || l == PT) && n.below_two() ? word.one : word.many);
    if (l == FR) out += sign == u'€' ? u" d'" : u" de ";
    else out += l == ES || l == PT ? u" de " : l == IT ? u" di " : u" ";
    return out + noun.many;
}

void currencies(Text & t, int l) {
    const Text number(u"([0-9]+(?:[.,][0-9]+)*)");
    static const Regex before_large(u"(?<![\\p{Latin}])(?:US(?=\\$))?([$€£¥₩₹₽₺₪฿₫₴])\\s?" + number +
                                    u"\\s?(k|K|M|m|mn|Mn|Mio\\.?|mln|bn|Bn|BN|B|tn|T)(?![\\p{Latin}0-9])");
    if (l != EN) {
        rewrite(t, before_large, [l](Match & m) {
            return large_amount(l, read_number(group(m, 2)), zeros_of(group(m, 3)), group(m, 1)[0]);
        });
    } else {
        static const Regex exotic(u"([₩₽₺₪฿₫₴])\\s?" + number + u"\\s?(k|K|M|m|mn|bn|B|tn|T)(?![\\p{Latin}0-9])");
        rewrite(t, exotic, [l](Match & m) {
            return large_amount(l, read_number(group(m, 2)), zeros_of(group(m, 3)), group(m, 1)[0]);
        });
    }

    static const Regex after_large(u"(?<![0-9.,])" + number + u"\\s?(k|K|M|Mio\\.?|Mrd\\.?|mln|Mln|mld|Mld|Mds?|bn|Bn|B)\\s?"
                                   u"([$€£¥₩₹₽₺₪฿₫₴])(?!\\s?[0-9])");
    rewrite(t, after_large, [l](Match & m) {
        const Text suffix = group(m, 2);
        const char16_t sign = group(m, 3)[0];
        const bool usual = sign == u'$' || sign == u'€' || sign == u'£';
        const bool letter = suffix == u"k" || suffix == u"K" || suffix == u"M";
        const bool german = l == DE && (suffix.startsWith(u"Mio") || suffix.startsWith(u"Mrd"));
        const bool french = l == FR && suffix.startsWith(u"Md");
        if (usual && l >= FR && l <= PT && (letter || german || french)) return group(m, 0);
        return large_amount(l, read_number(group(m, 1)), zeros_of(suffix), sign);
    });

    if (l == EN) {   // 10 € per month, 3 million €
        static const Regex range(u"(?<![0-9.,$€£¥₹])" + number + u"\\s?[-–]\\s?" + number + u"\\s?([$€£¥₹])(?!\\s?[0-9])");
        rewrite(t, range, [](Match & m) { return group(m, 1) + u" to " + group(m, 3) + group(m, 2); });
        static const Regex after(u"(?<![0-9.,$€£¥₹])" + number + u"(\\s(?:thousand|million|billion|trillion))?\\s?([$€£¥₹])(?!\\s?[0-9])");
        rewrite(t, after, [](Match & m) { return group(m, 3) + group(m, 1) + group(m, 2); });
    }

    // Signs the language's normaliser has no word for, on that side of the number.
    const Text before = l == EN ? u"₩₽₺₪฿₫₴" : l == KO ? u"¥₹₽₺₪฿₫₴" : cjk(l) ? u"₩₹₽₺₪฿₫₴" : u"¥₩₹₽₺₪฿₫₴";
    const Text after = l == EN ? u"₩₽₺₪฿₫₴" : cjk(l) ? u"$€£¥₩₹₽₺₪฿₫₴" : u"¥₩₹₽₺₪฿₫₴";
    static const Regex before_re(u"([$€£¥₩₹₽₺₪฿₫₴])\\s?" + number);
    static const Regex after_re(u"(?<![0-9.,])(?<![$€£¥₩₹₽₺₪฿₫₴]\\s?)" + number + u"\\s?([$€£¥₩₹₽₺₪฿₫₴])(?!\\s?[0-9])");
    rewrite(t, after_re, [&](Match & m) {
        const char16_t sign = group(m, 2)[0];
        return after.indexOf(sign) < 0 ? group(m, 0) : counted(l, group(m, 1), currency(sign, l));
    });
    rewrite(t, before_re, [&](Match & m) {
        const char16_t sign = group(m, 1)[0];
        return before.indexOf(sign) < 0 ? group(m, 0) : counted(l, group(m, 2), currency(sign, l));
    });
}

// ----------------------------------------------------------------------------------------------------------------- signs

void signs(Text & t, int l) {
    static const Regex inside(u"(?<![\\p{L}0-9])([$€£¥])[-−](?=[0-9])");   // $-20
    rewrite(t, inside, [](Match & m) { return u"-" + group(m, 1); });
    if (l == IT || cjk(l)) {
        static const char16_t * const minus[4] = {u"meno ", u"마이너스 ", u"负", u"マイナス"};
        static const Regex amount(u"(?<![\\p{Latin}0-9)\\]])(?<![0-9$€£¥₩₹₽₺₪฿₫₴]\\s)[-−](?=(?:US)?[$€£¥₩₹₽₺₪฿₫₴]\\s?[0-9])");
        rewrite(t, amount, [l](Match &) { return Text(minus[l - IT]); });
    }
    if (l == ZH) {
        // After other words a hyphen joins a name to its number (歼-20), and after a quantity it is a range (20度-25度).
        static const Regex below_zero(u"(?<![0-9%％℃度元]\\s?)(?:(?<=^|[\\s,.;:!?，。、；：！？（(“\"])|(?<=[是为到至达约于在近超了从过即])|"
                                      u"(?<=\\p{Han})(?=[-−][0-9.]+\\s?(?:度|℃|°|摄氏|%|％|元)))[-−](?=[0-9])");
        rewrite(t, below_zero, [](Match &) { return Text(u"负"); });
    }
    if (l == IT) {
        static const Regex times(u"(?<=[0-9])\\s?×\\s?(?=[0-9])"), over(u"(?<=[0-9])\\s?÷\\s?(?=[0-9])"),
            plus(u"(?<=[0-9])\\s?\\+\\s?(?=[0-9])"), positive(u"(?<![\\p{L}0-9+])\\+(?=[0-9]{1,3}(?:[.,][0-9]+)?(?![0-9]|\\s?[0-9]))"),
            less(u"(?<![0-9.,/-])([0-9]{1,6})\\s?[-−]\\s?([0-9]{1,6})(?=\\s?=\\s?(\\?|-?[0-9]{1,6}(?![0-9]|[.,/][0-9])))"),
            equals(u"(?<=[0-9])\\s?=\\s?(?=[-0-9?])");
        rewrite(t, less, [](Match & m) {   // 3-1=2, but not the score in "3-1 = 3 punti"
            const auto value = [&m](int g) { return std::stoi(normaliser::ToUtf8(group(m, g))); };
            const bool sum = group(m, 3) == u"?" || value(1) - value(2) == value(3);
            return sum ? group(m, 1) + u" meno " + group(m, 2) : group(m, 0);
        });
        rewrite(t, times, [](Match &) { return Text(u" per "); });
        rewrite(t, over, [](Match &) { return Text(u" diviso "); });
        rewrite(t, plus, [](Match &) { return Text(u" più "); });
        rewrite(t, positive, [](Match &) { return Text(u"più "); });
        rewrite(t, equals, [](Match &) { return Text(u" uguale a "); });

        static const Regex fraction(u"(?<![\\p{L}0-9/.,-])(?<!\\b(?:il|dal|al|del|nel|IL|Il)\\s)([1-4])/([2-8])(?![0-9/]|[.,][0-9])");
        rewrite(t, fraction, [](Match & m) {
            static const char16_t * const names[9] = {u"", u"", u"", u"terzo", u"quarto", u"quinto", u"sesto", u"settimo", u"ottavo"};
            static const char16_t * const counts[5] = {u"", u"un", u"due", u"tre", u"quattro"};
            const int a = group(m, 1)[0] - u'0', b = group(m, 2)[0] - u'0';
            if (a >= b) return group(m, 0);
            if (b == 2) return Text(u"mezzo");
            Text name = names[b];
            if (a > 1) name.setCharAt(name.length() - 1, u'i');
            return Text(counts[a]) + u" " + name;
        });
    }
}

// ------------------------------------------------------------------------------------------------- dates, times, phrases

// 1900s, 2000's, 100s of people
void english_decades(Text & t) {
    static const Regex century(u"(?<![\\p{L}0-9.,$€£-])(1[1-9]|20)00['’]?[sS](?![\\p{L}0-9])");
    rewrite(t, century, [](Match & m) {
        static const char16_t * const names[] = {u"eleven", u"twelve", u"thirteen", u"fourteen", u"fifteen", u"sixteen",
                                                 u"seventeen", u"eighteen", u"nineteen"};
        const int c = std::stoi(normaliser::ToUtf8(group(m, 1)));
        return c == 20 ? Text(u"two thousands") : Text(names[c - 11]) + u" hundreds";
    });
    static const Regex many(u"(?<![\\p{L}0-9.,$€£-])(10|100|1,?000)s(?= of\\b)");
    rewrite(t, many, [](Match & m) {
        const int32_t n = group(m, 1).length();
        return Text(n == 2 ? u"tens" : n == 3 ? u"hundreds" : u"thousands");
    });
}

// Call 555-1234. Round numbers are a range: call 300-1000 people.
void english_phone(Text & t) {
    static const Regex re(u"(?<![0-9-])(?<![0-9)\\]]\\s)(?![0-9]{2}0-[0-9]{2}00)(?:(?<=\\b(?:[Cc]all|[Pp]hone|[Dd]ial|[Tt]ext|[Tt]el\\.?|[Tt]elephone|[Rr]ing|[Nn]umber is|"
                          u"[Pp]hone number|[Cc]all us at|[Cc]all me at)[:]?\\s)([0-9]{3})|(555))-([0-9]{4})(?![-0-9])");
    rewrite(t, re, [](Match & m) {
        return digit_words(EN, group(m, 1) + group(m, 2)) + u", " + digit_words(EN, group(m, 3));
    });
}

void french_hours(Text & t) {
    static const Regex re(u"(?<![\\p{L}0-9:.,])(1[0-2]|0?[1-9])(?:\\s?[:hH]\\s?([0-5][0-9]))?\\s?([aApP])\\.?\\s?[mM](\\.?)(?![\\p{L}0-9])");
    const Text text = t;
    rewrite(t, re, [&text](Match & m) {
        const int hour = std::stoi(normaliser::ToUtf8(group(m, 1)));
        const bool morning = group(m, 3) == u"a" || group(m, 3) == u"A";
        const Text minutes = group(m, 2) == u"00" ? Text() : group(m, 2);
        Text out;
        if (hour == 12) {
            out = morning ? u"minuit" : u"midi";
            if (!minutes.isEmpty()) out += u" " + minutes;
        } else {
            out = group(m, 1) + (hour == 1 ? u" heure" : u" heures");
            if (!minutes.isEmpty()) out += u" " + minutes;
            out += morning ? u" du matin" : hour < 6 ? u" de l'après-midi" : u" du soir";
        }
        int32_t next = end_of(m);
        while (next < text.length() && u_isUWhiteSpace(text[next])) ++next;
        const bool ends = next == text.length() || (next > end_of(m) && u_isupper(text.char32At(next)));
        return out + (ends ? group(m, 4) : Text());
    });
}

// um 14h30, a las 14h30, alle 14h30: with a colon the normalisers read a time of day
void times_of_day(Text & t, int l) {
    static const Text time(u"([01]?[0-9]|2[0-4])\\s?h\\s?([0-5][0-9])(?!\\s?(?:m|min|mn|mins)\\b)(?![\\p{L}0-9²³/])");
    static const Regex german(u"(?<=\\b(?:[Uu]m|[Aa]b|[Gg]egen)\\s)" + time), uhr(u"(?<![\\p{L}0-9:.,])" + time + u"(?=\\s?Uhr\\b)"),
        span(u"(?<=\\b[Vv]on\\s)" + time + u"(\\sbis\\s)" + time),
        spanish(u"(?<=\\b(?:[Aa]|[Dd]esde|[Hh]asta|[Ss]obre|[Ee]ntre|y)\\slas\\s|\\b[Aa]\\sla\\s)" + time),
        italian(u"(?<=\\b(?:[Dd]?[Aa]lle|[Oo]re)\\s|\\b[Dd]?[Aa]ll['’])" + time);
    const auto clock = [](Match & m) { return group(m, 1) + u":" + group(m, 2); };
    if (l == DE) {
        rewrite(t, span, [](Match & m) {
            return group(m, 1) + u":" + group(m, 2) + group(m, 3) + group(m, 4) + u":" + group(m, 5);
        });
        rewrite(t, german, clock);
        rewrite(t, uhr, clock);
    }
    if (l == ES) rewrite(t, spanish, clock);
    if (l == IT) rewrite(t, italian, clock);
}

// 1h30m, 1h30
void durations(Text & t, int l) {
    if (l == EN) return;
    static const Noun hour[LANGS] = {{}, {u"heure", u"heures", 1}, {u"Stunde", u"Stunden", 1}, {u"hora", u"horas", 1},
        {u"hora", u"horas", 1}, {u"ora", u"ore", 1}, {u"", u"시간", 0}, {u"", u"小时", 0}, {u"", u"時間", 0}};
    static const Noun minute[LANGS] = {{}, {u"minute", u"minutes", 1}, {u"Minute", u"Minuten", 1}, {u"minuto", u"minutos", 0},
        {u"minuto", u"minutos", 0}, {u"minuto", u"minuti", 0}, {u"", u"분", 0}, {u"", u"分钟", 0}, {u"", u"分", 0}};
    static const Regex re(u"(?<![\\p{Latin}0-9:.,])([0-9]{1,3})\\s?h\\s?([0-9]{1,2})(\\s?(?:m|min|mn|mins))?(?![\\p{Latin}0-9²³/])");
    rewrite(t, re, [l](Match & m) {
        const bool known = l == FR || l == PT || l == KO || group(m, 2).length() < 2 || (l == ES && group(m, 0).indexOf(u' ') >= 0);
        if (known && group(m, 3).isEmpty()) return group(m, 0);
        Text h = counted(l, group(m, 1), hour[l]);
        if (l == IT && group(m, 1) == u"1") h = u"un'ora";
        if (group(m, 2) == u"00") return h;
        return h + (l == JA || l == ZH ? u"" : u" ") + (l == ES || l == PT || l == IT ? (l == ES ? u"y " : u"e ") : u"") +
               counted(l, group(m, 2), minute[l]);
    });
}

void for_example(Text & t, int l) {
    static const Regex re(u"(?<![\\p{L}0-9.])([pP])\\.\\s?(ex|ej|es)\\.(?![\\p{L}0-9])");
    static const char16_t * const abbreviations[LANGS] = {u"", u"ex", u"", u"ej", u"ex", u"es", u"", u"", u""};
    static const char16_t * const words[LANGS] = {u"", u"ar exemple", u"", u"or ejemplo", u"or exemplo", u"er esempio", u"", u"", u""};
    rewrite(t, re, [l](Match & m) { return group(m, 2) == abbreviations[l] ? group(m, 1) + words[l] : group(m, 0); });
}

// ---------------------------------------------------------------------------------------------------------------- letters

// Letters Unicode doesn't take apart into a plain one and an accent.
void plain_letters(Text & t, int l) {
    static const std::map<char16_t, const char16_t *> plain = {
        {u'ø', u"o"}, {u'Ø', u"O"}, {u'ł', u"l"}, {u'Ł', u"L"}, {u'đ', u"d"}, {u'Đ', u"D"}, {u'ð', u"d"}, {u'Ð', u"D"},
        {u'þ', u"th"}, {u'Þ', u"Th"}, {u'ß', u"ss"}, {u'ẞ', u"SS"}, {u'æ', u"ae"}, {u'Æ', u"Ae"}, {u'œ', u"oe"}, {u'Œ', u"Oe"},
        {u'ı', u"i"}, {u'ħ', u"h"}, {u'Ħ', u"H"}, {u'ŋ', u"ng"}, {u'Ŋ', u"Ng"}, {u'ŧ', u"t"}, {u'Ŧ', u"T"}, {u'ə', u"e"}, {u'Ə', u"E"}};
    if (l == IT) return;   // its normaliser keeps them
    // The normaliser reads ß, æ and œ itself. ł and ı keep the reading the published benchmark results were made with.
    const Text kept = l == DE ? u"ßẞłı" : l == FR ? u"æÆœŒł" : u"";
    Text out;
    int32_t from = 0;
    for (int32_t i = 0; i < t.length(); ++i) {
        const char16_t c = t[i];
        if (c < 0xC0 || c > 0x1E9E) continue;
        const auto it = plain.find(c);
        if (it == plain.end()) continue;
        if (kept.indexOf(c) >= 0) continue;
        Text with = it->second;
        if (l == DE) {
            if (c == u'ø') with = u"ö";
            if (c == u'Ø') with = u"Ö";
            if (c == u'æ') with = u"ä";
            if (c == u'Æ') with = u"Ä";
        }
        out.append(t, from, i - from);
        out += with;
        from = i + 1;
    }
    if (from == 0) return;
    out.append(t, from, t.length() - from);
    t = out;
}

// --------------------------------------------------------------------------------------------------------------- capitals

struct Lexicon {
    std::unordered_set<std::string> words, either;
};

std::unordered_set<std::string> split(const char16_t * list) {
    std::unordered_set<std::string> out;
    const Text all(list);
    for (int32_t from = 0, space; (space = all.indexOf(u' ', from)) >= 0; from = space + 1) {
        if (space > from) out.insert(normaliser::ToUtf8(all.tempSubStringBetween(from, space)));
    }
    return out;
}

const Lexicon & lexicon(int l) {
    switch (l) {
        case FR: { static const Lexicon x = {split(kWords_fr), split(kEither_fr)}; return x; }
        case DE: { static const Lexicon x = {split(kWords_de), split(kEither_de)}; return x; }
        case ES: { static const Lexicon x = {split(kWords_es), split(kEither_es)}; return x; }
        case PT: { static const Lexicon x = {split(kWords_pt), split(kEither_pt)}; return x; }
        case IT: { static const Lexicon x = {split(kWords_it), split(kEither_it)}; return x; }
        default: { static const Lexicon x = {split(kWords_en), split(kEither_en)}; return x; }
    }
}

struct Token {
    int32_t begin, end;       // letters only
    std::string lower;
    int32_t letters;
    bool contraction = false;   // DON'T, WE'LL
};

bool is_vowel(UChar32 c) {
    static const Text vowels(u"aeiouyàáâãäåæèéêëìíîïòóôõöùúûüýœ");
    return vowels.indexOf(c) >= 0;
}

// Long words with a single vowel (THANKS) are in the lists; the others are taken for acronyms (LGBTIQ).
bool pronounceable(const Token & k, int l) {
    const Text w = normaliser::FromUtf8(k.lower);
    if (w.length() > 1 && w[0] == w[1] && !is_vowel(w[0]) && !(l == ES && w[0] == u'l')) return false;
    int consonants = 0, vowels = 0;
    for (int32_t i = 0; i < w.length(); ++i) {
        if (is_vowel(w[i])) {
            ++vowels;
            consonants = 0;
        } else if (++consonants > (l == DE ? 5 : 4) || consonants > (vowels ? 5 : l == DE ? 4 : 3)) {
            return false;
        }
    }
    return vowels > (w.length() >= 6 ? 1 : 0) && vowels < w.length();
}

bool is_roman(const Text & w) {
    static const Regex re(u"^(?=..)M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$");
    return !re.FindAll(w).empty();
}

// Acronyms said as a word that the language's normaliser would spell.
bool spoken(const std::string & lower, int l) {
    static const std::unordered_set<std::string> none, it = {"nato", "nasa", "onu", "rai", "fiat", "fifa", "uefa", "unicef",
        "ikea", "opec", "covid", "osce", "coni", "inps", "istat", "enel", "ansa", "aids", "imu", "irpef"},
        fr = {"otan", "sida", "ovni", "smic", "insee", "cnil"}, es = {"otan", "sida", "ovni", "renfe", "pyme"},
        pt = {"otan", "sida", "ovni", "ibama", "anvisa"};
    return (l == IT ? it : l == FR ? fr : l == ES ? es : l == PT ? pt : none).count(lower) > 0;
}

bool before_us(const std::string & lower) {   // TELL US, not the country
    static const std::unordered_set<std::string> verbs = {"tell", "let", "give", "with", "join", "contact", "call", "follow",
        "help", "about", "show", "visit", "email", "ask", "support", "find", "text", "make", "makes", "between"};
    return verbs.count(lower) > 0;
}

// The word to send in "text STOP to 88800", which stays as it is written.
bool to_a_short_code(const Text & t, int32_t end) {
    int32_t i = end, letters = 0, digits = 0;
    if (i >= t.length() || t[i] != u' ') return false;
    for (++i; i < t.length() && t[i] >= u'a' && t[i] <= u'z'; ++i) ++letters;
    if (letters == 0 || letters > 4 || i >= t.length() || t[i] != u' ') return false;
    for (++i; i < t.length() && is_digit(t[i]); ++i) ++digits;
    return digits >= 4 && digits <= 6;
}

bool stressed(const std::string & lower, int l) {
    static const std::unordered_set<std::string> words[KO] = {
        {"not", "now", "all", "yes", "why", "how", "you", "the", "and", "but", "any", "her", "she", "our"},
        {"pas", "non", "oui", "moi", "toi", "une", "les", "des"},
        {"nie", "nur", "und", "ich", "wir", "sie", "ihr", "wie", "bis", "nun", "gar"},
        {"muy", "hoy", "los", "las", "una", "por", "con", "que"},
        {"sim", "nem", "uma", "mas", "por", "que", "meu", "sua"},
        {"non", "mai", "tre", "che", "una", "per", "suo", "mio"}};
    if (words[l].count(lower)) return true;
    for (const char c : lower) {
        if ((unsigned char) c >= 0x80) return true;   // acronyms are written without accents
    }
    return false;
}

// Words in capitals are read as words, acronyms stay in capitals. Several words in a row are clear. A word on its own is
// taken for one from four letters, or if it is often stressed (NOT): a shorter one may be an acronym nobody listed. Beside
// an acronym it takes five letters.
void capitals(Text & t, int l) {
    if (l > IT) return;
    std::vector<Token> run;
    std::vector<std::pair<Token, bool>> change;   // and whether it is a name
    const std::unordered_set<std::string> * acronyms = nullptr;

    const auto text_of = [&t](const Token & k) { return Text(t, k.begin, k.end - k.begin); };
    const auto is_acronym = [&](const Token & k) {
        if (!acronyms) {
            static const std::unordered_set<std::string> all = split(kAcronyms);
            acronyms = &all;
        }
        return acronyms->count(normaliser::ToUtf8(text_of(k))) > 0;
    };
    const auto is_word = [&](const Token & k) {
        if (k.contraction) return true;
        if (lexicon(l).words.count(k.lower)) return true;
        return k.letters >= 6 && !is_acronym(k) && !is_roman(text_of(k)) && pronounceable(k, l);
    };
    const auto finish = [&] {
        int words = 0, unknown = 0, others = 0;
        const auto either = [l](const Token & k) { return lexicon(l).either.count(k.lower) > 0; };
        const auto spelled = [&](const Token & k) { return is_acronym(k) || is_roman(text_of(k)) || !pronounceable(k, l); };
        for (const Token & k : run) {
            if (k.letters < 2 || spoken(k.lower, l)) continue;
            if (is_word(k)) ++words;
            else if (either(k) || (k.letters >= 4 && !spelled(k))) ++unknown;
            else ++others;
        }
        const bool all = words >= 2 ? words >= others : words == 1 && unknown > 0 && others == 0;
        for (size_t i = 0; i < run.size(); ++i) {
            const Token & k = run[i];
            if (spoken(k.lower, l)) {
                change.push_back({k, true});
            } else if (all) {
                const bool pronoun = l == EN && k.lower == "us" && i > 0 && before_us(run[i - 1].lower);
                if (k.letters > 1 && !is_word(k) && !either(k) && spelled(k) && !pronoun) continue;
                change.push_back({k, false});
            } else if (k.contraction || ((k.letters >= 5 || (others == 0 && !to_a_short_code(t, k.end) && (k.letters >= 4 || stressed(k.lower, l)))) &&
                        is_word(k) && !is_acronym(k))) {
                change.push_back({k, false});
            }
        }
        run.clear();
    };

    for (int32_t i = 0; i < t.length();) {
        UChar32 c = t.char32At(i);
        if (!u_isalpha(c)) {
            i += U16_LENGTH(c);
            continue;
        }
        Token k;
        k.begin = i;
        k.letters = 0;
        bool upper = true;
        while (i < t.length() && (u_isalpha(c = t.char32At(i)) || u_getCombiningClass(c))) {
            if (u_isalpha(c)) {
                ++k.letters;
                upper = upper && u_isupper(c);
            }
            i += U16_LENGTH(c);
        }
        k.end = i;
        const auto joined = [&t](int32_t at) {   // to a number, as in B2B or SAVE20, or in an address
            if (at < 0 || at >= t.length()) return false;
            const char16_t x = t[at];
            return is_digit(x) || x == u'_' || x == u'@' || x == u'/' || x == u'#';
        };
        const bool dotted = k.letters == 1 && k.end < t.length() && t[k.end] == u'.' &&
                            ((k.end + 1 < t.length() && u_isalpha(t.char32At(k.end + 1))) ||
                             (k.begin > 1 && t[k.begin - 1] == u'.' && u_isalpha(t[k.begin - 2])));
        const bool code = joined(k.begin - 1) || joined(k.end) || dotted ||
                          (k.end + 1 < t.length() && t[k.end] == u'-' && is_digit(t[k.end + 1])) ||
                          (k.begin > 1 && t[k.begin - 1] == u'-' && is_digit(t[k.begin - 2]));
        if (!upper || code) {
            // "NASA's": the ending belongs to the word before it
            const bool ending = !upper && k.letters <= 2 && k.begin > 0 && (t[k.begin - 1] == u'\'' || t[k.begin - 1] == u'’');
            if (!ending) finish();
            continue;
        }
        k.lower = normaliser::ToUtf8(text_of(k).toLower());
        if (l == EN && !run.empty() && k.begin == run.back().end + 1 && (t[k.begin - 1] == u'\'' || t[k.begin - 1] == u'’') &&
            (k.lower == "t" || k.lower == "ll" || k.lower == "re" || k.lower == "ve" || k.lower == "d" || k.lower == "m")) {
            run.back().contraction = true;
            run.back().end = k.end;
            continue;
        }
        run.push_back(k);
    }
    finish();
    if (change.empty()) return;

    Text out;
    int32_t from = 0;
    for (const auto & [k, name] : change) {
        Text word = text_of(k);
        if (k.letters == 1 && !k.contraction) {
            const auto quote = [&t](int32_t at) { return at >= 0 && at < t.length() && (t[at] == u'\'' || t[at] == u'’'); };
            const bool article = is_vowel(u_tolower(word.char32At(0))) && !(l == EN && word != u"A");
            if (!article && !quote(k.begin - 1) && !quote(k.end)) continue;   // PLAN B
        }
        int32_t before = k.begin;
        while (before > 0 && !u_isalnum(t[before - 1]) && t[before - 1] != u'.' && t[before - 1] != u'!' && t[before - 1] != u'?' &&
               t[before - 1] != u'\n') --before;
        const bool first = (before == 0 || !u_isalnum(t[before - 1])) &&
                           !(k.begin > 0 && (t[k.begin - 1] == u'\'' || t[k.begin - 1] == u'’'));
        word.toLower();
        if (l == EN && word.startsWith(u"i'")) word.setCharAt(0, u'I');
        if (first || name) word.replace(0, U16_LENGTH(word.char32At(0)), Text(word, 0, U16_LENGTH(word.char32At(0))).toUpper());
        out.append(t, from, k.begin - from);
        out += word;
        from = k.end;
    }
    out.append(t, from, t.length() - from);
    t = out;
}

}  // namespace

std::string neutts_written_text(const std::string & text, const std::string & iso) {
    const int l = lang_of(iso);
    if (l == LANGS) return text;
    bool digit = false, sign = false, caps = false;
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = (unsigned char) text[i];
        digit = digit || (c >= '0' && c <= '9');
        sign = sign || c >= 0x80;
        caps = caps || (c >= 'A' && c <= 'Z');
    }
    if (!digit && !sign && !caps && text.find('.') == std::string::npos) return text;

    Text t = normaliser::FromUtf8(text);
    if (sign) plain_letters(t, l);
    if (digit) {
        isbn(t, l);
        long_numbers(t, l);
        signs(t, l);
        times_of_day(t, l);
        durations(t, l);
        mobile_generation(t, l);
        currencies(t, l);
        if (l == EN) english_decades(t), english_phone(t);
        if (l == FR) french_hours(t);
    }
    if (sign) {
        micro_and_ohm(t, l);
        areas_and_volumes(t, l);
        powers(t, l);
        per_mille(t, l);
    }
    if (l == FR || l == ES || l == PT || l == IT) for_example(t, l);
    if (caps || sign) capitals(t, l);
    return normaliser::ToUtf8(t);
}
