# A trimmed ICU for the normaliser

ICU is the normaliser's one large dependency. A stock ICU 78 is about 38 MB, and
33 MB of that is data: collation, time zones, calendars, display names for 800
locales, break-iteration dictionaries, transliteration and character-set
converters. The normaliser uses almost none of it. This folder builds an ICU
with only the data the normaliser reads, checks that the output does not
change, and gives you static libraries for macOS, Linux, iOS and Android.

| ICU in a linked, dead-stripped binary | full ICU | trimmed ICU |
| --- | --- | --- |
| data (`libicudata.a`) | 33.11 MB | 0.49 MB |
| code (`libicuuc.a`, `libicui18n.a`) | 1.65 MB | 1.65 MB |
| **total, macOS arm64** | **34.75 MB** | **2.13 MB** |
| total, iOS arm64 | | 2.12 MB |
| total, Android arm64 | | 2.25 MB |

Measured with the linker map of `icu_probe` (every language, Chinese and
Japanese included), linked with `-dead_strip` or `--gc-sections`. For
comparison, Homebrew's shared ICU 78 is 38.4 MB of dylibs.

## Use it

```sh
icu/build_icu.sh                              # macOS or Linux, for this machine
icu/build_icu.sh --target ios                 # iPhone (arm64); also ios-sim
ANDROID_NDK=... icu/build_icu.sh --target android-arm64   # also android-armv7, android-x86_64

cmake -S . -B build -DNORMALISER_ICU_PREFIX=$PWD/build-icu/ios-trimmed ...
```

`build_icu.sh` downloads the pinned ICU release (source and data archives,
checked against their SHA-256) into `build-icu/downloads/`. It writes
`build-icu/<target>-trimmed/` with `include/` and `lib/` (static `libicuuc.a`,
`libicui18n.a`, and `libicudata.a` with the data inside). The data is compiled
into the library, so there is no data file to ship or find at run time.

`NORMALISER_ICU_PREFIX` points the build at that directory directly. It is
needed for iOS and Android: their toolchains move `find_package(ICU)`'s search
into the SDK, where it can pick up the SDK's own `unicode/` headers. The setup
lives in `cmake/icu.cmake`, so a package that bundles the normaliser's sources
can include the same file. On a Mac or
Linux, `-DICU_ROOT=...` works too. Link with `-dead_strip` (Apple) or
`-Wl,--gc-sections` (elsewhere) to drop the ICU code the normaliser never
calls; `build_icu.sh` compiles ICU with a section per function so that this
works.

Other variants, for the checks: `--variant full` (all of ICU's data, built the
same way) and `--variant trace` (all data, with ICU's data tracing on).

## What the normaliser uses from ICU

From the code:

- **Regular expressions** (`RegexPattern`, `RegexMatcher`), with only the
  case-insensitive and Unix-lines flags. There is no `UREGEX_UWORD` and no `\X`,
  so no break iteration.
- **Unicode sets and character properties** (`UnicodeSet`, `u_isalpha` and the
  like), and upper-casing (`toUpper`, `u_toupper`). These tables are compiled
  into ICU's code, not its data.
- **Unicode normalisation** (`Normalizer2`: NFC, NFD, NFKC, NFKD). NFC and NFD
  are compiled in; NFKC and NFKD need `nfkc.nrm`.
- **Spelling numbers as words** (`RuleBasedNumberFormat`, spellout), for
  English only: the other languages have their own number-word code
  (`src/num2words/` and the language folders).

What it actually opens is recorded in `data_used.txt`, written by
`icu/check.sh trace`. That runs every corpus line in every language through a
build on an ICU with tracing on and lists each data file and resource ICU
opened. It is NFKC, English spellout rules, English and root number symbols,
a few currency entries that the number formatter reads, the numbering-system
and plural tables, and the locale-fallback files it tries on the way.

## What `filter.json` keeps

`filter.json` is an [ICU data filter](https://unicode-org.github.io/icu/userguide/icu_data/buildtool.html).
It is additive: only what it names goes in.

| Kept | Why |
| --- | --- |
| locale `en` and root, in the `locales`, `curr` and `rbnf` trees | English spellout rules, and the number symbols and currency data the number formatter loads with them |
| `curr/supplementalData` | which currency a region uses (the formatter asks) |
| `nfkc.nrm` | NFKC and NFKD |
| `numberingSystems`, `plurals`, `pluralRanges` | read by the number formatter |
| `langInfo`, `metadata`, `icuver`, `icustd` | margin: likely-subtags and locale-alias data that locale handling can reach on other system locales, and ICU's version stamps (about 110 KB together) |

Whole files are kept, not single resources, so an input the corpora never
reached still finds its data. Everything else is gone: collation, break
iteration, transliteration, converters, time zones, units, display names and
every locale but English.

## How it is checked

`icu/check.sh` (about two minutes once ICU is built) does all of this:

1. Builds ICU twice, full and trimmed, the same way apart from the filter.
2. Builds the normaliser on each, with every language on, Chinese and Japanese
   included.
3. Runs `icu_probe` on both over the same input: every line of every parity
   corpus for its own language, 400 fuzz strings per language (from
   `test/parity/fuzz_registry.py`'s generator), and every 25th line of every
   other language's corpora. Each goes through with the frontend off and on:
   390,026 normalisations over 42 languages.
4. Repeats that under five system locales (`C`, German, Turkish, Arabic,
   Taiwanese Chinese). ICU falls back through the system locale when it looks
   data up, and those locales' files are not in the trimmed ICU.
5. Fails on any output that differs between the two builds.

It needs no Python normaliser: it compares the C++ normaliser with itself on
two ICUs. Parity with Python stays the parity suite's job.

A build on `NORMALISER_ICU_PREFIX` also gets the ctest `icu_trimmed_smoke`
(about 40 s). It runs every corpus and the fuzz set through that one build and
fails on any error the normaliser does not raise on purpose. That catches
missing data that raises, but not output that changes quietly: that needs
`icu/check.sh`.

### Results, 14 Dec 2026, ICU 78.3

| Where | What ran | Result |
| --- | --- | --- |
| macOS arm64 | `icu/check.sh`: 390,026 inputs, 42 languages, 5 system locales | identical to full ICU |
| macOS arm64 | Python parity suites on the trimmed build: English, French, German, Spanish, Portuguese, Korean, Urdu and the 33 light languages | all match Python |
| macOS arm64 | every target, Chinese and Japanese on; ctest | pass |
| iOS simulator (arm64) | 377,318 inputs, 40 languages (no Chinese or Japanese) | identical to the Mac on full ICU |
| iPhone (arm64) | built and linked | not run on a phone |
| Android arm64 | built and linked | not run on a phone |
| Android armv7, x86_64 | ICU built | normaliser not linked |
| Linux | `build_icu.sh` supports it | not tried |

Output also does not change with the system locale, on either build. Two inputs
raise an error on both builds: a 4,300-digit number, where the normaliser
copies Python's `int()` digit limit on purpose. Chinese and Japanese parity
with Python was not run (it needs jieba and pyopenjtalk); for those two the
evidence is the full-against-trimmed comparison.

**There is also a guard at run time.** When ICU has no spellout rules for a
language, it does not fail: it falls back through the system locale. On the
trimmed ICU, French would come out as English words. `SpelloutCardinal` and
`SpelloutOrdinal` (`src/base/resources/icu_number.cpp`) now check which
language the rules really came from, and throw if it is not the one asked for.

## When to run the check again

Run `icu/check.sh` after:

- a normaliser change that touches ICU: a new ICU call, a regex using `\X`,
  `\N{...}` or `UREGEX_UWORD`, or a new `Normalizer2` form;
- a language starting to use ICU spellout. Add its locale to `localeFilter` in
  `filter.json` first, or the guard above throws;
- a new ICU version. Change `ICU_VERSION` and both SHA-256 values in
  `build_icu.sh`, then also run `icu/check.sh trace` and review the change in
  `data_used.txt`.

## Left out on purpose

- **ICU's own feature switches** (`UCONFIG_NO_COLLATION`,
  `UCONFIG_NO_BREAK_ITERATION`) would remove another 175 KB and 63 KB of code,
  about 11% of what is left. They change the layout of ICU classes the
  normaliser creates, such as `RuleBasedNumberFormat`. The installed headers
  would then have to carry the same switches, and a mismatch corrupts memory
  without any error. Not worth 240 KB.
- **Dropping resources inside a file** (ICU's `resourceFilters`, such as
  keeping only `NumberElements` of `root.res`) could save another 100-200 KB.
  But that is exactly where an input the corpora missed would break.

## Files

| File | What |
| --- | --- |
| `build_icu.sh` | builds ICU (trimmed, full or trace) for macOS, Linux, iOS or Android |
| `../cmake/icu.cmake` | defines the `ICU::` targets from `NORMALISER_ICU_PREFIX`, or from a system ICU |
| `filter.json` | the data filter |
| `check.sh` | the whole check, or `check.sh trace` to rewrite `data_used.txt` |
| `check_trimmed_icu.py` | builds the check input, runs the probes, compares (`compare`), checks one build for unexpected errors (`smoke`), writes the trace list (`trace`) |
| `CMakeLists.txt` | builds `icu_probe` with the tests, and adds `icu_trimmed_smoke` on a `NORMALISER_ICU_PREFIX` build |
| `icu_probe.cpp` | runs the normaliser over the input; optionally records the ICU data opened |
| `data_used.txt` | the ICU data the normaliser opened, from the last trace |
