"""Generated from upstream english_tables.inc by gen_tables.py. Do not edit by hand.
Regenerate: python gen_tables.py --inc <path> --out frontend_tables.py
"""

ABBREVIATIONS = [
    ("\\b(?:CO|co|Co)\\.(?:UK|uk|Uk)\\b", "co, dot U K", 0),
    ("\\bmrs\\.", "Missus", 1),
    ("\\bmr\\.", "Mister", 1),
    ("\\bdrs\\.", "Doctors", 1),
    ("\\bjr\\.", "junior", 2),
    ("\\bsr\\.", "senior", 2),
    ("\\brev\\.", "Reverend", 1),
    ("\\bhon\\.", "Honorable", 1),
    ("\\bsgt\\.", "Sergeant", 1),
    ("\\bcapt\\.", "Captain", 1),
    ("\\bmaj\\.", "Major", 1),
    ("\\bcol\\.", "Colonel", 1),
    ("\\blt\\.", "Lieutenant", 1),
    ("\\bgen\\.", "General", 1),
    ("\\blb\\.", "pounds", 2),
    ("\\brep\\.", "representative", 1),
    ("\\bave\\.", "avenue", 2),
    ("\\bjan\\.", "January", 2),
    ("\\bfeb\\.", "February", 2),
    ("\\bmar\\.", "March", 2),
    ("\\bapr\\.", "April", 2),
    ("\\bjun\\.", "June", 2),
    ("\\bjul\\.", "July", 2),
    ("\\baug\\.", "August", 2),
    ("\\bsep\\.", "September", 2),
    ("\\boct\\.", "October", 2),
    ("\\bnov\\.", "November", 2),
    ("\\bdec\\.", "December", 2),
    ("\\bltd\\.", "limited", 2),
    ("\\bfig\\.", "figure", 1),
    ("\\bfigs\\.", "figures", 1),
    ("\\bgent\\.", "gentlemen", 2),
    ("\\besq\\.", "esquire", 2),
    ("\\bbros\\.", "brothers", 2),
    ("\\bind\\.", "independent", 2),
    ("\\bmme\\.", "Madame", 1),
    ("\\bpro\\.", "professional", 2),
    ("\\bvs\\.", "versus", 1),
    ("\\bprof\\.", "Professor", 1),
    ("\\bMrs\\.", "Missus", 1),
    ("\\bMr\\.", "Mister", 1),
    ("\\bDrs\\.", "Doctors", 1),
    ("\\bCo\\.", "co", 2),
    ("\\bCO\\.", "C O", 2),
    ("\\bJr\\.", "junior", 2),
    ("\\bSr\\.", "senior", 2),
    ("\\bRd\\.", "Road", 2),
    ("\\bLn\\.", "Lane", 2),
    ("\\bBlvd\\.", "Boulevard", 2),
    ("\\bRev\\.", "Reverend", 1),
    ("\\bHon\\.", "Honorable", 1),
    ("\\bSgt\\.", "Sergeant", 1),
    ("\\bCapt\\.", "Captain", 1),
    ("\\bMaj\\.", "Major", 1),
    ("\\bCol\\.", "Colonel", 1),
    ("\\bLt\\.", "Lieutenant", 1),
    ("\\bGen\\.", "General", 1),
    ("\\bProf\\.", "Professor", 1),
    ("\\bRep\\.", "representative", 1),
    ("\\bAve\\.", "Avenue", 2),
    ("\\bJan\\.", "January", 2),
    ("\\bFeb\\.", "February", 2),
    ("\\bMar\\.", "March", 2),
    ("\\bApr\\.", "April", 2),
    ("\\bJun\\.", "June", 2),
    ("\\bJul\\.", "July", 2),
    ("\\bAug\\.", "August", 2),
    ("\\bSep\\.", "September", 2),
    ("\\bOct\\.", "October", 2),
    ("\\bNov\\.", "November", 2),
    ("\\bDec\\.", "December", 2),
    ("\\bLtd\\.", "limited", 2),
    ("\\bFig\\.", "figure", 1),
    ("\\bFigs\\.", "figures", 1),
    ("\\bGent\\.", "gentlemen", 2),
    ("\\bEsq\\.", "esquire", 2),
    ("\\bBros\\.", "brothers", 2),
    ("\\bMme\\.", "Madame", 1),
    ("\\bVs\\.", "versus", 1),
    ("\\bProf\\.", "Professor", 1),
    ("\\bkg\\.", "kilograms", 2),
    ("\\bμg\\.", "micrograms", 2),
    ("\\bng\\.", "nanograms", 2),
    ("\\bmg\\.", "milligrams", 2),
    ("\\blb\\.", "pounds", 2),
    ("\\bcm\\.", "centimeters", 2),
    ("\\bkhz\\.", "kilohertz", 2),
    ("\\bmph\\.", "miles per hour", 2),
    ("\\bkm\\.", "kilometers", 2),
    ("\\betc\\.", "etcetera", 2),
    ("\\bInc\\.", "Ink", 2),
    ("\\be.g\\.", "for example", 1),
    ("\\bi.e\\.", "that is", 1),
    ("\\bpp\\.", "pages", 1),
    ("\\bblvd\\.", "boulevard", 2),
    ("\\bBlvd\\.", "Boulevard", 2),
    ("\\bPh.D\\.", "P H D", 2),
    ("(?<![0-9][ \\-\\.])\\b999\\.(?![ \\-\\.][0-9])", "nine nine nine.", 0),
    ("(?<![0-9][ \\-\\.])\\b911\\.(?![ \\-\\.][0-9])", "nine one one.", 0),
]

SHORTENINGS = [
    ("\\bmg/dL\\b", "milligrams per deciliter", 0),
    ("\\bmg/dl\\b", "milligrams per deciliter", 0),
    ("\\bmmol/L\\b", "millimoles per liter", 0),
    ("\\bJan\\b", "January", 0),
    ("\\bFeb\\b", "February", 0),
    ("\\bMar\\b", "March", 0),
    ("\\bApr\\b", "April", 0),
    ("\\bJun\\b", "June", 0),
    ("\\bJul\\b", "July", 0),
    ("\\bAug\\b", "August", 0),
    ("\\bSep\\b", "September", 0),
    ("\\bOct\\b", "October", 0),
    ("\\bNov\\b", "November", 0),
    ("\\bDec\\b", "December", 0),
    ("\\bMon\\b", "Monday", 0),
    ("\\bTues\\b", "Tuesday", 0),
    ("\\bThurs\\b", "Thursday", 0),
    ("\\bFri\\b", "Friday", 0),
    ("\\bmon\\b", "Monday", 0),
    ("\\btues\\b", "Tuesday", 0),
    ("\\bthurs\\b", "Thursday", 0),
    ("\\bfri\\b", "Friday", 0),
    ("\\bmrs\\b", "Missus", 0),
    ("\\bmr\\b", "Mister", 0),
    ("\\bdrs\\b", "Doctors", 0),
    ("\\bjr\\b", "junior", 0),
    ("\\bsr\\b", "senior", 0),
    ("\\bsgt\\b", "Sergeant", 0),
    ("\\bcapt\\b", "Captain", 0),
    ("\\bcol\\b", "Colonel", 0),
    ("\\bprof\\b", "Professor", 0),
    ("\\bave\\b", "avenue", 0),
    ("\\bjan\\b", "January", 0),
    ("\\bfeb\\b", "February", 0),
    ("\\bapr\\b", "April", 0),
    ("\\bjun\\b", "June", 0),
    ("\\bjul\\b", "July", 0),
    ("\\baug\\b", "August", 0),
    ("\\bsep\\b", "September", 0),
    ("\\boct\\b", "October", 0),
    ("\\bnov\\b", "November", 0),
    ("\\bdec\\b", "December", 0),
    ("\\bltd\\b", "limited", 0),
    ("\\bmme\\b", "Madame", 0),
    ("\\bvs\\b", "versus", 0),
    ("\\bprof\\b", "Professor", 0),
    ("\\bMrs\\b", "Missus", 0),
    ("\\bMr\\b", "Mister", 0),
    ("\\bDrs\\b", "Doctors", 0),
    ("\\bJr\\b", "junior", 0),
    ("\\bSr\\b", "senior", 0),
    ("\\bSgt\\b", "Sergeant", 0),
    ("\\bCapt\\b", "Captain", 0),
    ("\\bCol\\b", "Colonel", 0),
    ("\\bProf\\b", "Professor", 0),
    ("\\bAve\\b", "Avenue", 0),
    ("\\bRd\\b", "Road", 0),
    ("\\bBlvd\\b", "Boulevard", 0),
    ("\\bLn\\b", "Lane", 0),
    ("\\bLtd\\b", "limited", 0),
    ("\\bMme\\b", "Madame", 0),
    ("\\bVs\\b", "versus", 0),
    ("\\bProf\\b", "Professor", 0),
    ("\\bkg\\b", "kilograms", 0),
    ("\\bmg\\b", "milligrams", 0),
    ("\\bμg\\b", "micrograms", 0),
    ("\\bng\\b", "nanograms", 0),
    ("\\blb\\b", "pounds", 0),
    ("\\bcm\\b", "centimeters", 0),
    ("\\bkhz\\b", "kilohertz", 0),
    ("\\bmph\\b", "miles per hour", 0),
    ("\\bkm/h\\b", "kilometers per hour", 0),
    ("\\bkm\\b", "kilometers", 0),
    ("\\bkph\\b", "kilometers per hour", 0),
    ("\\betc\\b", "etcetera", 0),
    ("\\bhrs\\b", "hours", 0),
    ("(?<![0-9][ \\-\\.])\\b999\\b(?![ \\-\\.][0-9])", "nine nine nine", 0),
    ("(?<![0-9][ \\-\\.])\\b911\\b(?![ \\-\\.][0-9])", "nine one one", 0),
]

UNITS_DICT = [
    ('"', "inches"),
    ("'", "feet"),
    ("km/s", "kilometers per second"),
    ("AU", "units"),
    ("BAR", "bar"),
    ("CM", "centimeters"),
    ("mm", "millimeters"),
    ("FT", "feet"),
    ("G", "grams"),
    ("GAL", "gallons"),
    ("GB", "gigabytes"),
    ("GHZ", "gigahertz"),
    ("HA", "hectares"),
    ("HP", "horsepower"),
    ("HZ", "hertz"),
    ("KM", "kilometers"),
    ("km3", "cubic kilometers"),
    ("KA", "kilo amperes"),
    ("KB", "kilobytes"),
    ("KG", "kilograms"),
    ("KHZ", "kilohertz"),
    ("KM²", "square kilometers"),
    ("KT", "knots"),
    ("KV", "kilo volts"),
    ("M", "meters"),
    ("KM2", "square kilometers"),
    ("Kw", "kilowatts"),
    ("KWH", "kilo watt hours"),
    ("LB", "pounds"),
    ("LBS", "pounds"),
    ("MA", "mega amperes"),
    ("MB", "megabytes"),
    ("KW", "kilowatts"),
    ("MPH", "miles per hour"),
    ("MS", "milliseconds"),
    ("MV", "milli volts"),
    ("kJ", "kilojoules"),
    ("km/h", "kilometers per hour"),
    ("V", "volts"),
    ("M2", "square meters"),
    ("M3", "cubic meters"),
    ("MW", "megawatts"),
    ("M²", "square meters"),
    ("M³", "cubic meters"),
    ("OZ", "ounces"),
    ("MHZ", "megahertz"),
    ("MI", "miles"),
    ("MB/S", "megabytes per second"),
    ("MG", "milligrams"),
    ("ML", "milliliters"),
    ("YD", "yards"),
    ("au", "units"),
    ("bar", "bar"),
    ("cm", "centimeters"),
    ("ft", "feet"),
    ("g", "grams"),
    ("gal", "gallons"),
    ("gb", "gigabytes"),
    ("ghz", "gigahertz"),
    ("ha", "hectares"),
    ("hp", "horsepower"),
    ("hz", "hertz"),
    ("kW", "kilowatts"),
    ("kWh", "kilo watt hours"),
    ("ka", "kilo amperes"),
    ("kb", "kilobytes"),
    ("kg", "kilograms"),
    ("khz", "kilohertz"),
    ("km", "kilometers"),
    ("km2", "square kilometers"),
    ("km²", "square kilometers"),
    ("kt", "knots"),
    ("kv", "kilo volts"),
    ("kw", "kilowatts"),
    ("lb", "pounds"),
    ("lbs", "pounds"),
    ("m", "meters"),
    ("m2", "square meters"),
    ("m3", "cubic meters"),
    ("ma", "mega amperes"),
    ("mb", "megabytes"),
    ("mb/s", "megabytes per second"),
    ("mg", "milligrams"),
    ("mhz", "megahertz"),
    ("mi", "miles"),
    ("ml", "milliliters"),
    ("mL", "milliliters"),
    ("L", "liters"),
    ("cl", "centiliters"),
    ("%", "percent"),
    ("mph", "miles per hour"),
    ("ms", "milliseconds"),
    ("mv", "milli volts"),
    ("mw", "megawatts"),
    ("m²", "square meters"),
    ("m³", "cubic meters"),
    ("oz", "ounces"),
    ("v", "volts"),
    ("yd", "yards"),
    ("µg", "micrograms"),
    ("ΜG", "micrograms"),
    ("sq mi", "square miles"),
    ("kg/m3", "kilograms per cubic meter"),
    ("mg/kg", "milli grams per kilogram"),
    ("min", "minutes"),
    ("hr", "hours"),
    ("hrs", "hours"),
    ("sec", "seconds"),
    ("sq ft", "square feet"),
    ("sq km", "square kilometers"),
    ("Mbps", "megabits per second"),
    ("mbps", "megabits per second"),
    ("Gbps", "gigabits per second"),
    ("gbps", "gigabits per second"),
    ("kbps", "kilobits per second"),
    ("in", "inches"),
    ("°C", "degrees Celsius"),
    ("°F", "degrees Fahrenheit"),
    ("°K", "Kelvin"),
    ("dB", "decibels"),
    ("db", "decibels"),
    ("tsp", "teaspoons"),
    ("tbsp", "tablespoons"),
    ("Tbsp", "tablespoons"),
    ("fl oz", "fluid ounces"),
    ("qt", "quarts"),
    ("kcal", "kilocalories"),
    ("mg/dL", "milligrams per deciliter"),
    ("mg/dl", "milligrams per deciliter"),
    ("mmol/L", "millimoles per liter"),
    ("mmHg", "millimeters of mercury"),
    ("bpm", "beats per minute"),
    ("mcg", "micrograms"),
    ("dL", "deciliters"),
    ("IU", "international units"),
    ("ns", "nanoseconds"),
    ("µs", "microseconds"),
    ("μs", "microseconds"),
    ("mins", "minutes"),
    ("secs", "seconds"),
    ("mo", "months"),
    ("mos", "months"),
    ("yr", "years"),
    ("yrs", "years"),
    ("wk", "weeks"),
    ("wks", "weeks"),
    ("TB", "terabytes"),
    ("mAh", "milliamp hours"),
]

SINGULAR_UNITS = [
    ("kilograms", "kilogram"),
    ("kg", "kilogram"),
    ("pounds", "pound"),
    ("lb", "pound"),
    ("lbs", "pound"),
    ("ounces", "ounce"),
    ("oz", "ounce"),
    ("meters", "meter"),
    ("m", "meter"),
    ("kilometers", "kilometer"),
    ("km", "kilometer"),
    ("miles", "mile"),
    ("mi", "mile"),
    ("liters", "liter"),
    ("l", "liter"),
    ("gallons", "gallon"),
    ("gal", "gallon"),
    ("milliliters", "milliliter"),
    ("ml", "milliliter"),
    ("grams", "gram"),
    ("g", "gram"),
    ("milligrams", "milligram"),
    ("mg", "milligram"),
    ("micrograms", "microgram"),
    ("seconds", "second"),
    ("sec", "second"),
    ("minutes", "minute"),
    ("min", "minute"),
    ("hours", "hour"),
    ("hr", "hour"),
    ("hrs", "hour"),
    ("feet", "foot"),
    ("ft", "foot"),
    ("inches", "inch"),
    ("in", "inch"),
    ("yards", "yard"),
    ("yd", "yard"),
    ("centimeters", "centimeter"),
    ("cm", "centimeter"),
    ("millimeters", "millimeter"),
    ("mm", "millimeter"),
]

UNITS_IRREGULAR = [("feet", "foot"), ("inches", "inch")]

UNITS_NO_PLURAL = ["Celsius", "Fahrenheit", "Kelvin", "celsius", "hertz", "of", "per"]

CTX_WEEKDAYS = [
    ("mon", "Monday"),
    ("tue", "Tuesday"),
    ("tues", "Tuesday"),
    ("wed", "Wednesday"),
    ("weds", "Wednesday"),
    ("thu", "Thursday"),
    ("thur", "Thursday"),
    ("thurs", "Thursday"),
    ("fri", "Friday"),
    ("sat", "Saturday"),
    ("sun", "Sunday"),
]

CTX_FULL_WEEKDAYS = ["friday", "monday", "saturday", "sunday", "thursday", "tuesday", "wednesday"]

CTX_MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
]

CTX_MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

CTX_ORDINALS = [
    "",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
    "twenty first",
    "twenty second",
    "twenty third",
    "twenty fourth",
    "twenty fifth",
    "twenty sixth",
    "twenty seventh",
    "twenty eighth",
    "twenty ninth",
    "thirtieth",
    "thirty first",
]

CTX_DATE_CUES = [
    "after",
    "before",
    "between",
    "by",
    "date",
    "dated",
    "due",
    "effective",
    "expires",
    "expiry",
    "fri",
    "friday",
    "from",
    "mon",
    "monday",
    "on",
    "sat",
    "saturday",
    "since",
    "starting",
    "starts",
    "sun",
    "sunday",
    "through",
    "thru",
    "thu",
    "thur",
    "thurs",
    "thursday",
    "til",
    "till",
    "tue",
    "tues",
    "tuesday",
    "until",
    "wed",
    "wednesday",
    "weds",
]

CTX_RATIO_CUES = [
    "a",
    "an",
    "gave",
    "get",
    "gets",
    "give",
    "gives",
    "got",
    "grade",
    "graded",
    "mark",
    "marks",
    "odds",
    "rate",
    "rated",
    "rating",
    "ratio",
    "score",
    "scored",
    "scores",
]

CTX_ALWAYS = [
    ("appt", "appointment"),
    ("appts", "appointments"),
    ("approx", "approximately"),
    ("incl", "including"),
    ("excl", "excluding"),
    ("dept", "department"),
    ("depts", "departments"),
    ("govt", "government"),
    ("mgmt", "management"),
    ("mgr", "manager"),
    ("asst", "assistant"),
    ("avg", "average"),
    ("misc", "miscellaneous"),
    ("qty", "quantity"),
    ("pkg", "package"),
    ("bldg", "building"),
    ("hwy", "highway"),
    ("pkwy", "parkway"),
]

CTX_KEYS = [
    ("ctrl", "control"),
    ("control", "control"),
    ("shift", "shift"),
    ("alt", "alt"),
    ("option", "option"),
    ("opt", "option"),
    ("cmd", "command"),
    ("command", "command"),
    ("win", "windows"),
    ("windows", "windows"),
    ("fn", "function"),
    ("super", "super"),
    ("meta", "meta"),
    ("esc", "escape"),
    ("del", "delete"),
    ("ins", "insert"),
    ("pgup", "page up"),
    ("pgdn", "page down"),
    ("⌘", "command"),
    ("⌥", "option"),
    ("⇧", "shift"),
    ("⌃", "control"),
]

WF_DOLLARS = [
    ("US", "U S"),
    ("A", "Australian"),
    ("AU", "Australian"),
    ("C", "Canadian"),
    ("CA", "Canadian"),
    ("HK", "Hong Kong"),
    ("NZ", "New Zealand"),
    ("S", "Singapore"),
]

WF_SHORT_UNIT = [
    ("k", "thousand"),
    ("m", "million"),
    ("b", "billion"),
    ("bn", "billion"),
    ("tn", "trillion"),
    ("mn", "million"),
]

WF_EXT_WORDS = [
    ("zip", "zip"),
    ("log", "log"),
    ("conf", "conf"),
    ("doc", "doc"),
    ("json", "jason"),
    ("gif", "gif"),
    ("app", "app"),
    ("dev", "dev"),
]

WF_TEENS = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]

WF_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

# --- pattern constants (regex strings verbatim from upstream) ---
kUnitsPattern = (
    "([0-9\\.\\,]*[0-9]+)[ ]*(mmol/L|sq mi|kg/m3|mg/kg|sq ft|sq km|fl oz|mg/dL|mg/dl|km/s|k"
    "m/h|MB/S|mb/s|Mbps|mbps|Gbps|gbps|kbps|tbsp|Tbsp|kcal|mmHg|mins|secs|BAR|GAL|GHZ|km3"
    "|KHZ|KM²|KM2|KWH|LBS|MPH|MHZ|bar|gal|ghz|kWh|khz|km2|km²|lbs|mhz|mph|min|hrs|sec|tsp"
    "|bpm|mcg|mos|yrs|wks|mAh|AU|CM|mm|FT|GB|HA|HP|HZ|KM|KA|KB|KG|KT|KV|Kw|LB|MA|MB|KW|MS"
    "|MV|kJ|M2|M3|MW|M²|M³|OZ|MI|MG|ML|YD|au|cm|ft|gb|ha|hp|hz|kW|ka|kb|kg|km|kt|kv|kw|lb"
    "|m2|m3|ma|mb|mg|mi|ml|mL|cl|ms|mv|mw|m²|m³|oz|yd|µg|ΜG|hr|in|°C|°F|°K|dB|db|qt|dL|IU"
    "|ns|µs|μs|mo|yr|wk|TB|\"|'|G|M|V|g|m|L|%|v)(\\.(?!\\d)|\\b|,|$)"
)
kCtxStreetTypes = (
    "(?:Ave|Avenue|St|Street|Rd|Road|Dr|Drive|Blvd|Boulevard|Ln|Lane|Way|Pl|Place|Ct|Cour"
    "t|Pkwy|Parkway|Hwy|Highway|Ter|Terrace|Cir|Circle|Sq|Square|Trl|Trail|Plz|Plaza)\\b\\."
    "?"
)
kCtxModifier = "(?:ctrl|control|shift|alt|option|opt|cmd|command|win|fn|super|meta|⌘|⌥|⇧|⌃)"
kCodeRe = (
    (
        "(?<![\\w-])(?<!\\d[.,])(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\\d)[A-Z0-9]+(?:-[A-Z0-9]+)*(?!["
        "\\w-])(?![.,]\\d)"
    ),
    "0",
)
kNumSuffixRe = ("\\d+(?:[A-Z]{1,3})?", "0")
kDimensionRe = ("\\d+X\\d+", "0")
kCodeYearRe = ("(?:19|20)\\d\\d", "0")
kFyRe = ("\\bFY(\\d{4})\\b", "0")
kZipRe = ("\\bZIP\\s+(\\d{4,9})\\b", "0")
kRatioRe = ("(?<!\\d)([0-9]+):([0-9]+)(?!\\d)", "0")
kAbbrevYearRe = ("(?<![a-zA-Z0-9])'(\\d{2})(?!\\d|s\\b)", "0")
kDecimalSecondsRe = ("\\b(\\d+\\.\\d+)\\s?s\\b", "0")
kIpv4Re = ("\\b(\\d{1,3})\\.(\\d{1,3})\\.(\\d{1,3})\\.(\\d{1,3})\\b", "0")
kMathOpRe = ("\\s*([\\+\\-\\/=])\\s*(?=\\d)", "0")
kRomanRe = ("(?<!\\S)([MDCLXVI]{2,})(?=[\\s.,!?;:()\\[\\]]|$)", "0")
kTimeRangeRe = (
    (
        "(?<![\\d:.])(\\d{1,2})(?::(\\d{2}))?(?:\\s*(A\\.M\\.|P\\.M\\.|am|pm|a\\.m\\.|p\\.m\\.|AM|PM))?\\s"
        "*(?:[-–—]|\\bto\\b)\\s*(\\d{1,2})(?::(\\d{2}))?(?:\\s*(A\\.M\\.|P\\.M\\.|am|pm|a\\.m\\.|p\\.m\\.|A"
        "M|PM))?(?![\\d:])"
    ),
    "0",
)
kMonthDayRangeRe = (
    (
        "\\b(?P<month>(?:January|February|March|April|May|June|July|August|September|October|N"
        "ovember|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec))\\.? (?P<d1>\\d{1,2"
        "})(?:st|nd|rd|th)?\\s*[-–—]\\s*(?P<d2>\\d{1,2})(?:st|nd|rd|th)?\\b(?!\\s*(?:am|pm|AM|PM)"
        "\\b|:|[-/.]\\d)"
    ),
    "0",
)
kMonthToMonthRe = (
    (
        "\\b((?:January|February|March|April|May|June|July|August|September|October|November|D"
        "ecember|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\\.? \\d{1,2}(?:st|nd|rd|th)?"
        ")\\s*[-–—]\\s*((?:January|February|March|April|May|June|July|August|September|October|"
        "November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\\.? \\d{1,2})\\b"
    ),
    "0",
)
# --- PatternSpec (regex, flags) ---
kFeetInchesSymRe = ("(\\d+)'(\\d+)\\\"", "0")
kFeetInchesWordRe = ("(\\d+)\\s+ft\\s+(\\d+)\\s+in\\b", "0")
kFractionUnitRe = (
    (
        "((?:one|two|three|four|five|six|seven|eight|nine|ten) (?:half|third|quarter|fifth|si"
        "xth|eighth|thirds|quarters|fifths|eighths))\\s+([a-zA-Z/]+)"
    ),
    "0",
)
kCtxComboRe = (
    (
        "(?<![\\w+])((?:(?:ctrl|control|shift|alt|option|opt|cmd|command|win|fn|super|meta|⌘|⌥"
        "|⇧|⌃)\\s*\\+\\s*)+)([a-z0-9]+|[⌘⌥⇧⌃])(?![\\w+])"
    ),
    "py::kIgnoreCase",
)
kCtxGlyphComboRe = ("([⌘⌥⇧⌃]+)([A-Za-z0-9])\\b", "0")
kCtxIdRe = (
    (
        "\\b(?P<trig>ending in|ends in|ending with|last (?:four|4)(?: digits)?|(?:pass|access|"
        "verification|security|confirmation|promo|area|zip|postal) ?code|code|pin|otp|zip|ext"
        "\\.?|extension|order|account|acct\\.?|ticket|confirmation|reference|ref\\.?|invoice|pol"
        "icy|claim|case|tracking|member|membership|routing|serial|booking|reservation|transac"
        "tion|customer|patient|employee|student|id)(?=[\\s:#])(?P<link>(?:\\s+(?:number|no\\.|nu"
        "m\\.|id|is|was|code)|\\s*[:#])*)\\s*(?P<num>\\d+(?:[- ]\\d{2,})*)(?![\\d.,]\\d|\\w)"
    ),
    "py::kIgnoreCase",
)
kCtxStrongRe = (
    (
        "(?:ending in|ends in|ending with|last (?:four|4)(?: digits)?|(?:pass|access|verifica"
        "tion|security|confirmation|promo|area|zip|postal) ?code|code|pin|otp|zip|ext\\.?|exte"
        "nsion)$"
    ),
    "py::kIgnoreCase",
)
kWfScoreCueRe = (
    (
        "\\b(?:score[ds]?|scoring|won|win|wins|winning|lost|lose|loses|losing|beat|beats|beate"
        "n|defeat(?:ed|s)?|draw|drew|drawn|tied?|led|leads?|leading|trail(?:ed|ing|s)?|victor"
        "y|goals?|match|half-?time|sets?|season|series|record|went|votes?|voted|ruled|ruling)"
        "\\b"
    ),
    "py::kIgnoreCase",
)
kWfShortRangeRe = (
    "(?<![\\w.,:/$£€#-])([0-9])[-–]([0-9])(?=[ap]m\\b|[^\\w:/–-]|$)(?![.,][0-9])",
    "0",
)
kWfCountedRe = (
    (
        "\\s?(?:(?:working|business|more|extra)\\s)?(?:seconds?|secs?|minutes?|mins?|hours?|hrs"
        "?|days?|nights?|weeks?|months?|years?|times|people|players|percent|%|[ap]\\.?m\\b|mm|c"
        "m|km|kg|miles)(?!\\w)"
    ),
    "py::kIgnoreCase",
)
kWfNotRangeAfterRe = (
    "\\s*=|\\s(?:punch|combo|finish|defen[cs]e|formation|zone|ratio|split|mix)\\b",
    "py::kIgnoreCase",
)
kWfNotRangeBeforeRe = (
    "\\b(?:what is|what's|calculate|compute|solve|ratio(?: of)?)\\s*$",
    "py::kIgnoreCase",
)
kWfHoursBeforeRe = (
    (
        "\\b(?:open|opens|hours|from|between|work|works|working|shift|available|daily|weekdays"
        "|(?:mon|tues|wednes|thurs|fri|satur|sun)days?)[\\s:,]*$"
    ),
    "py::kIgnoreCase",
)
kWfHoursAfterRe = (
    (
        "\\s*,?\\s*(?:job|shift|daily|weekdays|every day|(?:mon|tues|wednes|thurs|fri|satur|sun"
        ")days?)\\b"
    ),
    "py::kIgnoreCase",
)
kWfYearRangeRe = (
    (
        "(?<![\\w.,:/$£€#-])((?:1[5-9]|20)[0-9]{2})\\s?[-–]\\s?((?:1[5-9]|20)[0-9]{2})(?![\\w/-]|"
        "[.,][0-9])"
    ),
    "0",
)
kWfIdBeforeRe = (
    (
        "\\b(?:order|ticket|reference|ref|case|claim|invoice|code|number|no|id|pin|phone|call|"
        "tel|fax|text|payment|account|policy|booking|serial|model|room|ssn|extension|ext)[\\s."
        ":#]*(?:(?:is|number|no|id)[\\s.:#]*)?$"
    ),
    "py::kIgnoreCase",
)
kWfMonthBeforeRe = (
    (
        "\\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|se"
        "pt?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\\.?\\s*$"
    ),
    "py::kIgnoreCase",
)
kWfDayRangeRe = (
    (
        "(?<![\\w.,:/$£€#–-])(0?[1-9]|[12][0-9]|3[01])\\s?[-–]\\s?(0?[1-9]|[12][0-9]|3[01])\\s(?="
        "(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept"
        "?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\\b)"
    ),
    "0",
)
kWfBetweenRe = (
    (
        "\\b([Bb]etween\\s[0-9]{1,4}(?:[:.][0-9]{2})?(?:\\s?(?:am|pm|AM|PM|a\\.m\\.|p\\.m\\.|A\\.M\\.|"
        "P\\.M\\.))?)\\s?[-–]\\s?(?=[0-9]{1,4}(?:[:.][0-9]{2})?(?![0-9]|[-–/:.,][0-9])(?!\\S*\\s(?:"
        "\\S+\\s)?and\\b))"
    ),
    "0",
)
kWfDottedTimeRe = (
    (
        "(?<![\\w.,:$£€-])(1[0-2]|0?[1-9])\\.([0-5][0-9])(?=\\s?(?:am|pm|AM|PM|a\\.m\\.|p\\.m\\.|A\\."
        "M\\.|P\\.M\\.)(?!\\w))"
    ),
    "0",
)
kWfNotClockRe = (
    "\\b(?:timer|countdown|stopwatch|video|clip|track|song|episode|timestamp|mark)\\b",
    "py::kIgnoreCase",
)
kWfAfterMidnightRe = (
    (
        "(?<![\\w:.,–—-])(?<!to )(?<![-–—] )00:(0[1-9]|[1-5][0-9])(?![\\w:]|\\s?(?:am|pm|AM|PM|a"
        "\\.m\\.|p\\.m\\.|A\\.M\\.|P\\.M\\.)|\\s*(?:[-–—]|to\\b|left\\b|remaining\\b|seconds\\b))"
    ),
    "0",
)
kWfDottedWindowRe = (
    (
        "(?<![\\w.,:$£€-])(1[0-2]|0?[1-9])\\.([0-5][05])(\\s(?:to|until|till|and)\\s|\\s?[-–]\\s?)("
        "1[0-2]|0?[1-9])\\.([0-5][05])(?=\\s*(?:$|[.!?;,)](?![0-9])|(?:on|today|tonight|tomorro"
        "w|daily|every|each|and)\\b))"
    ),
    "0",
)
kWfWindowCueRe = (
    (
        "\\b(?:window|slot|open|opens|opening|closed|hours|shift|meeting|appointment|lesson|cl"
        "ass|session|lunch|breakfast|dinner|delivery|visit|visiting|booked|doors)\\b"
    ),
    "py::kIgnoreCase",
)
kWfExpiryRe = (
    (
        "\\b((?:expir(?:es|y|ing|ation)|exp\\.?|valid\\s(?:thru|through|until|till|to))(?:\\s(?:d"
        "ate|on|in|is))*[\\s:]*)(0[1-9]|1[0-2])/([2-9][0-9])(?![\\w/]|[.,][0-9])"
    ),
    "py::kIgnoreCase",
)
kWfCardRe = ("\\b(?:card|visa|mastercard|amex|debit|credit)\\b", "py::kIgnoreCase")
kWfHoursMinutesRe = (
    (
        "(?<![\\w.,:$£€-])([0-9]|1[0-2])\\s?h\\s?(?:([0-5]?[0-9])\\s?(?:m|mins?)|([0-5][0-9]))(?!"
        "[\\w:]|[.,][0-9])"
    ),
    "0",
)
kWfHoursOnlyRe = (
    (
        "(?<![\\w.,:$£€-])([0-9]{1,2})h(?![\\w-])(\\s(?:shift|delivery|service|clock|format|day|"
        "period|window|support|race|flight|drive|battery)\\b)?"
    ),
    "0",
)
kWfDurationRe = (
    (
        "\\b((?:(?:race|finish(?:ing)?|winning|record|total|running|elapsed|best|marathon|lap|"
        "playing)\\stime|duration|runtime|took|takes|taking|lasted|lasts|record|finished in|cl"
        "ocked)\\b(?:(?!\\b(?:at|on|from|by|until|before|after)\\b)[^0-9.,;:!?]){0,20})([0-9]{1,"
        "2}):([0-5][0-9]):([0-5][0-9])(?![\\w:])"
    ),
    "py::kIgnoreCase",
)
kWfClockRe = (
    (
        "(?<![\\w:.,/$£€-])([01]?[0-9]|2[0-3]):([0-5][0-9])(?![\\w:]|\\s?(?:am|pm|AM|PM|a\\.m\\.|p"
        "\\.m\\.|A\\.M\\.|P\\.M\\.)(?!\\w))"
    ),
    "0",
)
kWfClockDashRe = (
    (
        "(?<![\\w:.,/$£€-])((?:[01]?[0-9]|2[0-3]):[0-5][0-9])\\s?[-–—]\\s?(?=(?:[01]?[0-9]|2[0-3"
        "]):[0-5][0-9](?![\\w:]))"
    ),
    "0",
)
kWfLengthAfterRe = ("\\s(?:long|minutes?|mins?|left|remaining)\\b", "0")
kWfLabelHashRe = (
    (
        "\\b(ticket|order|table|room|item|case|locker|gate|track|issue|question|bug|invoice|mo"
        "del|caller|request|seat|platform|apartment|flat|unit|bus|bay|dock|lane|booth|claim|b"
        "ooking|reference|account|lot|batch|chapter|episode|section|step|page|task|job)\\s#(?="
        "[0-9A-Z])"
    ),
    "py::kIgnoreCase",
)
kWfVRe = ("(?<![\\w.-])[vV](?=[0-9]+(?:\\.[0-9]+)+(?![\\w.]*[A-Za-z]))", "0")
kWfVersionRe = (
    (
        "\\b((?:versions?|firmware|kernel|python|ios|ipados|macos|watchos|android|ubuntu|(?:re"
        "lease|build|driver)(?=\\s+v?[0-9]+\\.[0-9]+\\.))(?:\\s+(?:version|is|number))*\\s+v?)([0-"
        "9]{1,4}(?:\\.[0-9]{1,4})+)(-[0-9]+)?(?![\\w%]|\\.[0-9])"
    ),
    "py::kIgnoreCase",
)
kWfBigRe = ("([$£€¥₹][0-9][0-9.,]*)\\s?(bn|Bn|BN|tn|mn|Mn)(?!\\w)", "0")
kWfBareBnRe = ("(?<=[0-9])\\s?bn(?!\\w)", "0")
kWfDollarRe = (
    (
        "(?<![\\w$])(US|AU|CA|HK|NZ|A|C|S)\\$\\s?([0-9][0-9,]*)(?:\\.([0-9]+))?(?![0-9])(?:[\\s-]?"
        "(thousand|million|billion|trillion|bn|tn|mn|k|K|m|M|b|B)(?!\\w))?"
    ),
    "0",
)
kWfCentRe = (
    "(?<![\\w.,$£€])([0-9]+(?:\\.[0-9]+)?)\\s?¢(\\s(?:store|shop|stamp|coin|piece)\\b)?",
    "0",
)
kWfOneDecimalRe = (
    (
        "([$£€][0-9][0-9,]*\\.[0-9])(?![0-9]|\\.[0-9]|[\\s-]*(?:k|mil|m|bil|b|thousand|million|b"
        "illion|trillion)\\b)"
    ),
    "py::kIgnoreCase",
)
kWfSharedBigRe = (
    (
        "([$£€])([0-9]{1,3}(?:\\.[0-9]+)?)(\\s(?:to|and|or)\\s|\\s?[-–]\\s?)(?:\\1)?([0-9]{1,3}(?:"
        "\\.[0-9]+)?)(?=\\s(?:million|billion|trillion)\\b)"
    ),
    "0",
)
kWfScaleRe = ("(?<![\\w.,:])([0-9]{1,3}):([0-9]{1,3}(?:,[0-9]{3})+)(?![\\w:])", "0")
kWfMetersRe = (
    (
        "(?<![\\w.,$£€¥₹])([0-9]{1,3}(?:,[0-9]{3})+)\\s?m(?![\\w/²³]|\\.\\w|\\s?[/²³])(\\s(?:race|ru"
        "n|final|sprint|event|relay|swim|mark|peak)\\b)?"
    ),
    "0",
)
kWfVolumeRe = ("\\b([Vv])ol\\.(?=\\s?[0-9IVX])", "0")
kWfEstablishedRe = ("\\b([Ee])st\\.?(?=\\s(?:in\\s)?(?:1[5-9]|20)[0-9]{2}(?![0-9]))", "0")
kWfEstimatedRe = ("\\b([Ee])st\\.(?=\\s[a-z])", "0")
kWfPoRe = ("\\bPO\\s?(#?)\\s?([0-9]{3,}(?:[ -][0-9]{2,})*)(?![\\w-]|[.,][0-9])", "0")
kWfCodeCueRe = ("\\b(?:code|coupon|voucher|promo|discount)s?\\b", "py::kIgnoreCase")
kWfWordCodeRe = ("(?<![\\w-])([A-Z]{4,})-([0-9]{1,4})(?![\\w-])", "0")
kWfNotWordRe = ("^[^AEIOUY]+$|^[AEIOUY]+$|[^AEIOUY]{4}|^COVID$", "0")
kWfFileRe = (
    (
        "(?<=[A-Za-z0-9_)])\\.(png|jpe?g|gif|svg|pdf|docx?|xlsx?|pptx?|csv|txt|zip|exe|dmg|apk"
        "|json|xml|ya?ml|html?|css|js|py|sh|log|conf|cfg|ini|mp[34]|wav|mov|ai|ly|app|dev)(?!"
        "[\\w@-]|\\.\\w)"
    ),
    "0",
)
