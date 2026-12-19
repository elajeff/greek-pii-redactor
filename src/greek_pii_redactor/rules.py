"""Finds ΑΦΜ, ΑΜΚΑ, IBAN, phone numbers and emails with regexes; the first three need a valid
check digit. Also holds the Span type every detector returns and the fixes to name spans: widening
them to whole words and merging the ones that overlap."""

import re
import string
import unicodedata
from collections.abc import Iterator
from datetime import date
from typing import NamedTuple

AFM_DIGITS = 9
AMKA_DIGITS = 11
AFM_MODULUS = 11
IBAN_LENGTH = 27  # ISO 13616 length for Greece
IBAN_MODULUS = 97
LUHN_MODULUS = 10
# Fullwidth Ａ-Ｚ and ａ-ｚ are A-Z and a-z this far up (Ａ is U+FF21).
FULLWIDTH_OFFSET = 0xFEE0
FULLWIDTH_TO_ASCII = str.maketrans(
    {chr(ord(letter) + FULLWIDTH_OFFSET): letter for letter in string.ascii_letters}
)


class Span(NamedTuple):
    start: int
    end: int
    kind: str


def merge_names(names: list[Span]) -> list[Span]:
    """Overlapping name spans become one PERSON span."""
    merged: list[Span] = []
    for name in sorted(names):
        if merged and name.start < merged[-1].end:
            merged[-1] = Span(merged[-1].start, max(merged[-1].end, name.end), "PERSON")
        else:
            merged.append(name)
    return merged


def whole_words(text: str, spans: list[Span]) -> list[Span]:
    """Name spans that start or end inside a word are widened to the word's letters, then
    merged."""
    widened: list[Span] = []
    for start, end, kind in spans:
        while start > 0 and text[start - 1].isalpha() and text[start].isalpha():
            start -= 1
        while end < len(text) and text[end].isalpha() and text[end - 1].isalpha():
            end += 1
        widened.append(Span(start, end, kind))
    return merge_names(widened)


# A space or hyphen may split a ΑΦΜ or ΑΜΚΑ into groups, and an IBAN may have one between its
# groups; find_ids removes them before the check. Not a dot: amounts are written with dots, and
# 425.679.554 € passes the ΑΦΜ check.
ID_SEPARATOR = "[ -]"
# Shorter groups are dates, times and lists of small numbers: «12-01-2024 9» passes the ΑΦΜ check
# and «12-01-2024 118» the ΑΜΚΑ check.
MIN_ID_GROUP = 3
# Every ΑΦΜ, ΑΜΚΑ and phone starts and ends here. Digits joined to more digits by a dot or comma
# are one number, a decimal or an amount, as in 37.2101234567 and 123456783,50 €, so no digit may
# touch one of these IDs on either side, directly or across a dot or comma. A list needs a space
# after the comma: 2101234567,6912345678 reads as one number.
NUMBER_START = r"(?<!\d)(?<!\d[.,])"
NUMBER_END = r"(?![.,]?\d)"


def digits_pattern(count: int) -> re.Pattern:
    """count digits, run together or with separators. A digit right next to the number or across
    a dot or comma always counts as part of it. With separators, so does a digit one separator
    away, so «1 234 567 890» gives no ΑΦΜ. Run together, a space ends the number, so
    «123456783 094014298» is two ΑΦΜ."""
    return re.compile(
        rf"{NUMBER_START}(?:\d{{{count}}}"
        rf"|(?<!\d{ID_SEPARATOR})\d(?:{ID_SEPARATOR}?\d){{{count - 1}}}(?!{ID_SEPARATOR}?\d))"
        rf"{NUMBER_END}"
    )


AFM_PATTERN = digits_pattern(AFM_DIGITS)
AMKA_PATTERN = digits_pattern(AMKA_DIGITS)
# Lowercase spelled out: re.IGNORECASE would also match the Kelvin sign, which iban_is_valid
# can't read.
IBAN_PATTERN = re.compile(
    r"(?<![0-9A-Za-z])[Gg][Rr]\d{2}(?:[ -]?[0-9A-Za-z]{4}){5}[ -]?[0-9A-Za-z]{3}(?![0-9A-Za-z])"
)
# @ may be written [at] or (at), any case, with or without a space on each side. A Greek
# public-sector page writes x[at]eg.gov.gr. The local part gives nothing back (++): no form of @
# starts with one of its characters, and backtracking over a long run of them is slow.
EMAIL_AT = r"@| ?(?:\[[Aa][Tt]\]|\([Aa][Tt]\)) ?"
EMAIL_PATTERN = re.compile(rf"[\w.+-]++(?:{EMAIL_AT})[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{{2,}}")
# The local part always reads to the end of its run of local-part characters, so a start later in
# the run matches only if the run's first character does.
EMAIL_FROM_RUN_START = re.compile(rf"(?<![\w.+-]){EMAIL_PATTERN.pattern}")
# The geographic codes of the EETT numbering plan, as sent to the ITU in September 2021: 21 for
# Athens, three digits for six cities and four for the rest. People write them with the next digit,
# as in 210 or 2310.
AREA_CODES = """
    21 231 241 251 261 271 281
    2221 2222 2223 2224 2226 2227 2228 2229 2231 2232 2233 2234 2235 2236 2237 2238 2241 2242 2243
    2244 2245 2246 2247 2251 2252 2253 2254 2261 2262 2263 2264 2265 2266 2267 2268 2271 2272 2273
    2274 2275 2281 2282 2283 2284 2285 2286 2287 2288 2289 2291 2292 2293 2294 2295 2296 2297 2298
    2299
    2321 2322 2323 2324 2325 2327 2331 2332 2333 2341 2343 2351 2352 2353 2371 2372 2373 2374 2375
    2376 2377 2381 2382 2384 2385 2386 2391 2392 2393 2394 2395 2396 2397 2399
    2421 2422 2423 2424 2425 2426 2427 2428 2431 2432 2433 2434 2441 2443 2444 2445 2461 2462 2463
    2464 2465 2467 2468 2491 2492 2493 2494 2495
    2521 2522 2523 2524 2531 2532 2533 2534 2535 2541 2542 2544 2551 2552 2553 2554 2555 2556 2591
    2592 2593 2594
    2621 2622 2623 2624 2625 2626 2631 2632 2634 2635 2641 2642 2643 2644 2645 2646 2647 2651 2653
    2654 2655 2656 2657 2658 2659 2661 2662 2663 2664 2665 2666 2671 2674 2681 2682 2683 2684 2685
    2691 2692 2693 2694 2695 2696
    2721 2722 2723 2724 2725 2731 2732 2733 2734 2735 2736 2741 2742 2743 2744 2746 2747 2751 2752
    2753 2754 2755 2757 2761 2763 2765 2791 2792 2795 2796 2797
    2821 2822 2823 2824 2825 2831 2832 2833 2834 2841 2842 2843 2844 2891 2892 2893 2894 2895 2897
"""
# A phone has 10 digits and starts with 69 (mobile) or an area code (landline), however it is
# grouped, so the dot in 224.101.2345 may fall inside the code. The codes are part of the pattern,
# not a check after it: in 2420 210 123 4567 a check would reject 2420 210 123 and the real phone
# would be skipped with it. The 6 and 9 may be apart only when all ten digits are, as in
# 6 9 3 4 5 8 3 0 5 9: the ages 6-9 10-12 13-15 have ten digits too.
PHONE_PREFIX = "|".join(
    [r"69|6[ -]9(?:[ -]\d){8}", *("[ .-]?".join(code) for code in AREA_CODES.split())]
)
# A space or hyphen may sit between any two digits after the 69 or the 2. The country code may be
# in brackets, (+30), and so may an area code with its next digit: (21x) 1234567, (2x1x) 123456 or
# (2xxxx) 12345. Neither (252) 7247385 nor (2101) 234567 closes the bracket in the right place.
# Dots only in 3.3.4 or 4.3.3 groups, 694.123.4567 or 2310.688.111: with dots anywhere, amounts
# like 2.310.678.901, decimals like 2310.688111 and dates with a time like 21.10.12.10.50 match.
PHONE_PATTERN = re.compile(
    rf"{NUMBER_START}(?:(?:\+30|0030|\((?:\+30|0030)\))[ -]?)?(?=\(?(?:{PHONE_PREFIX}))"
    r"(?:\d(?:[ -]?\d){9}"
    r"|\((?:21\d\)(?:[ -]?\d){7}|2[3-8]1\d\)(?:[ -]?\d){6}|2[2-8][2-9]\d{2}\)(?:[ -]?\d){5})"
    rf"|\d{{3}}\.\d{{3}}\.\d{{4}}|\d{{4}}\.\d{{3}}\.\d{{3}}){NUMBER_END}"
)


def find_emails(text: str) -> Iterator[re.Match]:
    """The matches of EMAIL_PATTERN.finditer(text), in time linear in the text. finditer tries
    every start inside a run of local-part characters and reads to the end of the run each time.
    A match starts inside a run only where the one before it ended (a@b.gr-c@d.gr), so that start
    is tried on its own."""
    position = 0
    while match := EMAIL_PATTERN.match(text, position) or EMAIL_FROM_RUN_START.search(
        text, position
    ):
        yield match
        position = match.end()


# Listed in the order that wins when two matches overlap.
FINDERS = [
    ("IBAN", IBAN_PATTERN.finditer),
    ("EMAIL", find_emails),
    ("AMKA", AMKA_PATTERN.finditer),
    ("AFM", AFM_PATTERN.finditer),
    ("PHONE", PHONE_PATTERN.finditer),
]


def afm_is_valid(digits: str) -> bool:
    weighted_sum = sum(int(d) * 2 ** (AFM_DIGITS - 1 - i) for i, d in enumerate(digits[:-1]))
    return int(digits[-1]) == weighted_sum % AFM_MODULUS % 10


def luhn_is_valid(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        digit = int(char)
        if position % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % LUHN_MODULUS == 0


def amka_is_valid(digits: str) -> bool:
    day, month, year = int(digits[0:2]), int(digits[2:4]), int(digits[4:6])
    # The century is not stored, so the date only has to exist in one of them.
    for century in (1900, 2000):
        try:
            date(century + year, month, day)
        except ValueError:
            continue
        return luhn_is_valid(digits)
    return False


def iban_is_valid(iban: str) -> bool:
    if len(iban) != IBAN_LENGTH:
        return False
    rearranged = iban[4:] + iban[:4]
    as_digits = "".join(str(int(char, 36)) for char in rearranged)
    return int(as_digits) % IBAN_MODULUS == 1


VALIDATORS = {"AFM": afm_is_valid, "AMKA": amka_is_valid, "IBAN": iban_is_valid}


def to_ascii(text: str) -> str:
    """Digits of any script as 0-9 and fullwidth Latin letters as ASCII, one character for one."""
    ascii_text = re.sub(r"\d", lambda digit: str(unicodedata.digit(digit.group())), text)
    return ascii_text.translate(FULLWIDTH_TO_ASCII)


def find_ids(text: str) -> list[Span]:
    accepted: list[Span] = []
    # The patterns match ASCII digits and letters; a 1-to-1 swap keeps spans on the original
    # text.
    ascii_text = to_ascii(text)
    # One flag per character, so checking a match costs its length, not the number of IDs found.
    claimed = bytearray(len(ascii_text))
    for kind, find in FINDERS:
        for match in find(ascii_text):
            span = Span(match.start(), match.end(), kind)
            if 1 in claimed[span.start : span.end]:
                continue
            groups = re.split(ID_SEPARATOR, match.group())
            if kind in ("AFM", "AMKA") and min(len(group) for group in groups) < MIN_ID_GROUP:
                continue
            compact = "".join(groups)
            valid = kind not in VALIDATORS or VALIDATORS[kind](compact)
            # A mistyped IBAN still claims its text, or its digit groups would match as phones.
            if valid or kind == "IBAN":
                claimed[span.start : span.end] = b"\x01" * (span.end - span.start)
            if valid:
                accepted.append(span)
    return sorted(accepted)
