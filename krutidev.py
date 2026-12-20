"""Kruti Dev 010 / Vivek legacy ASCII-mapped Hindi font to Unicode Devanagari converter."""

import re

LEGACY_HINDI_FONT_KEYWORDS = ("kruti", "vivek", "devlys")

# Standard Kruti Dev 010 -> Unicode Devanagari mapping (ordered longest-first where needed)
_KRUTI_PAIRS: list[tuple[str, str]] = [
    ("ñ", "ज्ञ्"),
    ("Q+Z", "र्ज़"),
    ("sas", "ो"),
    ("sa", "े"),
    ("aa", "ा"),
    ("a", "ं"),
    ("A", "।"),
    ("B", "ठ"),
    ("C", "ब"),
    ("D", "क"),
    ("E", "म"),
    ("F", "थ्"),
    ("G", "ळ"),
    ("H", "भ्"),
    ("I", "प्"),
    ("J", "श्र"),
    ("K", "ज्ञ"),
    ("L", "स्"),
    ("M", "ड"),
    ("N", "द"),
    ("O", "व"),
    ("P", "च"),
    ("Q", "फ"),
    ("R", "त्"),
    ("S", "ए"),
    ("T", "ज्"),
    ("U", "न्"),
    ("V", "ट"),
    ("W", "ॅ"),
    ("X", "ग्"),
    ("Y", "ल्"),
    ("Z", "र्"),
    ("b", "इ"),
    ("c", "ब"),
    ("d", "क"),
    ("e", "म"),
    ("g", "ह"),
    ("h", "ी"),
    ("i", "प"),
    ("j", "र"),
    ("k", "ा"),
    ("l", "स"),
    ("m", "उ"),
    ("n", "द"),
    ("o", "व"),
    ("p", "च"),
    ("q", "ु"),
    ("r", "त"),
    ("s", "े"),
    ("t", "ज"),
    ("u", "न"),
    ("v", "अ"),
    ("w", "ू"),
    ("x", "ग"),
    ("y", "ल"),
    ("z", "र्"),
    ("¡", "ँ"),
    ("¢", "कॉ"),
    ("£", "र्"),
    ("¤", "्र"),
    ("¥", "य"),
    ("¦", "ऽ"),
    ("§", "।"),
    ("¨", "्"),
    ("©", "र्"),
    ("ª", "्र"),
    ("«", "्र"),
    ("¬", "ङ्"),
    ("®", "्र"),
    ("°", "ँ"),
    ("±", "ष्"),
    ("²", "ू"),
    ("³", "ु"),
    ("´", "्र"),
    ("µ", "म्"),
    ("¶", "फ्"),
    ("·", "़"),
    ("¸", ","),
    ("¹", "ः"),
    ("º", "्"),
    ("»", "्"),
    ("¼", "("),
    ("½", ")"),
    ("¾", "="),
    ("¿", "?"),
    ("À", "र्"),
    ("Á", "्य"),
    ("Â", "्र"),
    ("Ã", "्न"),
    ("Ä", "ह्"),
    ("Å", "ह्न"),
    ("Æ", "ह्म"),
    ("Ç", "ह्य"),
    ("È", "ह्ल"),
    ("É", "ह्व"),
    ("Ê", "द्य"),
    ("Ë", "द्व"),
    ("Ì", "द्ध"),
    ("Í", "ट्ठ"),
    ("Î", "ड्ड"),
    ("Ï", "ढ्ढ"),
    ("Ð", "क्त"),
    ("Ñ", "क्र"),
    ("Ò", "ट्र"),
    ("Ó", "ड्र"),
    ("Ô", "ढ्र"),
    ("Õ", "छ्र"),
    ("Ö", "प्र"),
    ("×", "फ्र"),
    ("Ø", "ब्र"),
    ("Ù", "भ्र"),
    ("Ú", "म्र"),
    ("Û", "श्र"),
    ("Ü", "स्त्र"),
    ("Ý", "त्र"),
    ("Þ", "क्ष"),
    ("ß", "श्"),
    ("à", "हृ"),
    ("á", "ृ"),
    ("â", "ँ"),
    ("ã", "ॉ"),
    ("ä", "ौ"),
    ("å", "ै"),
    ("æ", "ो"),
    ("ç", "प्र"),
    ("è", "फ"),
    ("é", "ृ"),
    ("ê", "्र"),
    ("ë", "्"),
    ("ì", "ी"),
    ("í", "र्"),
    ("î", "र्"),
    ("ï", "र्"),
    ("ð", "ध्"),
    ("ñ", "ज्ञ्"),
    ("ò", "्रु"),
    ("ó", "्रू"),
    ("ô", "क्क"),
    ("õ", "क्व"),
    ("ö", "ख्र"),
    ("÷", "ग्र"),
    ("ø", "घ"),
    ("ù", "ङ"),
    ("ú", "च"),
    ("û", "छ"),
    ("ü", "ज"),
    ("ý", "झ"),
    ("þ", "ञ"),
    ("ÿ", "ट"),
    ("?", "ध"),
    ("[", "ख्"),
    ("]", ","),
    ("{", "क्ष्"),
    ("}", "द्व"),
    ("~", "।"),
    ("'", "श्"),
    ('"', "ष्"),
    (";", "य"),
    (":", "ः"),
    (",", "ए"),
    (".", "ण्"),
    ("/", "ध्"),
    ("\\", "ः"),
    ("@", "/"),
    ("^", "‘"),
    ("*", "’"),
    ("_", "ः"),
    ("+", "़"),
    ("=", "त्र"),
    ("<", "ढ"),
    (">", "झ"),
    ("`", "ृ"),
    ("|", "।"),
    (";", "य"),
]

# Override/exact common Kruti Dev tokens that differ from single-char rules
_KRUTI_SPECIAL_TOKENS: list[tuple[str, str]] = [
    ("vks", "ओ"),
    ("vkS", "औ"),
    ("vk", "आ"),
    ("bZ", "ई"),
    ("mQ", "ऊ"),
    ("m_", "ऊ"),
    ("sZa", "ें"),
    ("SZa", "ैं"),
    ("kSa", "ों"),
    ("ksa", "ों"),
    ("ks", "ो"),
    ("kS", "ौ"),
    ("S", "ै"),
    ("s", "े"),
    ("k", "ा"),
    ("q", "ु"),
    ("w", "ू"),
    ("`", "ृ"),
    ("h", "ी"),
    ("a", "ं"),
    ("¡", "ँ"),
    ("°", "ँ"),
    ("¢", "कॉ"),
    ("Ã", "्न"),
    ("f", "\uE001"),  # placeholder for short-i (ि) to reorder after consonant cluster
]

_CONSONANTS = "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहक्षत्रज्ञड़ढ़"


def is_legacy_hindi_font(font_name: str) -> bool:
    """Return True if the PDF font name is a legacy Kruti Dev / Vivek ASCII Hindi font."""
    low = font_name.lower()
    return any(k in low for k in LEGACY_HINDI_FONT_KEYWORDS)


def krutidev_to_unicode(text: str) -> str:
    """Convert Kruti Dev 010 / Vivek ASCII-mapped Hindi text to Unicode Devanagari."""
    if not text:
        return ""

    # Apply multi-character sequences first
    out = text
    # Handle short-i placeholder 'f' before replacing single chars
    # Build combined map with multi-char keys sorted longest-first
    mapping: dict[str, str] = {}
    for k, v in _KRUTI_PAIRS:
        mapping[k] = v
    for k, v in _KRUTI_SPECIAL_TOKENS:
        mapping[k] = v

    keys_sorted = sorted(mapping.keys(), key=len, reverse=True)
    i = 0
    buf: list[str] = []
    n = len(out)
    while i < n:
        matched = False
        for k in keys_sorted:
            if out.startswith(k, i):
                buf.append(mapping[k])
                i += len(k)
                matched = True
                break
        if not matched:
            buf.append(out[i])
            i += 1

    res = "".join(buf)

    # Reorder short-i (\uE001) after the following consonant (including conjuncts with ्)
    res = re.sub(
        rf"\uE001((?:[{_CONSONANTS}]़?्)*[{_CONSONANTS}]़?)",
        r"\1ि",
        res,
    )
    res = res.replace("\uE001", "ि")

    # Fix vowel + ा combinations (अ + ा -> आ, etc.)
    res = res.replace("अा", "आ")
    res = res.replace("आे", "ओ")
    res = res.replace("आै", "औ")
    res = res.replace("एे", "ऐ")
    res = res.replace("ाे", "ो")
    res = res.replace("ाै", "ौ")
    res = res.replace("ेा", "ो")
    res = res.replace("ैा", "ौ")

    # Move reph (र्) before preceding consonant cluster if it appears after a vowel/matra
    # In Kruti Dev, 'Z' (र्) is typed AFTER the consonant+matra it precedes
    res = re.sub(
        rf"((?:[{_CONSONANTS}]़?्)*[{_CONSONANTS}]़?[ािीुूृेैोौोँंः]*)र्",
        r"र्\1",
        res,
    )
    # Collapse duplicate halant+matra artifacts
    res = res.replace("्ा", "")
    return res
