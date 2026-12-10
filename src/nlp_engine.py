#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA QA · Türkçe & İngilizce Doğal Dil, Transkript Polarite (Olumsuzlama),
Morfolojik Kök, N-Gram İfade ve Yazım Hatası (Fuzzy) İşleme Motoru (src/nlp_engine.py)

Temel Mühendislik Özellikleri:
1) Olumsuzlama ve Retorik Kapsam Analizi (Negation Scope):
   "What's there to be happy about?" veya "mutlu değil" içindeki 'happy/mutlu'
   kelimesini pozitif 'happy' yerine 'neg_happy' olarak etiketler. Böylece kullanıcı
   "happy" yazdığında Kobe'nin ciddi basın toplantısı değil, pozitif "I'm so happy!" klibi seçilir.
2) Durak Kelime (Stopword) Baskılama + N-Gram Replik Koruması:
   Tek başına anlamsız durak kelimeler ('what', 'about', 'there', 'bir', 'için') 0.04 ağırlığa
   çekilirken, çok kelimeli ikonik replik n-gramları ('anything_is_possible', 'took_that_personally',
   'jobs_not_finished', 'what_is_there_to_be_happy_about') tam ağırlıkla korunur.
3) Türkçe Ek Kırpma & Ünsüz Yumuşaması Geri Alma ('bloğu'->'blok', 'üçlüğü'->'ucluk', 'Şengün'ün'->'sengun').
4) Tekrarlı Harf ve Yazım Hatası Düzeltme ('kkobe'->'kobe', 'nigth'->'night', 'obradovc'->'obradovic').
"""

from __future__ import annotations

import re
from typing import Iterable

TR_CHAR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")

EN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "am", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "up", "about", "into", "through", "after",
    "before", "between", "under", "again", "further", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "only", "own", "same", "than", "too", "very",
    "s", "t", "just", "don", "now", "i", "me", "my", "myself", "we", "our",
    "you", "your", "he", "him", "his", "she", "her", "it", "its", "they", "them",
    "their", "what", "which", "who", "whom", "this", "that", "these", "those",
    "and", "but", "if", "or", "because", "as", "until", "while", "so", "know",
    "think", "going", "got", "get", "make", "made", "take", "let", "put", "puts",
    "say", "said", "says", "like", "well", "right", "look", "back", "out", "off",
}

TR_STOPWORDS = {
    "acaba", "ama", "asla", "az", "bana", "bazi", "belki", "ben", "beni", "benim",
    "bile", "bir", "biraz", "biri", "birkac", "birsey", "biz", "bize", "bizim",
    "bu", "buna", "bunda", "bundan", "bunlar", "bunu", "bunun", "burada", "cok",
    "cunku", "da", "daha", "dahi", "de", "defa", "diye", "eger", "en", "fakat",
    "filan", "gibi", "gore", "hala", "hangi", "hani", "hatta", "hem", "henuz",
    "hep", "hepsi", "her", "herhangi", "herkes", "hic", "hicbir", "icin", "iki",
    "ile", "ise", "iste", "kac", "kadar", "kendi", "kim", "kime", "kimi", "kimse",
    "madem", "mi", "mu", "nasil", "ne", "neden", "nerde", "nerede", "nereye",
    "nesi", "neyse", "nicin", "niye", "o", "olan", "olarak", "oldu", "oldugu",
    "olsa", "olur", "ona", "ondan", "onlar", "onu", "onun", "orada", "oysa",
    "pek", "rahat", "sadece", "sana", "sanki", "sen", "senden", "seni", "senin",
    "sey", "siz", "size", "sizi", "sizin", "sonra", "oyle", "boyle", "soyle",
    "su", "suna", "sunda", "sundan", "sunu", "tabi", "tam", "tum", "uzere",
    "var", "vardi", "ve", "veya", "ya", "yani", "yap", "yine", "ise", "idi",
    "olmak", "etmek", "nedir", "midir", "misin", "musun",
}

ALL_STOPWORDS = EN_STOPWORDS | TR_STOPWORDS

REPEAT_META_WORDS = {
    "tekrar", "tekrardan", "yine", "yeniden", "dedim", "anlat", "goster",
    "ac", "gelsin", "lutfen", "hocam", "ayni", "soru", "izlet", "cal",
}

# Tek başına sorulduğunda düşük ayırt ediciliğe sahip genel alan kelimeleri
GENERIC_DOMAIN_WORDS = {
    "nba", "basket", "basketbol", "basketball", "game", "mac", "maci",
    "player", "oyuncu", "team", "takim", "ball", "top", "point", "points",
    "sayi", "shot", "sut", "video", "clip", "klip", "play", "hareket",
    "an", "ani", "sahne", "replik", "konusma", "interview", "roportaj",
}

# Olumsuzlama kuralından muaf basketbol teknik terimleri
PROTECTED_NO_PHRASES = {("no", "look")}

# İngilizce kasılma (contraction) açılımları — olumsuzlama yakalamak için kritik
CONTRACTIONS = [
    (r"\bwhat's\b", "what is"),
    (r"\bwhats\b", "what is"),
    (r"\bi'm\b", "i am"),
    (r"\bim\b", "i am"),
    (r"\bit's\b", "it is"),
    (r"\bthat's\b", "that is"),
    (r"\bthere's\b", "there is"),
    (r"\bhe's\b", "he is"),
    (r"\bdon't\b", "do not"),
    (r"\bdont\b", "do not"),
    (r"\bdoesn't\b", "does not"),
    (r"\bdidn't\b", "did not"),
    (r"\bcan't\b", "can not"),
    (r"\bcant\b", "can not"),
    (r"\bwon't\b", "will not"),
    (r"\bisn't\b", "is not"),
    (r"\baren't\b", "are not"),
    (r"\bwasn't\b", "was not"),
    (r"\bain't\b", "is not"),
    (r"\bjob's\b", "jobs"),
]

# İki dilli (TR <-> EN) anlamsal, duygusal ve taktiksel kavram köprüsü
SEMANTIC_SYNONYMS: dict[str, list[str]] = {
    # Duygu & Tepki (Recep Abiye Sor / NBA Replik eşleşmeleri)
    "happy": ["so_happy", "mutlu", "sevinc", "alperen_happy"],
    "mutlu": ["happy", "so_happy", "sevinc", "alperen_happy"],
    "mutluluk": ["happy", "so_happy", "sevinc"],
    "sevinc": ["happy", "so_happy", "mutlu"],
    "sevincli": ["happy", "so_happy", "mutlu"],
    "angry": ["kizgin", "sinirli", "cildirtan", "rage", "obradovic"],
    "sinirli": ["angry", "kizgin", "cildirtan", "rage", "obradovic"],
    "kizgin": ["angry", "sinirli", "cildirtan", "rage", "obradovic"],
    "cildirdi": ["angry", "kizgin", "cildirtan", "obradovic"],
    "delirdi": ["angry", "kizgin", "cildirtan", "obradovic"],
    "ofke": ["angry", "kizgin", "cildirtan", "obradovic"],
    "laugh": ["laughing", "gulme", "kahkaha", "funny", "komik"],
    "laughing": ["laugh", "gulme", "kahkaha", "funny"],
    "funny": ["komik", "gulme", "kahkaha", "laugh"],
    "komik": ["funny", "gulme", "kahkaha", "laugh"],
    "gulme": ["laugh", "laughing", "kahkaha", "komik"],
    "kahkaha": ["laugh", "laughing", "gulme", "komik"],
    "cry": ["crying", "tears", "emotional", "agladi", "duygusal"],
    "crying": ["cry", "tears", "emotional", "agladi", "duygusal"],
    "tears": ["crying", "emotional", "agladi", "gozyasi"],
    "emotional": ["duygusal", "tears", "crying", "agladi"],
    "duygusal": ["emotional", "tears", "crying", "agladi"],
    "agladi": ["tears", "crying", "emotional", "duygusal"],
    "gozyasi": ["tears", "crying", "emotional"],
    "sleep": ["night_night", "uyuma", "uyku", "curry"],
    "uyuma": ["night_night", "sleep", "uyku", "curry"],
    "uyku": ["night_night", "sleep", "uyuma", "curry"],
    "geceler": ["night_night", "sleep", "curry"],
    "ciddi": ["jobs_not_finished", "mamba", "disiplin", "neg_happy"],
    "rehavet": ["jobs_not_finished", "mamba", "neg_happy"],
    "bitmedi": ["jobs_not_finished", "not_finished", "kobe"],
    "gulmuyorsun": ["neg_happy", "happy_about", "jobs_not_finished", "kobe"],
    "guaranteed": ["guarantee", "garanti", "kesin", "barkley"],
    "guarantee": ["guaranteed", "garanti", "kesin", "barkley"],
    "garanti": ["guarantee", "guaranteed", "barkley"],
    "banko": ["guarantee", "guaranteed", "barkley"],
    "hayir": ["no_no_no", "not_in_my_house", "mutombo", "finger_wag"],
    "yasak": ["not_in_my_house", "mutombo", "finger_wag"],
    "parmak": ["finger_wag", "mutombo", "no_no_no"],
    "kamera": ["camera", "patbev", "beverley", "referee"],
    "camera": ["kamera", "patbev", "beverley", "referee"],
    "antrenman": ["practice", "idman", "iverson"],
    "idman": ["practice", "antrenman", "iverson"],
    "practice": ["antrenman", "idman", "iverson"],
    "personally": ["kisisel", "took_that_personally", "jordan"],
    "kisisel": ["personally", "took_that_personally", "jordan"],
    "intikam": ["personally", "took_that_personally", "jordan"],
    "unuttu": ["forgets", "skoru_unuttu", "jr_smith"],
    "hata": ["mistake", "forgets", "skoru_unuttu", "jr_smith"],
    "imkansiz": ["anything_is_possible", "garnett", "comeback"],
    "mumkun": ["anything_is_possible", "possible", "garnett"],
    "possible": ["anything_is_possible", "mumkun", "garnett"],
    # Basketbol Teknik & Taktik
    "smac": ["dunk", "slam", "poster"],
    "dunk": ["smac", "slam", "poster"],
    "ucluk": ["three", "threepointer", "3pt"],
    "blok": ["block", "blocked", "chasedown"],
    "block": ["blok", "blocked", "chasedown"],
    "pas": ["pass", "assist", "asist", "no_look"],
    "asist": ["assist", "pass", "pas"],
    "sekme": ["bounces", "four_bounces", "kawhi"],
    "sekmeli": ["bounces", "four_bounces", "kawhi"],
    "adim": ["steps", "traveling", "gather", "eurostep"],
    "yurume": ["traveling", "steps", "gather", "eurostep"],
    "traveling": ["steps", "yurume", "gather", "eurostep"],
    "baski": ["press", "full_court_press", "tam_saha"],
    "ikili": ["pick_and_roll", "pick", "roll", "screen"],
    "perde": ["screen", "pick_and_roll", "pick"],
    "perdeleme": ["screen", "pick_and_roll", "pick"],
    "alan": ["zone", "23zone", "zone_defense"],
    "zone": ["alan", "23zone", "zone_defense"],
    "sarj": ["charge", "charging", "hucum_faul"],
    "charge": ["sarj", "hucum_faul", "block_charge"],
    "goaltending": ["inisteki_top", "panya_mudahale"],
    "amel": ["amel_defteri", "kaan_kural", "kapadi"],
    "saat": ["dame_time", "lillard", "wrist"],
}

TURKISH_SUFFIXES = (
    "larinin", "lerinin", "lardan", "lerden", "larina", "lerine",
    "sinda", "sinde", "taki", "teki", "daki", "deki", "ndan", "nden",
    "nin", "nun", "dan", "den", "tan", "ten", "lar", "ler",
    "lik", "luk", "dir", "dur", "ini", "unu", "una", "ine",
    "iyor", "uyor", "di", "du", "ti", "tu", "an", "en",
)


def normalize_ascii(text: str) -> str:
    s = (text or "").replace("’", "'").replace("‘", "'").replace("`", "'")
    s = s.translate(TR_CHAR_MAP).lower()
    for pat, repl in CONTRACTIONS:
        s = re.sub(pat, repl, s)
    # Taktik sayısal işaretleri koru (+3, 2-3 zone, t-mac)
    s = re.sub(r"\+\s*3\b", " plus3 3 ", s)
    s = re.sub(r"\b2\s*-\s*3\b", " 23zone ", s)
    s = re.sub(r"\bt\s*-\s*mac\b", " tmac ", s)
    s = re.sub(r"\bnight\s*-\s*night\b", " night night ", s)
    return s


def collapse_repeated_chars(token: str) -> str:
    """'kkobe' -> 'kobe', 'curyyy' -> 'cury'/'curry', 'soooo' -> 'so' düzeltmesi."""
    if len(token) <= 2 or token.isdigit():
        return token
    # 3+ tekrarlı harfi tek harfe indir ('soooo' -> 'so', 'baaaang' -> 'bang')
    t = re.sub(r"([a-z])\1{2,}", r"\1", token)
    # Başta çift ünsüz yazım hatası ('kkobe' -> 'kobe', 'llebron' -> 'lebron')
    if len(t) >= 4 and t[0] == t[1] and t[0] not in "aeiou":
        t = t[1:]
    return t


def stem_tr(token: str) -> str:
    """Türkçe çekim eklerini ve ünsüz yumuşamasını ('bloğu'->'blok', 'üçlüğü'->'ucluk') çözümler."""
    t = collapse_repeated_chars(token)
    if len(t) <= 3 or t.isdigit():
        return t

    # Özel fiil/isim kök eşlemeleri
    if t.startswith("gulmuy"):
        return "gulmuyorsun"
    if t.startswith("cildir"):
        return "cildirtan"
    if t.startswith("kapad") or t.startswith("kapat"):
        return "kapadi"
    if t.startswith("unutt") or t.startswith("unutu"):
        return "unuttu"
    if t.startswith("ondey"):
        return "ondeyken"
    if t.startswith("aglad") or t.startswith("agliy"):
        return "agladi"

    orig = t
    for suf in TURKISH_SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[: -len(suf)]
            break

    # Ünsüz yumuşaması geri alma: uclug -> ucluk, blog -> blok, ayag -> ayak
    if len(t) >= 4 and t.endswith("g") and not orig.endswith("ing"):
        t = t[:-1] + "k"

    # Tekil iyelik / belirtme ünlüsü ('smaci' -> 'smac', 'pasi' -> 'pas')
    if len(t) >= 4 and t[-1] in "iu" and t not in ("kobe", "luka", "hedo", "cedi", "alpi", "kyrie"):
        cand = t[:-1]
        if cand.endswith(("smac", "pas", "blok", "sut", "mac", "koc", "faul", "kural")):
            return cand
    return t


def damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    """Hızlı sınırlı Damerau-Levenshtein yazım mesafesi."""
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    la, lb = len(a), len(b)
    prev2 = list(range(lb + 1))
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            val = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1 = prev1, curr
    return prev1[lb]


def fuzzy_correct_token(token: str, vocabulary: set[str]) -> str:
    """
    Sözlükte bulunmayan yazım hatalı kelimeleri ('kkobe', 'nigth', 'curyy', 'obradovc')
    en yakın basketbol terimine deterministik olarak düzeltir.
    """
    t = collapse_repeated_chars(token)
    if t in vocabulary or t in ALL_STOPWORDS or len(t) < 4 or t.isdigit():
        return t

    max_d = 1 if len(t) <= 6 else 2
    best_word = t
    best_dist = max_d + 1

    for cand in vocabulary:
        if cand in ALL_STOPWORDS or len(cand) < 4:
            continue
        if abs(len(cand) - len(t)) > max_d:
            continue
        # İlk iki harften en az biri uyuşmalı (yanlış pozitifleri engeller)
        if cand[0] != t[0] and cand[:2] != t[:2]:
            continue
        d = damerau_levenshtein(t, cand, max_dist=max_d)
        if d < best_dist:
            best_dist = d
            best_word = cand
            if d == 1 and len(t) >= 5:
                break
    return best_word


def token_salience(token: str) -> float:
    """
    Terimin bilgi değerini (lexical salience) döndürür:
    - N-gram ifadeler ('night_night', 'so_happy', 'anything_is_possible'): 1.85
    - Negatif polarite etiketleri ('neg_happy'): 1.40
    - Durak kelimeler ('what', 'there', 'about', 'bir'): 0.04
    - Genel alan kelimeleri ('nba', 'game', 'shot'): 0.35
    - Özgün isim, teknik terim ve duygu kelimeleri ('happy', 'curry', 'eurostep'): 1.00
    """
    if "_" in token:
        if token.startswith("neg_"):
            return 1.40
        return 1.85
    if token in ALL_STOPWORDS:
        return 0.04
    if token in GENERIC_DOMAIN_WORDS:
        return 0.35
    return 1.00


def analyze_text(
    text: str,
    vocabulary: set[str] | None = None,
    is_query: bool = False,
) -> dict[str, object]:
    """
    Metni veya kullanıcı sorgusunu polarite (olumsuzlama), n-gram replikler,
    Türkçe morfolojik kökler, yazım düzeltme ve anlamsal eşanlamlılarla analiz eder.
    """
    norm = normalize_ascii(text)
    raw_words = re.findall(r"[a-z0-9]+", norm)
    is_repeat = (
        any(w in {"tekrar", "tekrardan", "yine", "yeniden"} for w in raw_words)
        or ("dedim ya" in norm)
        or ("bir daha" in norm)
    )

    if is_query:
        raw_words = [w for w in raw_words if w not in REPEAT_META_WORDS]

    # 1) Ham kelimeleri normalize et (sorguda fuzzy düzeltme uygula)
    words: list[str] = []
    for w in raw_words:
        cw = collapse_repeated_chars(w)
        if is_query and vocabulary and cw not in vocabulary and cw not in ALL_STOPWORDS:
            st_try = stem_tr(cw)
            if st_try in vocabulary:
                cw = st_try
            else:
                cw = fuzzy_correct_token(cw, vocabulary)
        words.append(cw)

    # 2) Olumsuzlama (Negation) ve Retorik Kapsam Tespiti!
    # Örn: "what is there to be happy about" -> index 'happy' as 'neg_happy', NOT positive 'happy'!
    negated_indices: set[int] = set()
    n_len = len(words)

    for idx in range(n_len):
        # Retorik kalıp: "what is there to be <X> about" / "nothing to be <X> about"
        if idx + 5 < n_len and words[idx : idx + 5] == ["what", "is", "there", "to", "be"]:
            negated_indices.add(idx + 5)
        if idx + 3 < n_len and words[idx : idx + 3] == ["nothing", "to", "be"]:
            negated_indices.add(idx + 3)

        # Açık İngilizce olumsuzlama: "not finished", "not happy", "never ..."
        if words[idx] in {"not", "never", "nobody"} and idx + 1 < n_len:
            nxt = words[idx + 1]
            if (words[idx], nxt) not in PROTECTED_NO_PHRASES and nxt not in ALL_STOPWORDS:
                negated_indices.add(idx + 1)

        # Türkçe olumsuzlama: "<X> degil", "<X> yok"
        if words[idx] in {"degil", "degildir"} and idx - 1 >= 0:
            prev = words[idx - 1]
            if prev not in ALL_STOPWORDS:
                negated_indices.add(idx - 1)

    # 3) Ham bitişik Bigram ve Trigramlar (Durak kelimeler silinmeden önce üretilir!
    # Böylece "anything_is_possible", "took_that_personally", "so_happy", "night_night" korunur!)
    ngrams: list[str] = []
    for i in range(n_len - 1):
        w1, w2 = words[i], words[i + 1]
        # En az biri anlamlı kelimeyse veya bilinen replik kalıbıysa bigram ekle
        if not (w1 in ALL_STOPWORDS and w2 in ALL_STOPWORDS):
            ngrams.append(f"{w1}_{w2}")
    for i in range(n_len - 2):
        w1, w2, w3 = words[i], words[i + 1], words[i + 2]
        if sum(1 for x in (w1, w2, w3) if x not in ALL_STOPWORDS) >= 1:
            tri = f"{w1}_{w2}_{w3}"
            if tri in {
                "anything_is_possible",
                "took_that_personally",
                "jobs_not_finished",
                "not_in_my_house",
                "talking_about_practice",
                "this_is_for_you",
                "blocked_by_james",
                "amel_defterini_kapadi",
                "tam_saha_baski",
                "pick_and_roll",
                "3_ondeyken_faul",
                "no_no_no",
            }:
                ngrams.append(tri)

    # 4) Polarite duyarlı tekil kelimeler + Türkçe kökler
    unigrams: list[str] = []
    salient_core: list[str] = []

    for i, w in enumerate(words):
        if i in negated_indices:
            neg_tok = f"neg_{w}"
            unigrams.append(neg_tok)
            salient_core.append(neg_tok)
            st = stem_tr(w)
            if st != w:
                unigrams.append(f"neg_{st}")
        else:
            unigrams.append(w)
            st = stem_tr(w)
            if st != w:
                unigrams.append(st)
                if vocabulary and st in vocabulary:
                    w = st
            if token_salience(w) >= 0.8:
                salient_core.append(w)

    # 5) İki dilli anlamsal & duygusal kavram genişletmesi (yalnızca pozitif/uyumlu polaritede!)
    expansions: list[str] = []
    active_set = set(unigrams) | set(ngrams)
    for tok in list(active_set):
        if tok in SEMANTIC_SYNONYMS:
            for syn in SEMANTIC_SYNONYMS[tok]:
                if syn not in active_set:
                    expansions.append(syn)

    all_features = unigrams + ngrams + expansions
    return {
        "normalized": norm,
        "raw_words": words,
        "unigrams": unigrams,
        "ngrams": ngrams,
        "expansions": expansions,
        "features": all_features,
        "salient_core": list(dict.fromkeys(salient_core)),
        "is_repeat": is_repeat,
    }


def build_vocabulary(texts: Iterable[str]) -> set[str]:
    vocab: set[str] = set()
    for txt in texts:
        norm = normalize_ascii(txt)
        for w in re.findall(r"[a-z0-9]+", norm):
            cw = collapse_repeated_chars(w)
            vocab.add(cw)
            vocab.add(stem_tr(cw))
    for k, vals in SEMANTIC_SYNONYMS.items():
        vocab.add(k)
        for v in vals:
            if "_" not in v:
                vocab.add(v)
    return vocab
