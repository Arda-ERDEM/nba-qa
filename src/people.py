#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA QA · Kişi, Koç, Yorumcu ve İkonik Meme Havuzu (src/people.py)
Tek kelimelik efsane isim/meme tepkilerini (Curry, Kobe, Alperen, Jokić, Obradović,
Ergin Ataman, Kaan Kural, Shaq & Barkley, PatBev kamera vb.) ve canlı YouTube arama
tohumlarını yönetir.
"""

from __future__ import annotations

import re
from typing import Any

TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def norm_person_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").translate(TR_MAP).lower()).strip()


PEOPLE_POOL: dict[str, dict[str, Any]] = {
    "curry": {
        "name": "Stephen Curry",
        "role": "Oyuncu · Golden State Warriors",
        "aliases": ["curry", "steph", "stephen curry", "chef curry", "wardell"],
        "signature_phrases": ["night night", "golden dagger", "put them to sleep", "uyuma hareketi"],
        "default_clip_id": "CURRY_NIGHT_01",
        "search_seed": "Stephen Curry Night Night celebration NBA",
    },
    "kobe": {
        "name": "Kobe Bryant",
        "role": "Efsane · Los Angeles Lakers",
        "aliases": ["kobe", "kobe bryant", "black mamba", "mamba"],
        "signature_phrases": ["jobs not finished", "job not finished", "is bitmedi", "mamba out", "what's there to be happy about"],
        "default_clip_id": "KOBE_JOB_01",
        "search_seed": "Kobe Bryant jobs not finished interview",
    },
    "alperen": {
        "name": "Alperen Şengün",
        "role": "Milli Yıldız · Houston Rockets",
        "aliases": ["alperen", "sengun", "alperen sengun", "alpi", "alpy"],
        "signature_phrases": ["goon", "so happy", "arkadan pas", "houston pivot"],
        "default_clip_id": "ALPEREN_01",
        "search_seed": "Alperen Sengun crazy pass dunk highlight Rockets",
    },
    "jokic": {
        "name": "Nikola Jokić",
        "role": "MVP Pivot · Denver Nuggets",
        "aliases": ["jokic", "nikola jokic", "joker"],
        "signature_phrases": ["sombor shuffle", "brother i have", "at yarisi", "no look pass"],
        "default_clip_id": "JOKIC_SOMBOR_01",
        "search_seed": "Nikola Jokic Sombor shuffle pass NBA",
    },
    "obradovic": {
        "name": "Željko Obradović",
        "role": "Efsane Koç · EuroLeague (Fenerbahçe / Partizan)",
        "aliases": ["obradovic", "zeljko", "zeljko obradovic", "obra", "obradovıc"],
        "signature_phrases": ["kizgin mola", "fenerbahce mola", "datome", "melih", "timeout rage"],
        "default_clip_id": "OBRADOVIC_01",
        "search_seed": "Zeljko Obradovic angry timeout Fenerbahce Euroleague",
    },
    "ergin_ataman": {
        "name": "Ergin Ataman",
        "role": "Başantrenör · Milli Takım / EuroLeague",
        "aliases": ["ergin ataman", "ataman", "ergin hoca", "imparator ergin"],
        "signature_phrases": ["yumruk sov", "kulaklik", "euroleague sampiyon", "fist pump"],
        "default_clip_id": "ATAMAN_01",
        "search_seed": "Ergin Ataman fist celebration Euroleague",
    },
    "kaan_kural": {
        "name": "Kaan Kural",
        "role": "Basketbol Yorumcusu & Analist",
        "aliases": ["kaan kural", "kaan abi"],
        "signature_phrases": ["amel defteri", "amel defterini kapadi", "kahkaha", "sokrates nba"],
        "default_clip_id": "KAAN_KURAL_01",
        "search_seed": "Kaan Kural amel defterini kapadi basketbol",
    },
    "shaq_barkley": {
        "name": "Shaquille O'Neal & Charles Barkley",
        "role": "Inside the NBA Stüdyo İkilisi",
        "aliases": ["shaq", "shaquille", "barkley", "charles barkley", "chuck", "shaq barkley"],
        "signature_phrases": ["rings erneh", "inside the nba", "churros", "shaqtin a fool", "gulme krizi"],
        "default_clip_id": "SHAQ_BARKLEY_01",
        "search_seed": "Shaq and Charles Barkley laughing Inside the NBA",
    },
    "patbev": {
        "name": "Patrick Beverley",
        "role": "Savunmacı & İkonik Meme",
        "aliases": ["patbev", "pat bev", "patrick beverley", "beverley"],
        "signature_phrases": ["patbev kamera", "kamera", "hakeme kamera", "camera referee", "camera lebron"],
        "default_clip_id": "PATBEV_CAM_01",
        "search_seed": "Patrick Beverley shows camera to referee LeBron",
    },
    "dame": {
        "name": "Damian Lillard",
        "role": "Clutch Guard",
        "aliases": ["dame", "lillard", "damian lillard"],
        "signature_phrases": ["dame time", "saat hareketi", "wave goodbye", "el sallama"],
        "default_clip_id": "DAME_TIME_01",
        "search_seed": "Damian Lillard Dame Time buzzer beater wave",
    },
    "lebron": {
        "name": "LeBron James",
        "role": "Forvet · Cavaliers / Lakers / Heat",
        "aliases": ["lebron", "lebron james", "king james", "bron"],
        "signature_phrases": ["blocked by james", "iguodala block", "chasedown"],
        "default_clip_id": "LEBRON_BLOCK_01",
        "search_seed": "LeBron James blocked by James Game 7",
    },
    "kawhi": {
        "name": "Kawhi Leonard",
        "role": "Forvet · Raptors / Clippers / Spurs",
        "aliases": ["kawhi", "kawhi leonard", "the klaw"],
        "signature_phrases": ["4 sekme", "four bounces", "fun guy", "game 7 76ers"],
        "default_clip_id": "KAWHI_BOUNCE_01",
        "search_seed": "Kawhi Leonard Game 7 buzzer beater 4 bounces",
    },
    "ray_allen": {
        "name": "Ray Allen",
        "role": "Keskin Şutör · Heat / Celtics",
        "aliases": ["ray allen"],
        "signature_phrases": ["rebound bosh", "back out to allen", "game 6 kose"],
        "default_clip_id": "ALLEN_BANG_01",
        "search_seed": "Ray Allen Game 6 three pointer rebound Bosh bang",
    },
    "jordan": {
        "name": "Michael Jordan",
        "role": "GOAT · Chicago Bulls",
        "aliases": ["jordan", "michael jordan", "mj", "his airness"],
        "signature_phrases": ["last shot", "took that personally", "bryon russell"],
        "default_clip_id": "JORDAN_LAST_01",
        "search_seed": "Michael Jordan last shot 1998 Game 6",
    },
    "iverson": {
        "name": "Allen Iverson",
        "role": "Guard · Philadelphia 76ers",
        "aliases": ["iverson", "allen iverson", "the answer"],
        "signature_phrases": ["step over", "tyronn lue", "talking about practice", "antrenman"],
        "default_clip_id": "IVERSON_STEP_01",
        "search_seed": "Allen Iverson step over Tyronn Lue practice",
    },
    "vince": {
        "name": "Vince Carter",
        "role": "Vinsanity · Raptors",
        "aliases": ["vince carter", "vinsanity", "vince"],
        "signature_phrases": ["its over", "2000 slam dunk", "360 windmill"],
        "default_clip_id": "VINCE_DUNK_01",
        "search_seed": "Vince Carter 2000 slam dunk contest its over",
    },
    "tmac": {
        "name": "Tracy McGrady",
        "role": "Skorer · Houston Rockets",
        "aliases": ["tracy mcgrady", "mcgrady", "tmac", "t-mac"],
        "signature_phrases": ["13 points in 33 seconds", "33 saniyede 13 sayi"],
        "default_clip_id": "TMAC_13IN33_01",
        "search_seed": "Tracy McGrady 13 points in 33 seconds",
    },
    "luka": {
        "name": "Luka Dončić",
        "role": "Guard · Mavericks / Lakers",
        "aliases": ["luka", "doncic", "luka doncic", "luka magic"],
        "signature_phrases": ["double bang", "step back buzzer"],
        "default_clip_id": "LUKA_STEPBACK_01",
        "search_seed": "Luka Doncic step back buzzer beater double bang",
    },
    "wemby": {
        "name": "Victor Wembanyama",
        "role": "Pivot · San Antonio Spurs",
        "aliases": ["wembanyama", "wemby", "victor wembanyama"],
        "signature_phrases": ["alien block", "insanustu blok"],
        "default_clip_id": "WEMBY_01",
        "search_seed": "Victor Wembanyama crazy block NBA",
    },
    "morant": {
        "name": "Ja Morant",
        "role": "Guard · Memphis Grizzlies",
        "aliases": ["ja morant", "morant"],
        "signature_phrases": ["poster dunk", "uzerinden smac"],
        "default_clip_id": "MORANT_01",
        "search_seed": "Ja Morant poster dunk NBA",
    },
    "kyrie": {
        "name": "Kyrie Irving",
        "role": "Guard · Cavaliers / Mavericks",
        "aliases": ["kyrie", "kyrie irving", "uncle drew"],
        "signature_phrases": ["game 7 three", "crossover"],
        "default_clip_id": "KYRIE_01",
        "search_seed": "Kyrie Irving Game 7 three pointer 2016 Finals",
    },
    "giannis": {
        "name": "Giannis Antetokounmpo",
        "role": "Forvet · Milwaukee Bucks",
        "aliases": ["giannis", "antetokounmpo", "greek freak"],
        "signature_phrases": ["ayton block", "finals block"],
        "default_clip_id": "GIANNIS_01",
        "search_seed": "Giannis Antetokounmpo block on Ayton Finals",
    },
    "jr_smith": {
        "name": "J.R. Smith",
        "role": "Guard · Cleveland Cavaliers",
        "aliases": ["jr smith", "j.r. smith"],
        "signature_phrases": ["skoru unuttu", "forgets score", "i thought we were up"],
        "default_clip_id": "JR_SMITH_01",
        "search_seed": "JR Smith forgets score LeBron Game 1",
    },
    "hedo_cedi": {
        "name": "Hidayet Türkoğlu & Cedi Osman",
        "role": "Türk NBA Temsilcileri",
        "aliases": ["hidayet", "turkoglu", "hedo", "cedi", "cedi osman", "mehmet okur", "furkan korkmaz"],
        "signature_phrases": ["yes sir", "ball", "turk oyuncu"],
        "default_clip_id": "HEDO_OKUR_01",
        "search_seed": "Hidayet Turkoglu Cedi Osman NBA clutch highlight",
    },
}

# Dinamik canlı aramayı tetikleyebilecek ek NBA/EuroLeague yıldız isimleri (katalog dışı gelse bile yakalar)
EXTENDED_BASKETBALL_NAMES = {
    "durant", "kd", "klay", "draymond", "harden", "embiid", "tatum", "butler",
    "derrick", "rose", "larry", "bird", "magic", "duncan", "dirk", "nowitzki",
    "wade", "garnett", "pierce", "nash", "cp3", "pippen", "rodman", "reggie",
    "mutombo", "yao", "ginobili", "parker", "popovich", "spoelstra", "kerr",
    "saras", "jasikevicius", "larkin", "micic", "bogdanovic", "vesely", "udoh",
    "sloukas", "spanoulis", "diamantidis", "teodosic", "doncic", "brunson",
    "edwards", "ant", "shai", "sga", "haliburton", "banchero", "chet", " Sengun",
}


def match_people(query: str) -> list[dict[str, Any]]:
    """Sorguda geçen basketbol kişilerini ve imza repliklerini deterministik olarak tespit eder."""
    qn = norm_person_text(query)
    if not qn:
        return []
    q_words = set(re.findall(r"[a-z0-9]+", qn))
    matches: list[dict[str, Any]] = []

    for pid, meta in PEOPLE_POOL.items():
        matched_alias = None
        score = 0.0
        for phrase in meta["signature_phrases"]:
            pn = norm_person_text(phrase)
            if pn and pn in qn:
                matched_alias = phrase
                score += 4.5
        for alias in meta["aliases"]:
            an = norm_person_text(alias)
            if " " in an:
                if an in qn:
                    matched_alias = matched_alias or alias
                    score += 3.5
            else:
                if an in q_words or any(w.startswith(an) and len(an) >= 4 for w in q_words):
                    matched_alias = matched_alias or alias
                    score += 3.0
        if score > 0:
            matches.append(
                {
                    "person_id": pid,
                    "name": meta["name"],
                    "role": meta["role"],
                    "matched_term": matched_alias,
                    "default_clip_id": meta["default_clip_id"],
                    "search_seed": meta["search_seed"],
                    "score": score,
                }
            )

    matches.sort(key=lambda x: x["score"], reverse=True)
    return matches
