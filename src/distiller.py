#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA QA · Çevrimdışı (Offline) YouTube Katalog Damıtma Aracı (src/distiller.py)
ÖDEV 9 KURALI ("Decision, not Generate"):
  Bu araç YALNIZCA çevrimdışı katalog hazırlama aşamasında YouTube videolarından
  (video indirmeden, yt-dlp --skip-download ve youtube-transcript-api ile)
  10–60 saniyelik hedef aralıkları (start_s..end_s) ve transkriptleri çıkarmak için kullanılır.
  Soru anında (runtime) ASLA içerik üretilmez ve katalog dışına çıkılmaz!
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import re
import time
from typing import Any

import httpx

try:
    import yt_dlp
except ImportError:  # pragma: no cover
    yt_dlp = None

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:  # pragma: no cover
    YouTubeTranscriptApi = None

YOUTUBE_URL_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?v=|shorts/|embed/)|youtu\.be/)([A-Za-z0-9_-]{11})"
)

TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")

TR_TO_EN_BASKETBALL = {
    "smaç": "slam dunk",
    "smac": "slam dunk",
    "üzerinden smaç": "poster dunk",
    "pota kırma": "breaks backboard dunk",
    "potayı kırdığı": "breaks backboard dunk",
    "üçlük": "three pointer",
    "ucluk": "three pointer",
    "son saniye": "buzzer beater game winner",
    "maç kazandıran": "game winner buzzer beater",
    "blok": "block",
    "bilek kırma": "ankle breaker crossover",
    "uyuma hareketi": "night night celebration",
    "saat hareketi": "dame time celebration",
    "iş bitmedi": "jobs not finished interview",
    "steps": "traveling gather step rule",
    "yürüme": "traveling rule",
    "ikili oyun": "pick and roll",
    "tam saha baskı": "full court press basketball",
    "faul": "foul basketball strategy",
    "mola": "timeout sideline play",
    "hakem": "referee call nba",
    "kamera": "camera referee",
}

EXCITEMENT_CUES = {
    "bang", "puts it in", "got it", "buzzer", "block", "blocked", "dunk", "slam",
    "night night", "put him to sleep", "dame time", "winner", "jobs not finished",
    "amel defteri", "smaç", "üçlük", "blok", "unbelievable", "camera", "technical",
}


def norm_ascii(text: str) -> str:
    return (text or "").translate(TR_MAP).lower()


def format_duration_tr(seconds: int | float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec} sn"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins} dk {rem} sn" if rem else f"{mins} dk"
    hrs, mins = divmod(mins, 60)
    return f"{hrs} sa {mins} dk"


def build_time_saved_label(full_duration: int, start_s: int, end_s: int) -> str:
    clip_len = max(1, int(end_s - start_s))
    full_dur = max(clip_len, int(full_duration))
    return f"{format_duration_tr(full_dur)} video içinden {clip_len} sn'lik net an damıtıldı"


def extract_video_id(text: str) -> str | None:
    m = YOUTUBE_URL_RE.search(text or "")
    return m.group(1) if m else None


def enrich_nba_search_query(query: str) -> str:
    """Sorguyu hem orijinal dilinde korur hem de gerekirse basketbol bağlamıyla zenginleştirir."""
    q_clean = re.sub(r"[?!.,;:]", " ", (query or "")).strip()
    q_low = q_clean.lower()

    # Türk basketbol figürleri için Türkçe aramayı koru
    tr_figures = ("kaan kural", "obradovic", "obradoviç", "ergin ataman", "alperen", "cedi", "hidayet", "mehmet okur", "fenerbahçe", "efes", "amel defteri")
    is_tr_specific = any(f in q_low for f in tr_figures)

    extras: list[str] = []
    if not is_tr_specific:
        for tr_term, en_term in TR_TO_EN_BASKETBALL.items():
            if tr_term in q_low:
                extras.append(en_term)

    combined = f"{q_clean} {' '.join(extras)}".strip()
    if not any(k in combined.lower() for k in ("nba", "basket", "euroleague", "fenerbah", "efes", "kaan kural", "obradov", "ataman")):
        combined = f"{combined} NBA basketball"
    return combined


def is_embed_allowed(video_id: str, timeout: float = 3.5) -> bool:
    try:
        resp = httpx.get(
            f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
            timeout=timeout,
        )
        return resp.status_code == 200
    except Exception:
        return False


def fast_youtube_search(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """
    YouTube InnerTube JSON arama uç noktasından ~0.9 sn içinde video başlıklarını,
    sürelerini ve altyazı/açıklama özetlerini (video indirmeden!) çeker.
    """
    try:
        r = httpx.post(
            "https://www.youtube.com/youtubei/v1/search?prettyPrint=false",
            json={
                "context": {
                    "client": {
                        "clientName": "WEB",
                        "clientVersion": "2.20250301.00.00",
                        "hl": "tr",
                        "gl": "TR",
                    }
                },
                "query": query,
            },
            timeout=5.0,
        )
        data = r.json()
    except Exception:
        return []

    items: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            vr = node.get("videoRenderer")
            if vr and vr.get("videoId"):
                vid = vr["videoId"]
                title = "".join(x.get("text", "") for x in (vr.get("title") or {}).get("runs", []))
                channel = "".join(x.get("text", "") for x in (vr.get("ownerText") or {}).get("runs", []))
                len_txt = ((vr.get("lengthText") or {}).get("simpleText")) or ""
                parts = [int(p) for p in len_txt.split(":") if p.isdigit()]
                dur = 0
                for p in parts:
                    dur = dur * 60 + p
                snip_list = vr.get("detailedMetadataSnippets") or []
                snippet = ""
                if snip_list:
                    snippet = "".join(
                        x.get("text", "") for x in (snip_list[0].get("snippetText") or {}).get("runs", [])
                    )
                if dur >= 5 and title:
                    items.append(
                        {
                            "video_id": vid,
                            "title": title,
                            "channel": channel,
                            "duration": dur,
                            "snippet": snippet,
                        }
                    )
                return
            for val in node.values():
                walk(val)
        elif isinstance(node, list):
            for elem in node:
                walk(elem)

    walk(data)
    return items[:limit]


def fetch_transcript_segments(
    video_id: str,
    info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Videoyu indirmeden yalnızca sesli konuşma metni zaman damgalarını çeker.
    """
    if YouTubeTranscriptApi is not None:
        try:
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=["tr", "en", "en-US", "en-GB"])
            segments = []
            for item in fetched:
                start = float(getattr(item, "start", 0.0))
                dur = float(getattr(item, "duration", 3.0))
                txt = str(getattr(item, "text", "")).replace("\n", " ").strip()
                if txt and txt not in ("[Music]", "[Müzik]"):
                    segments.append({"start": start, "duration": dur, "text": txt})
            if segments:
                return segments
        except Exception:
            pass

    if info:
        for source in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
            for lang in ("tr", "en", "en-US", "en-orig"):
                tracks = source.get(lang) or []
                j3 = next((t for t in tracks if t.get("ext") == "json3" and t.get("url")), None)
                if j3:
                    try:
                        r = httpx.get(j3["url"], timeout=3.5)
                        if r.status_code == 200:
                            events = r.json().get("events") or []
                            out = []
                            for ev in events:
                                txt = "".join(str(s.get("utf8", "")) for s in (ev.get("segs") or [])).replace("\n", " ").strip()
                                if txt and txt not in ("[Music]", "[Müzik]"):
                                    st = float(ev.get("tStartMs", 0)) / 1000.0
                                    du = float(ev.get("dDurationMs", 3000)) / 1000.0
                                    out.append({"start": st, "duration": du, "text": txt})
                            if out:
                                return out
                    except Exception:
                        continue
    return []


def score_or_gate_candidate(query: str, title: str, snippet: str, channel: str, duration: int) -> float:
    """
    Başlık + Altyazı Özeti (OR Kapısı) ön puanlaması:
    Aranan anahtar kelimeleri doğrudan başlığında veya konuşma özetinde taşıyan
    ve gereksiz 1 saatlik yayın olmayan net klipleri öne çıkarır.
    """
    q_norm = norm_ascii(query)
    t_norm = norm_ascii(title)
    s_norm = norm_ascii(snippet)
    q_toks = [t for t in re.findall(r"[a-z0-9]+", q_norm) if len(t) >= 2]

    score = 0.0
    if q_norm and q_norm in t_norm:
        score += 9.0
    if q_norm and q_norm in s_norm:
        score += 11.0  # Öncelik-1: Konuşma/özet metni tam eşleşmesi

    for tok in q_toks:
        if tok in s_norm:
            score += 3.2  # Öncelik-1: Metin içi eşleşme
        if tok in t_norm:
            score += 2.6  # Öncelik-2: Video başlığı eşleşmesi

    # Resmi @NBA kanalı bazı üçüncü parti sitelerde embed engeli koyabildiği için hafif ceza
    if channel.strip().upper() == "NBA":
        score -= 3.5

    # Kısa/orta uzunluktaki net an videoları 45 dakikalık podcastlerden daha keskin kesit verir
    if 8 <= duration <= 180:
        score += 2.0
    elif duration > 1800:
        score -= 1.5

    return score


def select_pinpoint_window(
    query: str,
    duration: int,
    transcript: list[dict[str, Any]],
    heatmap: list[dict[str, Any]],
    chapters: list[dict[str, Any]],
    snippet_fallback: str = "",
    title_fallback: str = "",
    target_seconds: int = 9,
) -> tuple[int, int, str, str]:
    """
    OR Kapısı Pencere Seçici:
    1) ÖNCELİK-1 (Sesli Transkript): Metin içinde aranan kelimeler geçiyorsa tam o saniyeyi seçer!
    2) ÖNCELİK-2 (Video Başlığı + Bölüm / Heatmap): Video başlığı eşleştiyse en yoğun aksiyon anını seçer!
    """
    dur = max(6, int(duration or 30))
    clip_len = min(max(6, target_seconds), dur)
    if dur <= 13:
        tx_txt = " ".join(s["text"] for s in transcript[:4]).strip()
        return 0, dur, tx_txt or snippet_fallback or title_fallback, "or_gate_short_clip"

    q_norm = norm_ascii(query)
    q_tokens = {tok for tok in re.findall(r"[a-z0-9]+", q_norm) if len(tok) >= 3}
    for tr_k, en_v in TR_TO_EN_BASKETBALL.items():
        if norm_ascii(tr_k) in q_norm:
            q_tokens.update(norm_ascii(en_v).split())

    # ÖNCELİK 1: Sesli Transkript İçi Zaman Damgası Taraması
    best_tx_score = 0.0
    best_tx_start = 0.0
    best_tx_text = ""
    for i, seg in enumerate(transcript):
        win_start = seg["start"]
        win_segs = [
            nxt["text"]
            for nxt in transcript[i : i + 5]
            if nxt["start"] - win_start <= clip_len + 2
        ]
        joined = " ".join(win_segs).strip()
        j_norm = norm_ascii(joined)
        seg_tokens = set(re.findall(r"[a-z0-9]+", j_norm))
        overlap = len(q_tokens & seg_tokens)
        phrase_hit = 5.0 if (len(q_norm) >= 4 and q_norm in j_norm) else 0.0
        cue_bonus = sum(1.0 for cue in EXCITEMENT_CUES if cue in j_norm)
        sc = overlap * 3.5 + phrase_hit + cue_bonus
        if sc > best_tx_score:
            best_tx_score = sc
            best_tx_start = max(0.0, win_start - 1.2)
            best_tx_text = joined

    if best_tx_score >= 3.5:
        st = int(round(best_tx_start))
        if st + clip_len > dur:
            st = max(0, dur - clip_len)
        return st, min(dur, st + clip_len), best_tx_text, "or_gate_transcript_exact"

    # ÖNCELİK 2: Video Başlığı Eşleşti -> Bölüm (Chapters) veya Heatmap Zirvesi
    best_chapter = None
    best_ch_score = 0
    for ch in chapters or []:
        ch_norm = norm_ascii(str(ch.get("title") or ""))
        ch_toks = set(re.findall(r"[a-z0-9]+", ch_norm))
        ov = len(q_tokens & ch_toks)
        if ov > best_ch_score:
            best_ch_score = ov
            best_chapter = ch

    if heatmap:
        valid_hm = [
            h for h in heatmap
            if 1.0 <= float(h.get("start_time", 0)) < max(2.0, dur - 3.0)
        ] or heatmap
        if best_chapter:
            cs = float(best_chapter.get("start_time", 0))
            ce = float(best_chapter.get("end_time", dur))
            sub_hm = [h for h in valid_hm if cs <= float(h.get("start_time", 0)) <= ce]
            if sub_hm:
                valid_hm = sub_hm
        peak = max(valid_hm, key=lambda x: float(x.get("value", 0.0)))
        st = int(max(0, round(float(peak.get("start_time", 0.0)) - 1.5)))
        if st + clip_len > dur:
            st = max(0, dur - clip_len)
        en = min(dur, st + clip_len)
        nearby_tx = " ".join(
            s["text"] for s in transcript if st - 2 <= s["start"] <= en + 2
        ).strip()
        return st, en, nearby_tx or snippet_fallback or f"[Başlık Eşleşmesi] {title_fallback}", "or_gate_title_and_heatmap"

    if best_chapter:
        st = int(max(0, round(float(best_chapter.get("start_time", 0)))))
        if st + clip_len > dur:
            st = max(0, dur - clip_len)
        return st, min(dur, st + clip_len), f"Bölüm: {best_chapter.get('title', '')}", "or_gate_chapter"

    st = 2 if dur <= 45 else min(10, dur // 6)
    if st + clip_len > dur:
        st = max(0, dur - clip_len)
    return st, min(dur, st + clip_len), best_tx_text or snippet_fallback or f"[Başlık Eşleşmesi] {title_fallback}", "or_gate_title_direct"


def distill_nba_moment(
    query_or_url: str,
    focus_hint: str = "",
    target_seconds: int = 9,
    exclude_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    """
    Verilen anahtar kelime / soru / URL için yerel video indirmeden:
    Sesli Transkript (Öncelik-1) OR Video Başlığı (Öncelik-2) taraması yaparak
    nokta atışı kesiti ~1.5–2.5 sn içinde bulur.
    """
    t0 = time.perf_counter()
    exclude = exclude_ids or set()
    direct_vid = extract_video_id(query_or_url)
    effective_query = (focus_hint or query_or_url or "").strip()

    candidates: list[dict[str, Any]] = []
    if direct_vid and direct_vid not in exclude:
        candidates.append({"video_id": direct_vid, "title": effective_query, "channel": "YouTube", "duration": 60, "snippet": ""})
    else:
        search_q = enrich_nba_search_query(effective_query)
        raw_hits = fast_youtube_search(search_q, limit=10)
        for h in raw_hits:
            if h["video_id"] in exclude:
                continue
            h["or_score"] = score_or_gate_candidate(
                effective_query, h["title"], h["snippet"], h["channel"], h["duration"]
            )
            candidates.append(h)
        candidates.sort(key=lambda x: x.get("or_score", 0.0), reverse=True)

    if not candidates:
        return None

    # İlk 5 adayın oEmbed izinlerini paralel kontrol et (~250 ms!)
    top_slice = candidates[:5]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        embed_flags = list(ex.map(lambda c: is_embed_allowed(c["video_id"]), top_slice))

    embeddable = [cand for cand, ok in zip(top_slice, embed_flags) if ok]
    if not embeddable:
        return None

    winner = embeddable[0]
    chosen_vid = winner["video_id"]
    backup_ids = [c["video_id"] for c in embeddable[1:3]]

    # Seçilen videonun transkript bilgisini hızlıca çek; yalnızca doğrudan URL veya >300 sn uzun videolarda yt-dlp heatmap çek
    chosen_info: dict[str, Any] | None = None
    if yt_dlp is not None and (winner["duration"] > 300 or direct_vid):
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={chosen_vid}", download=False)
                if info and info.get("playable_in_embed", True):
                    chosen_info = info
        except Exception:
            chosen_info = None

    duration = int((chosen_info or {}).get("duration") or winner.get("duration") or 30)
    title = str((chosen_info or {}).get("title") or winner.get("title") or effective_query).strip()
    channel = str((chosen_info or {}).get("channel") or winner.get("channel") or "YouTube").strip()
    heatmap = (chosen_info or {}).get("heatmap") or []
    chapters = (chosen_info or {}).get("chapters") or []
    transcript = fetch_transcript_segments(chosen_vid, info=chosen_info)

    start_s, end_s, tx_snippet, method = select_pinpoint_window(
        query=effective_query,
        duration=duration,
        transcript=transcript,
        heatmap=heatmap,
        chapters=chapters,
        snippet_fallback=winner.get("snippet", ""),
        title_fallback=title,
        target_seconds=target_seconds,
    )

    digest = hashlib.sha1(f"{chosen_vid}:{start_s}:{end_s}".encode("utf-8")).hexdigest()[:6].upper()
    clip_id = f"LIVE_NBA_{digest}"
    saved_s = max(0, duration - (end_s - start_s))
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    q_words = [
        w for w in re.findall(r"[a-z0-9çğıöşü]+", f"{effective_query} {title} {tx_snippet}".lower())
        if len(w) >= 3
    ]

    # Videodaki tüm sesli transkript segmentlerini de indeks için sakla!
    indexed_segments = [
        {
            "start": int(round(s["start"])),
            "end": min(duration, int(round(s["start"] + max(6.0, s["duration"])))),
            "text": s["text"],
        }
        for s in transcript[:40]
    ] or [{"start": start_s, "end": end_s, "text": tx_snippet}]

    return {
        "clip_id": clip_id,
        "title": title,
        "category": "live-distilled",
        "video_id": chosen_vid,
        "backup_video_ids": backup_ids,
        "channel": channel,
        "start_seconds": start_s,
        "end_seconds": end_s,
        "full_duration_seconds": duration,
        "saved_seconds": saved_s,
        "time_saved_label": build_time_saved_label(duration, start_s, end_s),
        "transcript": tx_snippet,
        "segments": indexed_segments,
        "tactical_note": f"OR-Kapısı ({method}) · Kaynak: {channel} ({format_duration_tr(duration)} videodan damıtıldı).",
        "keywords": list(dict.fromkeys(q_words[:30])),
        "associations": {w: 2.0 for w in q_words[:12]},
        "distill_method": method,
        "distill_ms": elapsed_ms,
    }
