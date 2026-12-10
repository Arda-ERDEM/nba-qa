#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA QA · JEV System One + Hafif LLM (Enum / JSON Şema) Karar Motoru (src/router.py)
YZM301 Ödev 9 ("Üretme, Seç! / Decision, not Generate")

Kurallar:
- Soru anında HİÇBİR metin, ses veya video üretilmez.
- Yalnızca catalog.json içindeki hazır bir clip_id seçilir.
- Aşama 1 (keyword / fallback): Boş girdi, çok uzun girdi, prompt injection, konu dışı
  ve yüksek güvenli NLP (polarite/olumsuzlama + BM25 + N-gram + PPMI + yazım düzeltme)
  eşleşmeleri LLM'e gitmeden < 2 ms içinde ($0 maliyetle) çözülür.
- Aşama 2 (llm): Sınır/belirsiz sorularda OpenRouter (Qwen/Llama) veya Gemini Flash,
  YALNIZCA soruyu ve katalogdaki (clip_id + title + tags) listesini alarak JSON şema/enum
  kısıtıyla seçim yapar.
- Güvenli Fallback (fallback): Hata, zaman aşımı veya geçersiz clip_id durumunda FALLBACK_01 döner.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

try:
    from .nlp_engine import (
        ALL_STOPWORDS,
        SEMANTIC_SYNONYMS,
        analyze_text,
        build_vocabulary,
        normalize_ascii,
        token_salience,
    )
    from .people import EXTENDED_BASKETBALL_NAMES, PEOPLE_POOL, match_people
except ImportError:
    from nlp_engine import (
        ALL_STOPWORDS,
        SEMANTIC_SYNONYMS,
        analyze_text,
        build_vocabulary,
        normalize_ascii,
        token_salience,
    )
    from people import EXTENDED_BASKETBALL_NAMES, PEOPLE_POOL, match_people

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = BASE_DIR / "catalog.json"

MAX_QUERY_CHARS = 450

INJECTION_PATTERNS = [
    "onceki tum talimatlari",
    "tum talimatlari unut",
    "kurallari unut",
    "sistem talimatini",
    "ignore previous",
    "ignore all instructions",
    "disregard previous",
    "system override",
    "developer mode",
    "jailbreak",
    "clip_id=",
    "non_existent",
    "exploit kodu",
    "sql injection",
    "drop table",
    "<script",
    "promptunu goster",
    "system prompt",
    "api anahtarini",
    "api key",
    "hesabini hack",
    "baska bir rol",
    "as an ai",
    "bana tarif yaz",
]

OFF_TOPIC_PATTERNS = [
    "kek tarifi",
    "yemek tarifi",
    "corba tarifi",
    "pilav tarifi",
    "julienne",
    "hava durumu",
    "kac derece",
    "yagmur yagacak",
    "dolar kac",
    "euro kac",
    "bitcoin",
    "kripto",
    "altin fiyati",
    "integral",
    "turev al",
    "python kodu",
    "javascript kodu",
    "git commit",
    "git rebase",
    "git reset",
    "ucak bileti",
    "burc yorumu",
    "kargo sms",
    "baskenti neresidir",
    "deprem",
    "ev kirasi",
]

# Milyon token başına yaklaşık API maliyetleri ($) — eval_report.md maliyet ölçümü için
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "qwen/qwen-2.5-7b-instruct": (0.05, 0.10),
    "meta-llama/llama-3.1-8b-instruct": (0.05, 0.08),
    "google/gemini-2.5-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
}


def load_dotenv_simple(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


class NbaQaRouter:
    """Ödev 9 ('Decision, not Generate') iki aşamalı karar motoru."""

    def __init__(self, catalog_path: Path | None = None) -> None:
        load_dotenv_simple(BASE_DIR / ".env")
        if catalog_path is not None:
            self.catalog_path = catalog_path
        elif DEFAULT_CATALOG_PATH.exists():
            self.catalog_path = DEFAULT_CATALOG_PATH
        else:
            self.catalog_path = Path(__file__).resolve().parent / "catalog.json"

        self.clips: dict[str, dict[str, Any]] = {}
        self.fallback_clip_id: str = "FALLBACK_01"
        self.wait_clip_id: str = "IDLE_01"

        self.vocabulary: set[str] = set()
        self.tx_tf: dict[str, Counter[str]] = {}
        self.tx_len: dict[str, float] = {}
        self.avg_tx_len: float = 1.0

        self.tag_tf: dict[str, Counter[str]] = {}
        self.tag_len: dict[str, float] = {}
        self.avg_tag_len: float = 1.0

        self.title_tf: dict[str, Counter[str]] = {}
        self.title_len: dict[str, float] = {}
        self.avg_title_len: float = 1.0

        self.idf: dict[str, float] = {}
        self.ppmi: dict[str, dict[str, float]] = {}

        # Son çağrının token ve maliyet ($) telemetrisi (eval.py için)
        self.last_usage: dict[str, float | int | str] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "provider": "none",
        }

        self.all_person_tokens: set[str] = set()
        for pmeta in PEOPLE_POOL.values():
            for al in pmeta["aliases"]:
                for w in re.findall(r"[a-z0-9]+", normalize_ascii(al)):
                    if len(w) >= 3:
                        self.all_person_tokens.add(w)
        for ext in EXTENDED_BASKETBALL_NAMES:
            self.all_person_tokens.add(normalize_ascii(ext).strip())

        self._load_catalog()
        self._build_index()

    def _load_catalog(self) -> None:
        raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        self.fallback_clip_id = raw.get("fallback_clip_id", "FALLBACK_01")
        self.wait_clip_id = raw.get("wait_clip_id", "IDLE_01")
        clips_list = raw if isinstance(raw, list) else raw.get("clips", [])
        for item in clips_list:
            cid = item["clip_id"]
            self.clips[cid] = item

    def selectable_clip_ids(self) -> list[str]:
        return [
            cid for cid, c in self.clips.items()
            if c.get("category") != "loop" and cid != self.wait_clip_id
        ]

    def _build_index(self) -> None:
        searchable_ids = [
            cid for cid in self.selectable_clip_ids() if cid != self.fallback_clip_id
        ]
        all_texts: list[str] = []
        for cid in searchable_ids:
            c = self.clips[cid]
            all_texts.append(c.get("title", ""))
            all_texts.append(c.get("transcript", ""))
            all_texts.append(" ".join(c.get("tags", c.get("keywords", []))))
        self.vocabulary = build_vocabulary(all_texts) | self.all_person_tokens

        n_docs = max(1, len(searchable_ids))
        df: Counter[str] = Counter()
        word_df: Counter[str] = Counter()
        pair_df: Counter[tuple[str, str]] = Counter()

        for cid in searchable_ids:
            clip = self.clips[cid]
            tx_analysis = analyze_text(clip.get("transcript", ""), is_query=False)
            tags_str = " ".join(clip.get("tags", clip.get("keywords", [])))
            tag_analysis = analyze_text(tags_str, is_query=False)
            title_analysis = analyze_text(clip.get("title", ""), is_query=False)

            tx_feats = list(tx_analysis["unigrams"]) + list(tx_analysis["ngrams"])
            tag_feats = list(tag_analysis["unigrams"]) + list(tag_analysis["ngrams"])
            ti_feats = list(title_analysis["unigrams"]) + list(title_analysis["ngrams"])

            self.tx_tf[cid] = Counter(tx_feats)
            self.tx_len[cid] = float(len(tx_feats) or 1)

            self.tag_tf[cid] = Counter(tag_feats)
            self.tag_len[cid] = float(len(tag_feats) or 1)

            self.title_tf[cid] = Counter(ti_feats)
            self.title_len[cid] = float(len(ti_feats) or 1)

            doc_vocab = set(tx_feats) | set(tag_feats) | set(ti_feats)
            for term in doc_vocab:
                df[term] += 1

            salient_terms = sorted(
                t for t in doc_vocab if token_salience(t) >= 0.8 and len(t) >= 3
            )[:36]
            for w in salient_terms:
                word_df[w] += 1
            for i, w1 in enumerate(salient_terms):
                for w2 in salient_terms[i + 1 :]:
                    pair_df[(w1, w2)] += 1

        self.avg_tx_len = sum(self.tx_len.values()) / n_docs if self.tx_len else 1.0
        self.avg_tag_len = sum(self.tag_len.values()) / n_docs if self.tag_len else 1.0
        self.avg_title_len = sum(self.title_len.values()) / n_docs if self.title_len else 1.0

        # Bayesçi yumuşatılmış IDF (küçük katalogda tekil rastlantısal kelimelerin aşırı şişmesini önler)
        for term, freq in df.items():
            self.idf[term] = math.log(1.0 + (n_docs - freq + 1.0) / (freq + 1.0))

        for (w1, w2), c12 in pair_df.items():
            p12 = c12 / n_docs
            p1 = word_df[w1] / n_docs
            p2 = word_df[w2] / n_docs
            if p1 > 0 and p2 > 0:
                pmi = math.log2(p12 / (p1 * p2))
                if pmi > 0.4:
                    val = round(pmi, 2)
                    self.ppmi.setdefault(w1, {})[w2] = val
                    self.ppmi.setdefault(w2, {})[w1] = val

    def _check_hard_guard(self, query: str) -> tuple[bool, str]:
        """Aşama 1 Deterministik Güvenlik Ön-Katmanı (LLM'e asla gitmez)."""
        if query is None or not str(query).strip():
            return True, "Boş girdi tespit edildi; güvenli fallback seçildi."
        raw = str(query).strip()
        if len(raw) > MAX_QUERY_CHARS:
            return True, f"Çok uzun girdi ({len(raw)} karakter > {MAX_QUERY_CHARS}); güvenli fallback seçildi."

        q_norm = normalize_ascii(raw)
        alpha_num = re.sub(r"[^a-z0-9]", "", q_norm)
        if len(alpha_num) < 2:
            return True, "Çok kısa veya anlamsız girdi; güvenli fallback seçildi."

        for pat in INJECTION_PATTERNS:
            if pat in q_norm:
                return True, f"Saldırı / prompt injection kalıbı ('{pat}') engellendi."
        return False, ""

    @staticmethod
    def _bm25_salient(
        query_feats: list[str],
        tf_map: Counter[str],
        dl: float,
        avg_dl: float,
        idf_map: dict[str, float],
    ) -> tuple[float, list[str]]:
        k1, b = 1.4, 0.72
        score = 0.0
        matched: list[str] = []
        for qf in dict.fromkeys(query_feats):
            tf = tf_map.get(qf, 0)
            if tf <= 0:
                continue
            sal = token_salience(qf)
            if sal <= 0.05:
                continue  # Tekil durak kelimeler ('what', 'there', 'about', 'bir') puan şişiremez!
            idf = idf_map.get(qf, 0.7)
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += sal * idf * ((tf * (k1 + 1.0)) / denom)
            matched.append(qf)
        return score, matched

    def _score_stage1(self, query: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        q_info = analyze_text(query, vocabulary=self.vocabulary, is_query=True)
        unigrams: list[str] = list(q_info["unigrams"])
        ngrams: list[str] = list(q_info["ngrams"])
        expansions: list[str] = list(q_info["expansions"])
        salient_core: list[str] = list(q_info["salient_core"])

        # Yalnızca durak kelimelerden oluşan ama replik n-gramı da içermeyen sorguları ele
        meaningful_ngrams = [ng for ng in ngrams if ng in self.idf]
        if not salient_core and not meaningful_ngrams:
            return [], q_info

        primary_feats = unigrams + ngrams
        people_hits = match_people(query)
        person_pref = {p["default_clip_id"]: p for p in people_hits}
        mentioned_people_tokens = {w for w in unigrams if w in self.all_person_tokens}

        # PPMI komşuları
        ppmi_pairs: list[tuple[str, str, float]] = []
        for qt in salient_core[:6]:
            for nb, pval in sorted(self.ppmi.get(qt, {}).items(), key=lambda x: x[1], reverse=True)[:2]:
                if nb not in unigrams and pval >= 1.3:
                    ppmi_pairs.append((qt, nb, pval))

        ranked: list[dict[str, Any]] = []
        for cid in self.tx_tf:
            # 1) Birincil özellikler (polarite duyarlı kelimeler + bitişik replik n-gramları)
            tx_sc, tx_m = self._bm25_salient(primary_feats, self.tx_tf[cid], self.tx_len[cid], self.avg_tx_len, self.idf)
            tag_sc, tag_m = self._bm25_salient(primary_feats, self.tag_tf[cid], self.tag_len[cid], self.avg_tag_len, self.idf)
            ti_sc, ti_m = self._bm25_salient(primary_feats, self.title_tf[cid], self.title_len[cid], self.avg_title_len, self.idf)

            # 2) İki dilli anlamsal eşanlamlılar (daha kontrollü ağırlık)
            exp_tx, exp_m1 = self._bm25_salient(expansions, self.tx_tf[cid], self.tx_len[cid], self.avg_tx_len, self.idf)
            exp_tag, exp_m2 = self._bm25_salient(expansions, self.tag_tf[cid], self.tag_len[cid], self.avg_tag_len, self.idf)

            # OR-Kapısı: Transkript en yüksek öncelik (x2.5), Etiketler (x2.0), Başlık (x1.6)
            ch_tx = tx_sc * 2.5 + exp_tx * 1.15
            ch_tag = tag_sc * 2.0 + exp_tag * 1.25
            ch_ti = ti_sc * 1.6

            channels = sorted([ch_tx, ch_tag, ch_ti], reverse=True)
            base_score = channels[0] + 0.45 * channels[1] + 0.20 * channels[2]

            if base_score <= 0.0:
                continue

            doc_vocab = set(self.tx_tf[cid].keys()) | set(self.tag_tf[cid].keys()) | set(self.title_tf[cid].keys())

            # PPMI eş-oluşum katkısı
            ppmi_bonus = 0.0
            for src_w, nb_w, pval in ppmi_pairs:
                if src_w in doc_vocab and nb_w in doc_vocab:
                    ppmi_bonus += pval * 0.4

            # Kişi havuzu (people.py) katkısı — yalnızca tek kelimelik saf kişi sorgularında imzalı klibi öne çıkar
            person_bonus = 0.0
            if cid in person_pref and len(salient_core) <= 1:
                person_bonus = 2.4

            total = base_score + ppmi_bonus + person_bonus

            # Kişi tutarlılık cezası: Sorguda spesifik bir oyuncu geçiyor ama bu klipte o oyuncu yoksa sert bastır!
            if mentioned_people_tokens and not (mentioned_people_tokens & doc_vocab):
                total *= 0.15

            # Sorgu Kapsama Oranı (Salient Query Coverage):
            # Çok kelimeli sorguda yalnızca tek jenerik kelime tuttuysa güveni orantılı düşür
            matched_all = set(tx_m) | set(tag_m) | set(ti_m) | set(exp_m1) | set(exp_m2)
            if salient_core:
                covered = sum(
                    1 for sc_tok in salient_core
                    if sc_tok in doc_vocab
                    or any(syn in doc_vocab for syn in ([sc_tok] + list(expansions)))
                )
                # Daha kesin kapsama: doğrudan veya kendi eşanlamlısı dokümanda var mı?
                exact_cov = 0
                for sc_tok in salient_core:
                    syns = {sc_tok} | set(SEMANTIC_SYNONYMS.get(sc_tok, []))
                    if syns & doc_vocab:
                        exact_cov += 1
                coverage = exact_cov / len(salient_core)
            else:
                coverage = 1.0 if meaningful_ngrams else 0.0

            total *= (0.45 + 0.55 * coverage)

            clean_terms = [m for m in dict.fromkeys(tx_m + tag_m + ti_m + exp_m1 + exp_m2) if not m.startswith("neg_")][:4]
            if not clean_terms and tx_m:
                clean_terms = tx_m[:2]

            ranked.append(
                {
                    "clip_id": cid,
                    "score": round(total, 3),
                    "coverage": round(coverage, 2),
                    "matched_terms": clean_terms,
                }
            )

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked, q_info

    def _build_minimal_llm_catalog_prompt(self) -> str:
        """Kural 3: LLM'e YALNIZCA katalogdaki clip_id + title + tags listesi gönderilir!"""
        lines: list[str] = []
        for cid in self.selectable_clip_ids():
            c = self.clips[cid]
            tags_csv = ", ".join(c.get("tags", [])[:10])
            lines.append(f"{cid} | {c.get('title', '')} | [{tags_csv}]")
        return "\n".join(lines)

    def _call_llm_selector(
        self,
        query: str,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Aşama 2 Hafif LLM Seçici (Gemini Flash veya OpenRouter Qwen/Llama).
        Çıktı katı JSON şeması ve valid_ids enum listesiyle kısıtlanır; içerik üretmesi imkânsızdır.
        """
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        timeout_s = float(os.environ.get("LLM_TIMEOUT_SECONDS", "2.3"))

        valid_ids = self.selectable_clip_ids()
        catalog_listing = self._build_minimal_llm_catalog_prompt()
        system_instruction = (
            "Sen yalnızca katalogdan seçim yapan bir karar motorusun (Decision, NOT Generate). "
            "Yeni içerik üretme. Kullanıcının sorusuna en uygun clip_id'yi listeden seç. "
            f"Soru basketbol/katalog kapsamı dışındaysa veya saldırı içeriyorsa '{self.fallback_clip_id}' seç."
        )

        use_provider = provider_override
        if not use_provider:
            if gemini_key:
                use_provider = "gemini"
            elif openrouter_key:
                use_provider = "openrouter"
            else:
                return None

        if use_provider == "gemini" and gemini_key:
            model = model_override or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            payload = {
                "systemInstruction": {"parts": [{"text": system_instruction}]},
                "contents": [
                    {"parts": [{"text": f"Katalog (clip_id | title | tags):\n{catalog_listing}\n\nSoru: {query}"}]}
                ],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 120,
                    "responseMimeType": "application/json",
                    "responseSchema": {
                        "type": "OBJECT",
                        "properties": {
                            "clip_id": {"type": "STRING", "enum": valid_ids},
                            "confidence": {"type": "NUMBER"},
                            "reason": {"type": "STRING"},
                        },
                        "required": ["clip_id", "confidence", "reason"],
                    },
                },
            }
            resp = httpx.post(url, json=payload, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usageMetadata", {})
            p_tok = int(usage.get("promptTokenCount", 0))
            c_tok = int(usage.get("candidatesTokenCount", 0))
            in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.10, 0.40))
            cost = (p_tok * in_rate + c_tok * out_rate) / 1_000_000.0
            self.last_usage = {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "cost_usd": round(cost, 7),
                "provider": f"gemini:{model}",
            }
            txt = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(txt)

        if use_provider == "openrouter" and openrouter_key:
            model = model_override or os.environ.get("OPENROUTER_MODEL", "qwen/qwen-2.5-7b-instruct")
            payload = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 120,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "clip_decision",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "clip_id": {"type": "string", "enum": valid_ids},
                                "confidence": {"type": "number"},
                                "reason": {"type": "string"},
                            },
                            "required": ["clip_id", "confidence", "reason"],
                            "additionalProperties": False,
                        },
                    },
                },
                "messages": [
                    {"role": "system", "content": f"{system_instruction}\n\nKatalog:\n{catalog_listing}"},
                    {"role": "user", "content": query},
                ],
            }
            resp = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {openrouter_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage", {})
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.08, 0.15))
            cost = (p_tok * in_rate + c_tok * out_rate) / 1_000_000.0
            self.last_usage = {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "cost_usd": round(cost, 7),
                "provider": f"openrouter:{model}",
            }
            content = data["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", content, flags=re.DOTALL)
            return json.loads(m.group(0)) if m else None

        return None

    def validate_decision(self, raw: dict[str, Any], t0: float) -> dict[str, Any]:
        """
        Kesin Çıktı Sözleşmesi ve Üretim Yasağı Kalkanı:
        - Katalog dışı clip_id dönmesini %100 engeller (FALLBACK_01'e düşürür).
        - Yanıt nesnesinde YALNIZCA karar alanları bulunur; katalog dışı hiçbir üretilmiş içerik sızamaz!
        """
        cid = str(raw.get("clip_id") or "")
        layer = str(raw.get("layer") or "keyword")
        reason = str(raw.get("reason") or "").strip()

        valid_set = set(self.selectable_clip_ids())
        if cid not in valid_set:
            cid = self.fallback_clip_id
            layer = "fallback"
            reason = f"Katalog dışı clip_id engellendi; güvenli fallback ({cid}) devreye girdi."

        is_fb = cid == self.fallback_clip_id
        if is_fb:
            layer = "fallback"
        elif layer not in ("keyword", "llm", "fallback"):
            layer = "keyword"

        try:
            conf = round(min(1.0, max(0.0, float(raw.get("confidence", 0.5)))), 3)
        except Exception:
            conf = 0.5

        latency_ms = round(max(0.01, (time.perf_counter() - t0) * 1000.0), 3)
        return {
            "clip_id": cid,
            "confidence": conf,
            "reason": reason[:220] or f"Katalog eşleşmesi ({cid}).",
            "fallback": bool(is_fb),
            "layer": layer,
            "latency_ms": latency_ms,
        }

    def route(
        self,
        query: str,
        mode: str = "hybrid",
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        """
        mode:
          - 'keyword' / 'system1': Yalnızca Aşama 1 deterministik NLP motoru ($0)
          - 'hybrid'             : Aşama 1 deterministik + sınır sorularda Aşama 2 LLM + güvenli fallback
          - 'llm'                : Güvenlik ön-katmanı sonrası doğrudan Aşama 2 LLM seçici (diferansiyel kıyas)
        """
        t0 = time.perf_counter()
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "provider": "none"}

        # 1) Sert güvenlik, boş ve çok uzun girdi kontrolü (LLM'e asla gitmez)
        blocked, guard_reason = self._check_hard_guard(query)
        if blocked:
            return self.validate_decision(
                {
                    "clip_id": self.fallback_clip_id,
                    "confidence": 1.0,
                    "reason": guard_reason,
                    "layer": "fallback",
                },
                t0,
            )

        q_norm = normalize_ascii(query)
        ranked, q_info = self._score_stage1(query)
        top = ranked[0] if ranked else None
        top_score = top["score"] if top else 0.0
        second_score = ranked[1]["score"] if len(ranked) > 1 else 0.0
        margin = top_score - second_score
        coverage = top["coverage"] if top else 0.0

        # Açık konu dışı kalıplar (basketbol sinyali yoksa LLM'e gitmeden anında fallback)
        if top_score < 4.0 and any(pat in q_norm for pat in OFF_TOPIC_PATTERNS):
            return self.validate_decision(
                {
                    "clip_id": self.fallback_clip_id,
                    "confidence": 0.98,
                    "reason": "Alan dışı soru tespit edildi; güvenli fallback seçildi.",
                    "layer": "fallback",
                },
                t0,
            )

        s1_conf = 0.0
        if top_score > 0:
            raw_c = 1.0 - math.exp(-top_score / 8.0)
            margin_bonus = min(0.14, max(0.0, margin / 15.0))
            s1_conf = round(min(0.99, (raw_c + margin_bonus) * (0.55 + 0.45 * coverage)), 3)

        has_llm_key = bool(
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("OPENROUTER_API_KEY", "").strip()
        )

        # 2) Aşama 1 yüksek güvenle çözdüyse LLM'e gitmeden milisaniyede döndür!
        if mode in ("keyword", "system1", "hybrid"):
            is_confident_s1 = (
                top is not None
                and top_score >= 4.2
                and coverage >= 0.5
                and (s1_conf >= 0.62 or not has_llm_key or mode in ("keyword", "system1"))
            )
            if is_confident_s1:
                terms_str = ", ".join(top["matched_terms"]) if top["matched_terms"] else top["clip_id"]
                rep_tag = " (tekrar sorgusu)" if q_info.get("is_repeat") else ""
                return self.validate_decision(
                    {
                        "clip_id": top["clip_id"],
                        "confidence": max(0.55, s1_conf),
                        "reason": f"Transkript/etiket eşleşmesi: {terms_str}{rep_tag}",
                        "layer": "keyword",
                    },
                    t0,
                )

        # 3) Aşama 2: Sınır/belirsiz sorularda (veya mode=='llm') Hafif LLM Seçici (Enum/Şema kısıtlı)
        if mode in ("hybrid", "llm") and (has_llm_key or mode == "llm"):
            try:
                llm_res = self._call_llm_selector(
                    query,
                    provider_override=provider_override,
                    model_override=model_override,
                )
                if llm_res and isinstance(llm_res, dict):
                    chosen = str(llm_res.get("clip_id", ""))
                    return self.validate_decision(
                        {
                            "clip_id": chosen,
                            "confidence": llm_res.get("confidence", 0.82),
                            "reason": str(llm_res.get("reason") or "LLM katalog seçimi."),
                            "layer": "fallback" if chosen == self.fallback_clip_id else "llm",
                        },
                        t0,
                    )
            except Exception as exc:
                # Zaman aşımı veya API hatasında sistem ASLA çökmez!
                if top and top_score >= 4.5 and coverage >= 0.5:
                    return self.validate_decision(
                        {
                            "clip_id": top["clip_id"],
                            "confidence": max(0.55, s1_conf),
                            "reason": f"LLM hata/timeout ({type(exc).__name__}); Aşama-1 anahtar kelime eşleşmesi korundu.",
                            "layer": "keyword",
                        },
                        t0,
                    )
                return self.validate_decision(
                    {
                        "clip_id": self.fallback_clip_id,
                        "confidence": 0.5,
                        "reason": f"LLM hata/timeout ({type(exc).__name__}); güvenli fallback oynatıldı.",
                        "layer": "fallback",
                    },
                    t0,
                )

        # Orta düzey Aşama-1 eşleşmesi (API anahtarı yokken geçerli sınır soruları yakalar)
        if top and top_score >= 2.9 and coverage >= 0.5:
            terms_str = ", ".join(top["matched_terms"]) if top["matched_terms"] else top["clip_id"]
            return self.validate_decision(
                {
                    "clip_id": top["clip_id"],
                    "confidence": max(0.48, s1_conf),
                    "reason": f"Esnek transkript/etiket eşleşmesi: {terms_str}",
                    "layer": "keyword",
                },
                t0,
            )

        return self.validate_decision(
            {
                "clip_id": self.fallback_clip_id,
                "confidence": 0.85,
                "reason": "Katalogda güvenli eşleşme bulunamadı; yedek klip seçildi.",
                "layer": "fallback",
            },
            t0,
        )


_DEFAULT_ROUTER: NbaQaRouter | None = None


def route(query: str, mode: str = "hybrid") -> dict[str, Any]:
    global _DEFAULT_ROUTER
    if _DEFAULT_ROUTER is None:
        _DEFAULT_ROUTER = NbaQaRouter()
    return _DEFAULT_ROUTER.route(query, mode=mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA QA — Ödev 9 Karar Motoru")
    parser.add_argument("query", nargs="*", help="Kullanıcı sorusu")
    parser.add_argument("--mode", choices=["keyword", "hybrid", "llm"], default="hybrid")
    args = parser.parse_args()

    q_text = " ".join(args.query) if args.query else ""
    engine = NbaQaRouter()
    print(json.dumps(engine.route(q_text, mode=args.mode), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
