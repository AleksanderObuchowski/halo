#!/usr/bin/env python3
"""High-diversity async synthetic radiology data generator for Nebius Token Factory (and local OpenAI-compatible LLMs).

Generates clinically grounded, anti-mode-collapse enrichments STRICTLY on training manifests:
  1. `rex_enrich`    : Full explicit-negation & normal extraction + diverse clinical paraphrases + counterfactual hard negatives.
  2. `multilingual`  : Clinically authentic Spanish (ES) & Polish (PL) radiology reports + language-matched hard negatives.
  3. `delta_rich`    : Diverse natural-language follow-up comparison pairs (T_AB & T_BA) for 2D/3D RadDelta & CIR.
  4. `ct3d_enrich`   : 3D CT/MRI clinical paraphrases, focal hard negatives (nodules/effusions/etc.), and ES/PL variants.

Tracks exact token usage, latency, and quantitative lexical diversity metrics (distinct-1/2/3, opener entropy)
in a companion `*_stats.json` for reproducible reporting (White Circle Halo `nebius` partner track).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("tokenfactory_gen")

DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_ENV_PATHS = (
    Path(".env.local"),
    Path(".env"),
    Path(__file__).resolve().parents[3] / ".env.local",
)

NIH14_ONTOLOGY = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
)

# Rotating clinical styles and forbidden boilerplate openers to prevent LLM mode collapse.
EN_REPORT_STYLES: tuple[str, ...] = (
    "terse attending radiologist IMPRESSION (1-2 crisp sentences, telegraphic clinical style)",
    "concise emergency department read focusing on acute vs absent cardiopulmonary findings",
    "structured narrative findings starting directly with the lungs, then heart/mediastinum, then pleura",
    "brief outpatient radiology summary in natural clinical prose without bullet points",
    "cardiopulmonary-first synopsis starting with cardiac silhouette size and mediastinal contour",
    "diagnostic takeaway written like an IU-Xray / OpenI clinical impression (compact, direct)",
    "problem-oriented radiology note highlighting key positive abnormalities first, then pertinent negatives",
    "minimalist radiologist sign-off using varied clinical phrasing and anatomical specificity",
)

EN_BANNED_OPENERS: tuple[str, ...] = (
    "The chest radiograph demonstrates",
    "This chest X-ray shows",
    "The radiograph reveals",
    "Chest X-ray demonstrates",
    "The image shows",
    "Evaluation of the chest",
)

HARD_NEG_OPERATORS: tuple[str, ...] = (
    "LATERALITY_OR_LOBE_FLIP: flip right<->left or upper<->lower lobe/zone while keeping medical tone authentic",
    "ASSERTION_NEGATION_FLIP: flip one key present finding to explicitly absent, OR turn one key absent finding into clearly present",
    "DIFFERENTIAL_SWAP: substitute one primary pathology with a visually distinct thoracic/radiology pathology (e.g., pleural effusion <-> pneumothorax, cardiomegaly <-> pulmonary nodule, consolidation <-> emphysema)",
    "SEVERITY_AND_STATUS_REVERSAL: invert normal <-> clearly abnormal acute finding (e.g., clear lungs -> multifocal consolidation, or large effusion -> clear costophrenic angles)",
    "ANATOMICAL_COMPARTMENT_SHIFT: move the abnormality to a different anatomical compartment (pleural <-> parenchymal <-> cardiomediastinal)",
)

ES_STYLES: tuple[str, ...] = (
    "informe radiológico hospitalario español estilo PadChest/BIMCV (conciso, terminología médica estándar)",
    "impresión diagnóstica breve de radiología de urgencias en español",
    "descripción sistemática de parénquima pulmonar, silueta cardiomediastínica y pleura en español",
    "resumen clínico directo sin frases introductorias repetitivas en español",
    "nota radiológica sinóptica estilo hospital universitario en español",
    "conclusión radiológica compacta destacando hallazgos positivos y negativos pertinentes en español",
)

PL_STYLES: tuple[str, ...] = (
    "szpitalny opis badania radiologicznego w języku polskim (zwięzły, naturalna terminologia kliniczna)",
    "krótki wniosek radiologiczny z izby przyjęć / SOR po polsku",
    "systematyczny opis miąższu płucnego, sylwetki serca i jam opłucnowych po polsku",
    "bezpośredni opis diagnostyczny bez powtarzalnych zwrotów wstępnych po polsku",
    "opis radiologiczny w stylu pracowni RTG/TK szpitala klinicznego po polsku",
    "zwięzłe podsumowanie radiologiczne z wyraźnym wskazaniem zmian obecnych i wykluczonych po polsku",
)

DELTA_STYLES: tuple[str, ...] = (
    "attending interval-comparison impression (e.g., 'Interval development of...', 'Resolution of prior...')",
    "concise side-by-side clinical comparison without starting with 'Compared to'",
    "follow-up progression/improvement note starting directly with the newly appearing or resolving pathology",
    "emergency follow-up comparison phrasing using terse radiology shorthand",
    "structured longitudinal delta note contrasting baseline vs follow-up status naturally",
    "retrieval-style natural clinical query describing the exact visual change between two exams",
    "differential change description emphasizing both newly emerged and cleared findings",
    "compact radiology addendum stating what changed between the two studies",
)

DELTA_BANNED_OPENERS: tuple[str, ...] = (
    "Compared to the reference",
    "Compared to the prior",
    "In comparison with the previous",
    "Added findings:",
    "The target image shows",
)


def load_env_files() -> None:
    """Populate environment variables from local gitignored .env files if not already set."""
    for env_path in DEFAULT_ENV_PATHS:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def stable_idx(key: str, modulo: int, salt: str = "") -> int:
    digest = hashlib.blake2b(f"{salt}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % modulo


def strip_json_fences(raw: str) -> str:
    text = raw.strip()
    # Strip <think>...</think> blocks if a reasoning model emits them.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def compute_diversity_stats(texts: list[str]) -> dict[str, Any]:
    """Quantify lexical & structural diversity to prove absence of LLM template collapse."""
    clean = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    if not clean:
        return {"count": 0}
    unigrams: Counter[str] = Counter()
    bigrams: Counter[tuple[str, str]] = Counter()
    trigrams: Counter[tuple[str, str, str]] = Counter()
    openers3: Counter[str] = Counter()
    lengths: list[int] = []
    for text in clean:
        toks = re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)
        lengths.append(len(toks))
        unigrams.update(toks)
        if len(toks) >= 2:
            bigrams.update(zip(toks, toks[1:], strict=False))
        if len(toks) >= 3:
            trigrams.update(zip(toks, toks[1:], toks[2:], strict=False))
            openers3[" ".join(toks[:3])] += 1
    lengths.sort()
    n_tok = max(1, sum(unigrams.values()))
    n_bi = max(1, sum(bigrams.values()))
    n_tri = max(1, sum(trigrams.values()))
    return {
        "count": len(clean),
        "unique_strings": len(set(clean)),
        "unique_ratio": round(len(set(clean)) / len(clean), 4),
        "distinct_1": round(len(unigrams) / n_tok, 4),
        "distinct_2": round(len(bigrams) / n_bi, 4),
        "distinct_3": round(len(trigrams) / n_tri, 4),
        "unique_3gram_openers": len(openers3),
        "opener_unique_ratio": round(len(openers3) / len(clean), 4),
        "top5_3gram_openers": openers3.most_common(5),
        "word_len_p10": lengths[len(lengths) // 10],
        "word_len_p50": lengths[len(lengths) // 2],
        "word_len_p90": lengths[min(len(lengths) - 1, (9 * len(lengths)) // 10)],
    }


def build_prompt_for_task(task: str, row: dict[str, Any]) -> tuple[str, str, float]:
    """Return (system_prompt, user_prompt, temperature) tailored for clinical accuracy + high diversity."""
    row_id = str(row.get("id") or row.get("image") or row.get("volume_path") or random.randint(0, 10**9))

    if task == "rex_enrich":
        style = EN_REPORT_STYLES[stable_idx(row_id, len(EN_REPORT_STYLES), "style")]
        banned = EN_BANNED_OPENERS[stable_idx(row_id, len(EN_BANNED_OPENERS), "ban")]
        hn_op = HARD_NEG_OPERATORS[stable_idx(row_id, len(HARD_NEG_OPERATORS), "hn")]
        report = str(row.get("text_long") or row.get("text_short") or "").strip()[:1800]
        sys_p = (
            "You are a board-certified thoracic radiologist performing high-precision clinical NLP extraction "
            "and diverse data augmentation. Output ONLY valid JSON with no markdown or extra text."
        )
        usr_p = (
            f'Analyze this chest X-ray report:\n"""{report}"""\n\n'
            f"Allowed ontology labels (exact spelling): {list(NIH14_ONTOLOGY)}.\n"
            "Rules for extraction:\n"
            "1. `pos_labels`: subset of ontology labels explicitly PRESENT or suspected/possible in the report.\n"
            "2. `neg_labels`: subset of ontology labels EXPLICITLY ABSENT or normal — IMPORTANT: map organ-level "
            "normal statements to their negated labels! Examples: 'normal heart size'/'normal cardiomediastinal "
            "silhouette' -> 'Cardiomegaly' in neg_labels; 'lungs are clear'/'no focal airspace disease' -> "
            "'Atelectasis', 'Consolidation', 'Edema', 'Infiltration', 'Pneumonia' in neg_labels; 'no pleural effusion' "
            "-> 'Effusion'; 'no pneumothorax' -> 'Pneumothorax'; 'no acute cardiopulmonary abnormality' -> all "
            "unmentioned acute findings in neg_labels. Never put the same label in both pos_labels and neg_labels.\n"
            "3. `explicit_normal`: true ONLY if the exam is explicitly normal / no acute or chronic abnormality "
            "AND pos_labels is empty.\n"
            f"4. `text_paraphrase`: rewrite the clinical meaning of this report in the style of: {style}. "
            f"Do NOT start with '{banned}'. Keep 12-45 words, clinically faithful, zero hallucinated findings.\n"
            f"5. `hard_neg_text`: create ONE subtle, medically realistic counterfactual report that contradicts the "
            f"image using operator: {hn_op}. Must sound like a real radiologist report (12-45 words).\n\n"
            "Return JSON strictly matching:\n"
            '{"pos_labels": [...], "neg_labels": [...], "explicit_normal": false, '
            '"text_paraphrase": "...", "hard_neg_text": "..."}'
        )
        # Mild temperature jitter keeps extraction accurate while preventing paraphrase/hard-neg repetition.
        temp = 0.55 + 0.25 * (stable_idx(row_id, 100, "temp") / 100.0)
        return sys_p, usr_p, temp

    if task == "multilingual":
        es_style = ES_STYLES[stable_idx(row_id, len(ES_STYLES), "es")]
        pl_style = PL_STYLES[stable_idx(row_id, len(PL_STYLES), "pl")]
        hn_op = HARD_NEG_OPERATORS[stable_idx(row_id, len(HARD_NEG_OPERATORS), "ml_hn")]
        report = str(row.get("text_long") or row.get("text_short") or "").strip()[:1500]
        modality = str(row.get("modality") or row.get("source") or "radiology")
        sys_p = (
            "You are a senior multilingual radiologist fluent in English, Spanish, and Polish. "
            "Produce natural, authentic hospital radiology reports (never literal robotic translations). "
            "Output ONLY valid JSON."
        )
        usr_p = (
            f'Source {modality} report (EN):\n"""{report}"""\n\n'
            f"1. `text_es`: faithful clinical Spanish report in style: {es_style} (12-60 words).\n"
            f"2. `text_pl`: faithful clinical Polish report in style: {pl_style} (12-60 words).\n"
            f"3. `hard_neg_text_es`: subtle clinical counterfactual in Spanish using {hn_op} (12-45 words).\n"
            f"4. `hard_neg_text_pl`: subtle clinical counterfactual in Polish using {hn_op} (12-45 words).\n\n"
            "Return JSON strictly matching:\n"
            '{"text_es": "...", "text_pl": "...", "hard_neg_text_es": "...", "hard_neg_text_pl": "..."}'
        )
        temp = 0.65 + 0.25 * (stable_idx(row_id, 100, "ml_temp") / 100.0)
        return sys_p, usr_p, temp

    if task == "delta_rich":
        style = DELTA_STYLES[stable_idx(row_id, len(DELTA_STYLES), "dstyle")]
        banned = DELTA_BANNED_OPENERS[stable_idx(row_id, len(DELTA_BANNED_OPENERS), "dban")]
        added = row.get("added_findings") or row.get("added_labels") or []
        removed = row.get("removed_findings") or row.get("removed_labels") or []
        modality = "3D chest CT" if ("volume_a" in row or "volume_a_path" in row) else "chest radiograph"
        sys_p = (
            "You are a thoracic radiologist writing natural, diverse longitudinal comparison sentences "
            "for radiology image-difference retrieval. Output ONLY valid JSON."
        )
        usr_p = (
            f"Modality: {modality}.\n"
            f"From Exam A -> Exam B:\n"
            f"  - Newly present / added in B: {added}\n"
            f"  - Resolved / no longer present in B: {removed}\n\n"
            f"Write TWO strictly antisymmetric natural-language clinical comparison descriptions in style: {style}.\n"
            f"Do NOT start either sentence with '{banned}'. Vary phrasing and sentence structure naturally.\n"
            "1. `delta_text_ab_rich`: describes transition A -> B (added findings appear, removed findings resolve/clear).\n"
            "2. `delta_text_ba_rich`: describes the EXACT REVERSE transition B -> A (removed findings appear, added findings resolve/clear).\n"
            "Keep each 10-32 words, exact clinical fidelity, no hallucinated extra pathologies.\n\n"
            'Return JSON strictly matching: {"delta_text_ab_rich": "...", "delta_text_ba_rich": "..."}'
        )
        temp = 0.72 + 0.23 * (stable_idx(row_id, 100, "dtemp") / 100.0)
        return sys_p, usr_p, temp

    if task == "ct3d_enrich":
        style = EN_REPORT_STYLES[stable_idx(row_id, len(EN_REPORT_STYLES), "ct_style")]
        es_style = ES_STYLES[stable_idx(row_id, len(ES_STYLES), "ct_es")]
        pl_style = PL_STYLES[stable_idx(row_id, len(PL_STYLES), "ct_pl")]
        hn_op = HARD_NEG_OPERATORS[stable_idx(row_id, len(HARD_NEG_OPERATORS), "ct_hn")]
        report = str(row.get("text_long") or row.get("text_short") or "").strip()[:1800]
        pos_labels = row.get("pos_labels") or []
        sys_p = (
            "You are a senior cardiothoracic & body CT/MRI radiologist fluent in EN, ES, and PL. "
            "Output ONLY valid JSON."
        )
        usr_p = (
            f'Source 3D volumetric report (known findings: {pos_labels}):\n"""{report}"""\n\n'
            f"1. `text_paraphrase`: concise volumetric CT/MRI summary in style: {style} (18-65 words). "
            "Preserve nodule/effusion/calcification/organ status faithfully.\n"
            f"2. `hard_neg_text`: subtle clinical counterfactual contradicting a key finding (especially nodule, "
            f"effusion, consolidation, cardiomegaly, or organ pathology) using {hn_op} (15-50 words).\n"
            f"3. `text_es`: natural Spanish clinical summary in style: {es_style} (18-60 words).\n"
            f"4. `text_pl`: natural Polish clinical summary in style: {pl_style} (18-60 words).\n\n"
            'Return JSON strictly matching: {"text_paraphrase": "...", "hard_neg_text": "...", '
            '"text_es": "...", "text_pl": "..."}'
        )
        temp = 0.65 + 0.25 * (stable_idx(row_id, 100, "ct_temp") / 100.0)
        return sys_p, usr_p, temp

    raise ValueError(f"Unknown task: {task}")


def validate_output(task: str, data: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    if task == "rex_enrich":
        valid_set = set(NIH14_ONTOLOGY)
        pos = [x for x in (data.get("pos_labels") or []) if x in valid_set]
        neg = [x for x in (data.get("neg_labels") or []) if x in valid_set and x not in pos]
        para = str(data.get("text_paraphrase") or "").strip()
        hn = str(data.get("hard_neg_text") or "").strip()
        if len(para) < 15 or len(hn) < 15:
            return None
        exp_norm = bool(data.get("explicit_normal", False)) and len(pos) == 0
        return {
            "pos_labels": sorted(set(pos)),
            "neg_labels": sorted(set(neg)),
            "explicit_normal": exp_norm,
            "text_paraphrase": para,
            "hard_neg_text": hn,
        }
    if task == "multilingual":
        out = {
            k: str(data.get(k) or "").strip() for k in ("text_es", "text_pl", "hard_neg_text_es", "hard_neg_text_pl")
        }
        if len(out["text_es"]) < 15 or len(out["text_pl"]) < 15:
            return None
        return out
    if task == "delta_rich":
        ab = str(data.get("delta_text_ab_rich") or "").strip()
        ba = str(data.get("delta_text_ba_rich") or "").strip()
        if len(ab) < 15 or len(ba) < 15 or ab.lower() == ba.lower():
            return None
        return {"delta_text_ab_rich": ab, "delta_text_ba_rich": ba}
    if task == "ct3d_enrich":
        out = {k: str(data.get(k) or "").strip() for k in ("text_paraphrase", "hard_neg_text", "text_es", "text_pl")}
        if any(len(v) < 15 for v in out.values()):
            return None
        return out
    return None


async def probe_models(base_url: str, api_key: str) -> None:
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=30.0) as client:
        resp = await client.get("/models")
        resp.raise_for_status()
        payload = resp.json()
    models = sorted(m.get("id", "") for m in payload.get("data", []))
    logger.info("Found %d models at %s:", len(models), base_url)
    for m in models:
        logger.info("  - %s", m)


async def run_generation(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and args.base_url == DEFAULT_BASE_URL:
        raise RuntimeError(f"Missing API key in env `{args.api_key_env}` (or {DEFAULT_ENV_PATHS[0]}).")
    if not api_key:
        api_key = "local-token"

    in_path = Path(args.input_jsonl)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path = Path(args.stats_json) if args.stats_json else out_path.with_suffix(".stats.json")

    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            if (
                args.source_filter
                and str(r.get("source") or "").lower() not in args.source_filter
                and str(r.get("known_ontology") or "").lower() not in args.source_filter
            ):
                continue
            if "id" not in r:
                r["id"] = str(r.get("image") or r.get("volume_path") or f"row_{idx}")
            rows.append(r)

    if args.shuffle_seed is not None:
        rng = random.Random(args.shuffle_seed)
        rng.shuffle(rows)
    if args.max_rows and args.max_rows > 0:
        rows = rows[: args.max_rows]

    done_ids: set[str] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    with contextlib.suppress(Exception):
                        done_ids.add(str(json.loads(s)["id"]))

    pending = [r for r in rows if str(r["id"]) not in done_ids]
    models_list = [m.strip() for m in (args.models or [args.model]) if m.strip()]
    logger.info(
        "Task=%s models=%s total_selected=%d already_done=%d pending=%d concurrency=%d",
        args.task,
        models_list,
        len(rows),
        len(done_ids),
        len(pending),
        args.concurrency,
    )

    if not pending:
        logger.info("All %d rows already generated in %s.", len(rows), out_path)

    sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    counters: dict[str, Any] = {
        "requests_ok": 0,
        "requests_failed": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "per_model_ok": Counter(),
    }
    t0 = time.monotonic()

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    limits = httpx.Limits(max_connections=args.concurrency + 16, max_keepalive_connections=args.concurrency)

    async def process_one(client: httpx.AsyncClient, row: dict[str, Any], out_handle: Any) -> None:
        sys_p, usr_p, temp = build_prompt_for_task(args.task, row)
        chosen_model = models_list[stable_idx(str(row["id"]), len(models_list), "model")]
        body: dict[str, Any] = {
            "model": chosen_model,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
            ],
            "temperature": round(temp, 3),
            "top_p": 0.92,
            "max_tokens": args.max_tokens,
        }
        if args.json_mode:
            body["response_format"] = {"type": "json_object"}
        if args.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}

        async with sem:
            for attempt in range(args.max_retries):
                try:
                    resp = await client.post("/chat/completions", json=body)
                    if resp.status_code in (429, 500, 502, 503, 504, 529):
                        await asyncio.sleep(min(30.0, (1.8**attempt) + random.random()))
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    usage = payload.get("usage") or {}
                    content = payload["choices"][0]["message"].get("content") or ""
                    parsed = json.loads(strip_json_fences(content))
                    validated = validate_output(args.task, parsed)
                    if validated is None:
                        if attempt + 1 < args.max_retries:
                            body["temperature"] = max(0.3, body["temperature"] - 0.1)
                            continue
                        counters["requests_failed"] += 1
                        return
                    rec = {"id": str(row["id"]), "task": args.task, "model": chosen_model, **validated}
                    async with write_lock:
                        out_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        counters["requests_ok"] += 1
                        counters["per_model_ok"][chosen_model] += 1
                        counters["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                        counters["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                        counters["total_tokens"] += int(usage.get("total_tokens") or 0)
                        if counters["requests_ok"] % 250 == 0:
                            out_handle.flush()
                            dt = time.monotonic() - t0
                            rate = counters["requests_ok"] / max(dt, 1e-3)
                            logger.info(
                                "[%s] ok=%d fail=%d rate=%.1f req/s tokens=%d elapsed=%.0fs",
                                args.task,
                                counters["requests_ok"],
                                counters["requests_failed"],
                                rate,
                                counters["total_tokens"],
                                dt,
                            )
                    return
                except Exception as exc:
                    if attempt + 1 >= args.max_retries:
                        counters["requests_failed"] += 1
                        if counters["requests_failed"] <= 10:
                            logger.warning("Failed id=%s after %d attempts: %s", row["id"], args.max_retries, exc)
                        return
                    await asyncio.sleep(min(20.0, (1.6**attempt) + random.random()))

    if pending:
        with out_path.open("a", encoding="utf-8") as out_handle:
            async with httpx.AsyncClient(
                base_url=args.base_url,
                headers=headers,
                timeout=httpx.Timeout(args.timeout_sec, connect=20.0),
                limits=limits,
            ) as client:
                tasks = [asyncio.create_task(process_one(client, r, out_handle)) for r in pending]
                await asyncio.gather(*tasks)
            out_handle.flush()

    elapsed = time.monotonic() - t0
    # Audit full output file diversity.
    all_recs = []
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    all_recs.append(json.loads(s))

    diversity: dict[str, Any] = {}
    for field in (
        "text_paraphrase",
        "hard_neg_text",
        "text_es",
        "text_pl",
        "delta_text_ab_rich",
        "delta_text_ba_rich",
    ):
        vals = [r[field] for r in all_recs if r.get(field)]
        if vals:
            diversity[field] = compute_diversity_stats(vals)

    stats = {
        "task": args.task,
        "models": models_list,
        "base_url": args.base_url,
        "input_jsonl": str(in_path),
        "output_jsonl": str(out_path),
        "total_output_rows": len(all_recs),
        "run_elapsed_sec": round(elapsed, 2),
        "requests_ok": counters["requests_ok"],
        "requests_failed": counters["requests_failed"],
        "prompt_tokens": counters["prompt_tokens"],
        "completion_tokens": counters["completion_tokens"],
        "total_tokens": counters["total_tokens"],
        "per_model_ok": dict(counters["per_model_ok"]),
        "diversity": diversity,
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Done! Wrote %d total rows to %s; stats -> %s", len(all_recs), out_path, stats_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    load_env_files()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="List available models on the API endpoint and exit.")
    parser.add_argument("--base-url", default=os.environ.get("NEBIUS_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    parser.add_argument("--model", default="")
    parser.add_argument(
        "--models", nargs="+", default=None, help="Multiple frontier models for cross-model diversity."
    )
    parser.add_argument(
        "--task", choices=("rex_enrich", "multilingual", "delta_rich", "ct3d_enrich"), default="rex_enrich"
    )
    parser.add_argument("--input-jsonl", default="")
    parser.add_argument("--output-jsonl", default="")
    parser.add_argument("--stats-json", default="")
    parser.add_argument(
        "--source-filter", nargs="*", default=None, help="Optional lowercase source/ontology whitelist."
    )
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=90.0)
    parser.add_argument("--json-mode", action="store_true", help="Pass response_format={type: json_object}.")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass chat_template_kwargs={enable_thinking: False} for hybrid reasoning models.",
    )
    args = parser.parse_args()

    if args.source_filter:
        args.source_filter = {s.lower() for s in args.source_filter}

    if args.probe:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Set {args.api_key_env} or save it in {DEFAULT_ENV_PATHS[0]} first.")
        asyncio.run(probe_models(args.base_url, api_key))
        return

    if (not args.model and not args.models) or not args.input_jsonl or not args.output_jsonl:
        parser.error("--model/--models, --input-jsonl, and --output-jsonl are required unless --probe is used.")

    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
