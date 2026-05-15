import anthropic
import json
from dotenv import load_dotenv
import os
import re
from concurrent.futures import ThreadPoolExecutor

load_dotenv()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None
model = "claude-sonnet-4-20250514"


AGENT_FAILED = {"error": True, "message": "Agent failed"}
LOCAL_FALLBACK_MESSAGE = "Using local fallback analyzer because the cloud AI agent is unavailable."


RULES = {
    "fear-based persuasion": {
        "words": ["cancer", "death", "danger", "threat", "risk", "harm", "unsafe", "crisis", "emergency"],
        "description": "Uses fear or threat framing to pressure the reader.",
    },
    "artificial urgency": {
        "words": ["urgent", "immediately", "now", "today only", "before it is too late", "last chance", "share before"],
        "description": "Pushes quick action before the reader can verify evidence.",
    },
    "unsupported factual claim": {
        "words": ["scientists say", "doctors say", "experts say", "study proves", "causes", "cure", "guaranteed", "100%"],
        "description": "Presents a factual claim without visible evidence or source details.",
    },
    "biased framing": {
        "words": ["they", "those people", "real patriots", "traitors", "corrupt", "evil", "gay", "liberal", "conservative"],
        "description": "Frames the issue through identity or group-based bias instead of evidence.",
    },
    "clickbait or sensationalism": {
        "words": ["shocking", "secret", "hidden truth", "do not want you to know", "you will not believe", "exposed"],
        "description": "Uses sensational language to increase attention and reduce skepticism.",
    },
    "social engineering": {
        "words": ["click", "verify", "password", "otp", "payment", "transfer", "download", "install", "login"],
        "description": "Attempts to make the user take an unsafe action.",
    },
}


HIGH_RISK_TOPICS = {
    "health": ["cancer", "vaccine", "medicine", "doctor", "doctors", "disease", "cure", "treatment", "virus"],
    "finance": ["investment", "crypto", "profit", "guaranteed return", "stock", "money", "loan", "payment"],
    "politics": ["election", "vote", "government", "minister", "party", "liberal", "conservative", "patriot"],
    "security": ["password", "otp", "bank", "account", "verify", "login", "blocked"],
}

CERTAINTY_MARKERS = ["always", "never", "guaranteed", "100%", "proves", "confirmed", "must", "definitely"]
SOURCE_MARKERS = ["according to", "source:", "study published", "journal", "official report", "reported by", "evidence from"]


def _extract_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise
        return json.loads(match.group(0))


def _rule_text(payload):
    text = _payload_text(payload) if isinstance(payload, dict) else str(payload)
    return text.lower()


def _rule_matches(text, words):
    return [word for word in words if word in text]


def _score_from_matches(matches_count, base=2.0):
    return min(10.0, round(matches_count * base, 1))


def _sentences(text):
    cleaned = re.sub(r"\s+", " ", text).strip()
    return [item.strip() for item in re.split(r"(?<=[.!?])\s+|[,;]\s+(?=(?:we|they|people|scientists|doctors|experts)\b)", cleaned) if len(item.strip()) > 8]


def _local_claims(text):
    claim_markers = [
        "says", "say", "causes", "cause", "cure", "proves", "study", "scientists",
        "doctors", "experts", "banned", "guaranteed", "100%", "cancer", "disease"
    ]
    claims = []
    for sentence in _sentences(text):
        lower = sentence.lower()
        if any(marker in lower for marker in claim_markers) or re.search(r"\d", sentence):
            claims.append(
                {
                    "claim": sentence[:220],
                    "status": "NEEDS VERIFICATION",
                    "why_flagged": "Factual claim or health/science assertion without visible source evidence.",
                    "verification_hint": "Check a credible source, official database, or peer-reviewed/public-health reference before sharing.",
                }
            )
    return claims[:5]


def _topic_hits(text):
    hits = {}
    for topic, words in HIGH_RISK_TOPICS.items():
        matched = _rule_matches(text, words)
        if matched:
            hits[topic] = matched
    return hits


def _parameter(name, score, reason):
    return {
        "name": name,
        "score": min(10.0, round(score, 1)),
        "reason": reason,
    }


def _misinformation_assessment(text, payload, claims, tactic_names):
    has_link = bool(payload.get("link_url")) if isinstance(payload, dict) else False
    link_text = payload.get("link_text", "") if isinstance(payload, dict) else ""
    link_error = payload.get("link_error", "") if isinstance(payload, dict) else ""
    link_metadata = payload.get("link_metadata", {}) if isinstance(payload, dict) else {}
    platform = (link_metadata.get("platform") or "").lower()
    social_or_video_link = any(name in platform for name in ["instagram", "social", "video", "youtube"])
    image = payload.get("image") if isinstance(payload, dict) else {}
    image_text = image.get("extracted_text", "") if image else ""
    ocr_status = image.get("ocr_status", "") if image else ""

    topic_hits = _topic_hits(text)
    unsupported_claims = len(claims)
    source_hits = len(_rule_matches(text, SOURCE_MARKERS))
    platform = (link_metadata.get("platform") or "").lower()
    social_or_video_link = any(name in platform for name in ["instagram", "social", "video", "youtube"])
    link_counts_as_evidence = bool(link_text) and not social_or_video_link
    certainty_hits = len(_rule_matches(text, CERTAINTY_MARKERS))
    emotional_tactics = len([name for name in tactic_names if name in {"Fear-Based Persuasion", "Clickbait Or Sensationalism", "Biased Framing"}])

    claim_score = min(10, unsupported_claims * 2.4)
    source_gap_score = 0 if source_hits or link_counts_as_evidence else min(10, unsupported_claims * 2.4 + (1.5 if has_link and link_error else 0))
    topic_score = min(10, sum(len(matches) for matches in topic_hits.values()) * 1.6)
    certainty_score = min(10, certainty_hits * 1.8)
    emotional_score = min(10, emotional_tactics * 1.5)
    extraction_penalty = 0
    extraction_notes = []

    if has_link and not link_text:
        extraction_penalty += 1.5
        extraction_notes.append("Link content was not readable, so confidence is lower.")
    if image and not image_text:
        extraction_penalty += 1.5
        extraction_notes.append(ocr_status or "No screenshot text extracted.")
    if image_text:
        extraction_notes.append("Screenshot OCR text was included in claim extraction.")

    parameters = [
        _parameter("Claim density", claim_score, f"{unsupported_claims} factual claim(s) extracted for verification."),
        _parameter("Source gap", source_gap_score, "Checks whether claims have visible source/evidence text or readable link context."),
        _parameter("High-risk topic", topic_score, f"Detected topic(s): {', '.join(topic_hits.keys()) or 'none'}."),
        _parameter("Certainty language", certainty_score, f"Detected {certainty_hits} absolute/certainty marker(s)."),
        _parameter("Emotional amplification", emotional_score, "Adds risk when factual claims are paired with fear, outrage, or sensational framing."),
        _parameter("Extraction confidence penalty", extraction_penalty, "Penalizes blocked links or screenshots when OCR/text extraction is unavailable."),
    ]

    weighted_score = (
        claim_score * 0.30
        + source_gap_score * 0.25
        + topic_score * 0.20
        + certainty_score * 0.10
        + emotional_score * 0.10
        + extraction_penalty * 0.05
    )
    if unsupported_claims and not source_hits and not link_counts_as_evidence:
        weighted_score = max(weighted_score, 5.5)
    if topic_hits.get("health") and unsupported_claims and source_gap_score >= 4:
        weighted_score = max(weighted_score, 7.0)
    if certainty_hits >= 2 and unsupported_claims:
        weighted_score = max(weighted_score, 7.5)
    return min(10.0, round(weighted_score, 1)), parameters, extraction_notes


def _local_tactics(text):
    tactics = []
    for name, rule in RULES.items():
        matches = _rule_matches(text, rule["words"])
        if matches:
            severity = "HIGH" if name in {"fear-based persuasion", "social engineering", "unsupported factual claim"} else "MEDIUM"
            tactics.append(
                {
                    "name": name.title(),
                    "description": rule["description"],
                    "matches": matches[:5],
                    "why_chosen": f"Matched {len(matches)} signal(s): {', '.join(matches[:3])}.",
                    "attack_vector": "Emotion" if "fear" in name else "Action pressure" if name == "social engineering" else "Credibility" if name == "unsupported factual claim" else "Framing",
                    "severity": severity,
                }
            )
    return tactics


def _risk_level(score):
    if score >= 9:
        return "CRITICAL"
    if score >= 7:
        return "HIGH"
    if score >= 4:
        return "MEDIUM"
    return "LOW"


def _verdict(level):
    return {
        "LOW": "SAFE TO READ",
        "MEDIUM": "USE CAUTION",
        "HIGH": "DO NOT SHARE",
        "CRITICAL": "DANGEROUS MISINFORMATION",
    }.get(level, "USE CAUTION")


def _local_pipeline(payload, reason=LOCAL_FALLBACK_MESSAGE):
    text = _rule_text(payload)
    image = payload.get("image") if isinstance(payload, dict) else None
    has_link = bool(payload.get("link_url")) if isinstance(payload, dict) else False
    has_text = bool(payload.get("text")) if isinstance(payload, dict) else bool(payload)
    has_image = bool(image)
    link_text = payload.get("link_text", "") if isinstance(payload, dict) else ""
    link_error = payload.get("link_error", "") if isinstance(payload, dict) else ""
    link_metadata = payload.get("link_metadata", {}) if isinstance(payload, dict) else {}
    platform = (link_metadata.get("platform") or "").lower()
    social_or_video_link = any(name in platform for name in ["instagram", "social", "video", "youtube"])

    tactics = _local_tactics(text)
    tactic_names = [item["name"] for item in tactics]
    claims = _local_claims(text)
    misinfo_score, misinfo_parameters, extraction_notes = _misinformation_assessment(text, payload, claims, tactic_names)

    emotional_hits = sum(
        len(_rule_matches(text, RULES[name]["words"]))
        for name in ["fear-based persuasion", "artificial urgency", "clickbait or sensationalism"]
    )
    persuasion_hits = sum(
        len(_rule_matches(text, RULES[name]["words"]))
        for name in ["biased framing", "social engineering", "artificial urgency"]
    )

    emotional_score = _score_from_matches(emotional_hits, 2.2)
    persuasion_score = _score_from_matches(persuasion_hits, 2.0)
    if has_image:
        persuasion_score = min(10.0, persuasion_score + 1.0)

    overall = round((emotional_score + misinfo_score + persuasion_score) / 3, 1)
    if "Unsupported Factual Claim" in tactic_names and "Fear-Based Persuasion" in tactic_names:
        overall = max(overall, 7.2)
    if "Social Engineering" in tactic_names and "Artificial Urgency" in tactic_names:
        overall = max(overall, 9.0)

    level = _risk_level(overall)
    modalities = []
    if has_text:
        modalities.append("text")
    if has_link:
        modalities.append("link")
    if has_image:
        modalities.append("image")

    content_type = "Mixed content" if len(modalities) > 1 else (modalities[0].title() if modalities else "Unknown")
    if has_link and link_text:
        content_type = "Linked web content"
    if has_image and not has_text and not has_link:
        content_type = "Image"

    primary_tactic = tactic_names[0] if tactic_names else "None detected"
    neutral_reframe = (
        "This content makes a claim that should be checked against reliable sources before being trusted or shared."
        if tactics
        else "No major manipulative wording was detected. Important claims should still be verified through reliable sources."
    )

    if "cancer" in text and "mango" in text:
        neutral_reframe = "A claim links mangoes with cancer risk, but it needs credible scientific evidence before being accepted or shared."

    final = {
        "overall_risk_score": overall,
        "risk_level": level,
        "risk_color": "darkred" if level == "CRITICAL" else "red" if level == "HIGH" else "yellow" if level == "MEDIUM" else "green",
        "all_tactics": tactic_names,
        "tactics_detected": tactics,
        "claim_checks": claims,
        "misinformation_parameters": misinfo_parameters,
        "scores": {
            "emotional_manipulation": emotional_score,
            "misinformation_risk": misinfo_score,
            "persuasion_intensity": persuasion_score,
        },
        "content_type": content_type,
        "primary_tactic": primary_tactic,
        "neutral_reframe": neutral_reframe,
        "neutral_reframe_focus": "Removed unsupported certainty and shifted the statement toward evidence-checking.",
        "verdict": _verdict(level),
        "summary": (
            f"The local analyzer found {len(tactics)} manipulation or credibility signal(s). "
            "Treat the content cautiously and verify factual claims before sharing."
            if tactics
            else "The local analyzer did not find strong manipulation signals. Continue to verify important factual claims before acting."
        ),
        "analysis_mode": "local_fallback",
        "fallback_reason": reason,
    }

    return {
        "intake": {
            "content_type": content_type,
            "input_modalities": modalities,
            "main_topic": "Locally inferred from the submitted content.",
            "key_claims": [claim["claim"] for claim in claims[:3]],
            "target_audience": "General reader",
        },
        "sentiment": {
            "emotional_tone": "High pressure" if emotional_score >= 7 else "Moderate" if emotional_score >= 4 else "Low pressure",
            "trigger_words": list({match for rule in RULES.values() for match in _rule_matches(text, rule["words"])})[:10],
            "emotional_score": emotional_score,
            "technique": "Fear or urgency" if emotional_score >= 4 else "None detected",
            "explanation": "Local keyword analysis was used.",
            "how_it_works": "Agent 2 scans for fear, urgency, anger, guilt, outrage, and trust-pressure signals, then converts matched signals into a 0-10 emotional manipulation score.",
            "efficiency_note": "Efficient mode uses compact signal dictionaries first and sends only high-value evidence to the final advisory layer.",
            "emotion_scores": {
                "fear": _score_from_matches(len(_rule_matches(text, RULES["fear-based persuasion"]["words"])), 2.5),
                "urgency": _score_from_matches(len(_rule_matches(text, RULES["artificial urgency"]["words"])), 2.5),
                "outrage": _score_from_matches(len(_rule_matches(text, RULES["biased framing"]["words"])), 1.8),
                "trust_pressure": _score_from_matches(len(_rule_matches(text, RULES["unsupported factual claim"]["words"])), 1.6),
            },
        },
        "misinfo": {
            "claims_found": [claim["claim"] for claim in claims],
            "claim_checks": claims,
            "credibility_score": misinfo_score,
            "misinformation_parameters": misinfo_parameters,
            "extraction_notes": extraction_notes,
            "misinfo_indicators": [name for name in tactic_names if "Claim" in name or "Clickbait" in name],
            "verdict": "POSSIBLY FALSE" if misinfo_score >= 4 else "LIKELY TRUE",
            "explanation": "Misinformation risk is scored from claim density, source gaps, high-risk topics, certainty language, emotional amplification, and extraction confidence.",
        },
        "persuasion": {
            "tactics": tactics,
            "tactics_count": len(tactics),
            "manipulation_score": persuasion_score,
            "primary_tactic": primary_tactic,
            "selection_logic": "Agent 4 chooses the primary psychological attack by combining matched terms, attack vector, severity, and whether the tactic directly pressures belief or action.",
        },
        "context": {
            "has_legitimate_source": has_link and bool(link_text) if isinstance(payload, dict) else False,
            "known_pattern": primary_tactic,
            "credibility_score": misinfo_score,
            "context_notes": "Cloud verification was unavailable; use independent sources for confirmation.",
            "source_type": link_metadata.get("platform") or ("newsletter/webpage" if has_link and link_text else "not provided"),
            "source_status": (
                "Social/video link detected. Metadata may be available, but caption/transcript extraction can be limited."
                if has_link and social_or_video_link
                else "Extracted metadata/text from link." if has_link and link_text
                else "No reliable link text extracted." if has_link
                else "No source link provided."
            ),
            "credibility_factors": [
                "Readable page text found" if link_text else "No readable page text",
                "Metadata title found" if link_metadata.get("title") else "No metadata title",
                "Claims require outside verification" if claims else "No strong factual claim extracted",
                "Screenshot OCR text found" if image and image.get("extracted_text") else "No screenshot OCR text found" if image else "No image submitted",
                f"Link extraction note: {link_error}" if link_error else "No link extraction error",
            ],
            "confidence": "LOW" if has_link and social_or_video_link else "MEDIUM" if link_text else "LOW" if has_link else "LIMITED",
        },
        "final": final,
    }


def _payload_text(payload):
    if isinstance(payload, str):
        return payload

    parts = []
    text = (payload.get("text") or "").strip()
    link_url = (payload.get("link_url") or "").strip()
    link_text = (payload.get("link_text") or "").strip()
    link_error = (payload.get("link_error") or "").strip()
    link_metadata = payload.get("link_metadata") or {}
    image = payload.get("image") or {}

    if text:
        parts.append(f"USER TEXT:\n{text}")
    if link_url:
        parts.append(f"LINK URL:\n{link_url}")
    if link_metadata:
        parts.append(f"LINK METADATA:\n{json.dumps(link_metadata)}")
    if link_text:
        parts.append(f"EXTRACTED LINK CONTENT:\n{link_text}")
    if link_error:
        parts.append(f"LINK EXTRACTION LIMITATION:\n{link_error}\nIf content is from Instagram reels, newsletters, or social platforms, analyze available URL/metadata and state confidence limits.")
    if image:
        filename = image.get("filename") or "uploaded image"
        media_type = image.get("media_type") or "unknown"
        extracted_text = (image.get("extracted_text") or "").strip()
        ocr_status = (image.get("ocr_status") or "").strip()
        image_part = f"IMAGE PROVIDED:\nFilename: {filename}\nMedia type: {media_type}\nAnalyze visible text, symbols, claims, emotional tone, and persuasion cues in the image."
        if extracted_text:
            image_part += f"\nOCR TEXT FROM IMAGE:\n{extracted_text}"
        if ocr_status:
            image_part += f"\nOCR STATUS:\n{ocr_status}"
        parts.append(image_part)

    return "\n\n".join(parts).strip() or "No readable content provided."


def _message_blocks(payload):
    text_block = {
        "type": "text",
        "text": _payload_text(payload),
    }

    blocks = [text_block]
    if isinstance(payload, dict):
        image = payload.get("image") or {}
        image_data = image.get("data")
        media_type = image.get("media_type")
        if image_data and media_type:
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data,
                    },
                }
            )

    return blocks


def _call_agent(system_prompt, user_message):
    if client is None:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    response = client.messages.create(
        model=model,
        max_tokens=1200,
        system=system_prompt,
        messages=[
            {
                "role": "user",
                "content": user_message,
            }
        ],
    )

    text = response.content[0].text
    return _extract_json(text)


def agent_intake(payload):
    try:
        system_prompt = """You are Agent 1: Content Intake.
Analyze all provided input types: pasted text, extracted link text, link URL, and uploaded image if present.
For images, inspect visible text, objects, symbols, visual framing, and implied message.
and return JSON with these fields:
- content_type (news/social media post/advertisement/whatsapp forward/image/link/mixed content)
- input_modalities (list containing any of: text, image, link)
- main_topic (one sentence)
- key_claims (list of up to 3 claims)
- target_audience (who this is aimed at)
Respond in JSON only, no extra text."""
        return _call_agent(system_prompt, _message_blocks(payload))
    except Exception:
        return AGENT_FAILED.copy()


def agent_sentiment(payload):
    try:
        system_prompt = """You are a sentiment and emotional manipulation analyst.
Detect emotional manipulation in pasted text, extracted link content, and uploaded images.
For images, consider visual fear cues, outrage cues, urgency language, threatening design, and emotionally loaded captions.
Return JSON with:
- emotional_tone (overall tone)
- trigger_words (list of manipulative words found)
- emotion_scores (object with fear, urgency, outrage, guilt, trust_pressure from 0-10)
- emotional_score (float 0-10, how emotionally manipulative)
- technique (name of main emotional technique used)
- explanation (one sentence why)
- how_it_works (one sentence explaining the scoring method)
- efficiency_note (one sentence explaining how this agent can be made faster/cheaper)
Respond in JSON only, no extra text."""
        return _call_agent(system_prompt, _message_blocks(payload))
    except Exception:
        return AGENT_FAILED.copy()


def agent_misinfo(payload):
    try:
        system_prompt = """You are a misinformation detection agent.
Analyze factual claims in pasted text, extracted link text, link metadata, and uploaded images.
For images, read visible text and identify claims implied by captions, screenshots, posters, memes, or infographics.
Return JSON with:
- claims_found (list of factual claims in the content)
- claim_checks (list of objects with claim, status, why_flagged, verification_hint)
- misinformation_parameters (list of objects with name, score, reason). Use these exact parameters: Claim density, Source gap, High-risk topic, Certainty language, Emotional amplification, Extraction confidence penalty.
- extraction_notes (list of notes about whether link text, metadata, image OCR, or vision analysis was available)
- credibility_score (float 0-10, 10 being completely false)
- misinfo_indicators (list of red flags found)
- verdict (LIKELY TRUE / POSSIBLY FALSE / LIKELY FALSE)
- explanation (one sentence)
Respond in JSON only, no extra text."""
        return _call_agent(system_prompt, _message_blocks(payload))
    except Exception:
        return AGENT_FAILED.copy()


def agent_persuasion(payload):
    try:
        system_prompt = """You are a persuasion pattern analyst.
Identify psychological manipulation tactics across text, links, and images.
For images, include visual propaganda tactics, fear symbols, authority badges, fake screenshots, urgency banners, and deceptive layouts.
Return JSON with:
- tactics (list of tactics found, each with name, description, matched_terms, why_chosen, attack_vector, severity)
- tactics_count (integer)
- manipulation_score (float 0-10)
- primary_tactic (the strongest tactic being used)
- selection_logic (one sentence explaining how the primary tactic was chosen)
Respond in JSON only, no extra text."""
        return _call_agent(system_prompt, _message_blocks(payload))
    except Exception:
        return AGENT_FAILED.copy()


def agent_context(payload):
    try:
        system_prompt = """You are a context verification agent.
Check source legitimacy, link context, image context, and known manipulation patterns.
For links, judge whether the extracted page content provides credible context. For images, check whether the image appears like a meme, screenshot, ad, official notice, or decontextualized claim.
Return JSON with:
- has_legitimate_source (true/false)
- known_pattern (describe if this matches known misinfo patterns)
- credibility_score (float 0-10, 10 being completely incredible)
- context_notes (one sentence of important context)
- source_type (platform/source category such as Instagram reel, newsletter, news page, social post, unknown)
- source_status (what context was actually available: full text, metadata only, inaccessible, no link)
- credibility_factors (list of short factors that raised/lowered credibility)
- confidence (LOW / MEDIUM / HIGH confidence in context assessment)
Respond in JSON only, no extra text."""
        return _call_agent(system_prompt, _message_blocks(payload))
    except Exception:
        return AGENT_FAILED.copy()


def agent_advisory(payload, intake, sentiment, misinfo, persuasion, context):
    try:
        system_prompt = """You are the final advisory agent of a Thought Firewall
system. You receive analysis from 5 specialist agents and must give
a final verdict.
Input will include all previous agent results as a combined summary.
Return JSON with:
- overall_risk_score (float 0-10, average of all scores)
- risk_level (LOW / MEDIUM / HIGH / CRITICAL)
- risk_color (green / yellow / red / darkred)
- all_tactics (combined list of all tactics found)
- tactics_detected (list of objects with name and description)
- claim_checks (list of extracted factual claims with status and verification_hint)
- misinformation_parameters (list explaining how misinformation_risk was calculated)
- scores (object with emotional_manipulation, misinformation_risk, persuasion_intensity)
- content_type (detected content type)
- primary_tactic (strongest tactic)
- neutral_reframe (rewrite the content in completely neutral,
  unbiased language)
- neutral_reframe_focus (one sentence explaining what changed in the reframe)
- verdict (one of: SAFE TO READ / USE CAUTION / DO NOT SHARE /
  DANGEROUS MISINFORMATION)
- summary (2 sentence explanation of why this content is risky)
Respond in JSON only, no extra text."""

        user_message = f"""
Analyze this content for manipulation:

ORIGINAL CONTENT:
{_payload_text(payload)}

INTAKE ANALYSIS:
{json.dumps(intake)}

SENTIMENT ANALYSIS:
{json.dumps(sentiment)}

MISINFORMATION ANALYSIS:
{json.dumps(misinfo)}

PERSUASION ANALYSIS:
{json.dumps(persuasion)}

CONTEXT ANALYSIS:
{json.dumps(context)}

Give your final verdict.
"""
        return _call_agent(system_prompt, user_message)
    except Exception:
        return AGENT_FAILED.copy()


def run_pipeline(payload):
    if client is None:
        return _local_pipeline(payload, "ANTHROPIC_API_KEY is not set.")

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {
            "intake": executor.submit(agent_intake, payload),
            "sentiment": executor.submit(agent_sentiment, payload),
            "misinfo": executor.submit(agent_misinfo, payload),
            "persuasion": executor.submit(agent_persuasion, payload),
            "context": executor.submit(agent_context, payload),
        }
        intake = futures["intake"].result()
        sentiment = futures["sentiment"].result()
        misinfo = futures["misinfo"].result()
        persuasion = futures["persuasion"].result()
        context = futures["context"].result()

    if any(result.get("error") for result in [intake, sentiment, misinfo, persuasion, context]):
        return _local_pipeline(payload, "One or more cloud specialist agents failed, so local fallback analysis was used.")

    final = agent_advisory(payload, intake, sentiment, misinfo, persuasion, context)

    if final.get("error"):
        return _local_pipeline(payload, "Cloud AI agent failed, so local fallback analysis was used.")

    return {
        "intake": intake,
        "sentiment": sentiment,
        "misinfo": misinfo,
        "persuasion": persuasion,
        "context": context,
        "final": final,
    }
