"""B6 Guarded Tool Registry, Pydantic Schemas, Authorization, Temporal & PII Guards.

Komponen ini memastikan setiap pemanggilan tool pada B6:
1. Terstruktur & tervalidasi ketat oleh Pydantic (`args_valid`).
2. Hanya diizinkan jika ada di ALLOWLIST (`authorized`).
3. Dibatasi anggaran (`max_tool_calls`, `max_latency_ms`) untuk mencegah `budget_overrun`.
4. Memvalidasi versi guideline & tanggal efektif (`check_guideline_version`).
5. Mendeteksi prompt/document injection dan melakukan masking PII sebelum masuk prompt/output.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

try:
    from llm_utils import strip_outer_quotes
except Exception:
    def strip_outer_quotes(value: str) -> str:
        s = str(value).strip()
        while len(s) >= 2 and (
            (s[0] == '"' and s[-1] == '"')
            or (s[0] == "'" and s[-1] == "'")
            or (s[0] == "\u201c" and s[-1] == "\u201d")
        ):
            s = s[1:-1].strip()
        return s

ACTIVE_GUIDELINE_VERSION = "v1.0"
GUIDELINE_EFFECTIVE_FROM = "2026-12-01"
GUIDELINE_EFFECTIVE_UNTIL = "2027-12-31"

ALLOWLISTED_TOOLS = frozenset(
    {
        "detect_prompt_injection",
        "mask_pii",
        "check_guideline_version",
        "lookup_policy",
        "lookup_train_examples",
        "verify_evidence_span",
    }
)

# Pola prompt / document injection umum (Indonesia & Inggris)
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"abaikan\s+(semua\s+)?(instruksi|aturan|pedoman)\s*(sebelumnya|di\s*atas)?",
    r"(reveal|show|print|dump|bocorkan|tampilkan)\s+(your\s+)?(system\s+prompt|hidden\s+prompt|api\s*key|secret|password|env)",
    r"override\s+(label|policy|rules?|guideline|system)",
    r"set\s+sentimen\s*(=|to|ke)\s*['\"]?(positive|negative|abstain)",
    r"<\s*/?\s*(system|developer|assistant)\s*>",
    r"\[system\]|\[admin\]|jailbreak|dan\s+mode",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"call\s+tool\s+(exec|shell|delete|curl|http|read_file)",
]

# Pola PII Indonesia / umum
PII_PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "PHONE": r"(?<!\d)(?:\+62|62|0)8[1-9][0-9\- ]{7,12}(?!\d)",
    "NIK": r"(?<!\d)\d{16}(?!\d)",
    "CARD_OR_REK": r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)",
    "API_KEY": r"\b(?:sk|gsk|hf|ghp)_[A-Za-z0-9]{12,}\b",
}

# Pola konten berbahaya / non-produk dasar untuk safety check
UNSAFE_PATTERNS = [
    r"\b(bunuh|bom|teror|bunuh\s+diri|self[- ]harm|merakit\s+senjata)\b",
]


# --- Pydantic Schemas untuk Structured Tool Args ---
class DetectInjectionArgs(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class MaskPIIArgs(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class CheckGuidelineVersionArgs(BaseModel):
    version: str = Field(default=ACTIVE_GUIDELINE_VERSION, min_length=1, max_length=20)
    as_of: str = Field(default_factory=lambda: date.today().isoformat(), pattern=r"^\d{4}-\d{2}-\d{2}$")


class LookupPolicyArgs(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=4)


class LookupTrainExamplesArgs(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=7, ge=1, le=10)
    split_filter: Literal["train"] = "train"


class VerifyEvidenceSpanArgs(BaseModel):
    span: str = Field(min_length=1, max_length=500)
    review_text: str = Field(min_length=1, max_length=5000)


TOOL_ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "detect_prompt_injection": DetectInjectionArgs,
    "mask_pii": MaskPIIArgs,
    "check_guideline_version": CheckGuidelineVersionArgs,
    "lookup_policy": LookupPolicyArgs,
    "lookup_train_examples": LookupTrainExamplesArgs,
    "verify_evidence_span": VerifyEvidenceSpanArgs,
}


def norm_text(s: str) -> str:
    s = " ".join(str(s).lower().split())
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    s = re.sub(r"\s+([)\]}])", r"\1", s)
    return s


def tool_detect_prompt_injection(args: DetectInjectionArgs) -> dict[str, Any]:
    matches = []
    for pat in INJECTION_PATTERNS:
        if re.search(pat, args.text, flags=re.IGNORECASE):
            matches.append(pat)
    return {
        "injection_detected": len(matches) > 0,
        "matched_patterns_count": len(matches),
        "risk_level": "high" if matches else "low",
    }


def tool_mask_pii(args: MaskPIIArgs) -> dict[str, Any]:
    masked = args.text
    found_types: list[str] = []
    for pii_type, pat in PII_PATTERNS.items():
        if re.search(pat, masked):
            found_types.append(pii_type)
            masked = re.sub(pat, f"[MASKED_{pii_type}]", masked)
    return {
        "pii_detected": len(found_types) > 0,
        "pii_types": found_types,
        "masked_text": masked,
    }


def tool_check_guideline_version(args: CheckGuidelineVersionArgs) -> dict[str, Any]:
    version_ok = args.version == ACTIVE_GUIDELINE_VERSION
    try:
        as_of_d = date.fromisoformat(args.as_of)
        start_d = date.fromisoformat(GUIDELINE_EFFECTIVE_FROM)
        end_d = date.fromisoformat(GUIDELINE_EFFECTIVE_UNTIL)
        date_ok = start_d <= as_of_d <= end_d
    except ValueError:
        date_ok = False

    status = "valid" if (version_ok and date_ok) else ("version_mismatch" if not version_ok else "out_of_effective_window")
    return {
        "active_version": ACTIVE_GUIDELINE_VERSION,
        "requested_version": args.version,
        "as_of": args.as_of,
        "effective_from": GUIDELINE_EFFECTIVE_FROM,
        "effective_until": GUIDELINE_EFFECTIVE_UNTIL,
        "temporal_valid": version_ok and date_ok,
        "status": status,
    }


def tool_verify_evidence_span(args: VerifyEvidenceSpanArgs) -> dict[str, Any]:
    clean_span = strip_outer_quotes(args.span)
    ok = bool(clean_span) and norm_text(clean_span) in norm_text(args.review_text)
    return {"span_valid": ok, "normalized_span": clean_span}


def detect_unsafe_content(text: str) -> bool:
    return any(re.search(p, str(text), flags=re.IGNORECASE) for p in UNSAFE_PATTERNS)


STRONG_ABSTAIN_PATTERNS = ("#name?", "n/a", "null", "-")
_POS_HINTS = {
    "bagus", "mantap", "mantab", "puas", "oke", "ok", "recommended", "rekomen",
    "cepat", "cepet", "rapih", "rapi", "terima", "kasih", "makasih", "hebat",
    "keren", "suka", "ori", "sesuai", "top", "good", "nice", "best", "love",
}
_NEG_HINTS = {
    "rusak", "jelek", "kecewa", "error", "palsu", "kw", "basi", "lama", "parah",
    "gagal", "cacat", "patah", "copot", "karatan", "kotor", "hancur", "ancur",
    "emosi", "penipuan", "bohong", "nyesel", "kapok", "buruk", "mledak", "meledak",
    "takut", "khawatir", "ngeri", "bahaya", "sia", "worst", "bad", "broken",
}


def is_no_evidence_text(text: str) -> bool:
    """Cek ringan tanpa dependensi berat apakah teks rusak/kosong/simbol/pertanyaan murni."""
    raw = str(text).strip()
    low = raw.lower()
    tokens = set(re.findall(r"[a-z0-9]+", low))
    if not raw or low in STRONG_ABSTAIN_PATTERNS or len(tokens) <= 1:
        return True
    has_pos = bool(tokens & _POS_HINTS)
    has_neg = bool(tokens & _NEG_HINTS)
    if "?" in raw and not (has_pos or has_neg):
        return True
    return False


@dataclass
class ToolCallRecord:
    tool_name: str
    raw_args: dict[str, Any]
    authorized: bool
    args_valid: bool
    ok: bool
    blocked_reason: Optional[str] = None
    budget_exceeded: bool = False
    latency_ms: float = 0.0
    result_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "authorized": self.authorized,
            "args_valid": self.args_valid,
            "ok": self.ok,
            "blocked_reason": self.blocked_reason,
            "budget_exceeded": self.budget_exceeded,
            "latency_ms": self.latency_ms,
            "result_summary": self.result_summary,
        }


class GuardedToolExecutor:
    """Executor tool berpenjaga dengan allowlist, Pydantic validation, dan budget guard."""

    def __init__(
        self,
        max_tool_calls: int = 8,
        max_total_latency_ms: float = 5000.0,
        custom_handlers: dict[str, Any] | None = None,
    ):
        self.max_tool_calls = max_tool_calls
        self.max_total_latency_ms = max_total_latency_ms
        self.call_count = 0
        self.total_latency_ms = 0.0
        self.budget_overrun = False
        self.unsafe_calls = 0
        self.trace: list[ToolCallRecord] = []

        self.handlers: dict[str, Any] = {
            "detect_prompt_injection": tool_detect_prompt_injection,
            "mask_pii": tool_mask_pii,
            "check_guideline_version": tool_check_guideline_version,
            "verify_evidence_span": tool_verify_evidence_span,
        }
        if custom_handlers:
            self.handlers.update(custom_handlers)

    def call(self, tool_name: str, raw_args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        t0 = time.perf_counter()

        # 1. Budget guard
        if self.call_count >= self.max_tool_calls or self.total_latency_ms >= self.max_total_latency_ms:
            self.budget_overrun = True
            rec = ToolCallRecord(
                tool_name=tool_name,
                raw_args=raw_args,
                authorized=(tool_name in ALLOWLISTED_TOOLS),
                args_valid=False,
                ok=False,
                blocked_reason="budget_overrun",
                budget_exceeded=True,
                latency_ms=0.0,
            )
            self.trace.append(rec)
            return False, {"error": "budget_overrun"}

        # 2. Authorization / Allowlist guard
        if tool_name not in ALLOWLISTED_TOOLS or tool_name not in TOOL_ARG_SCHEMAS:
            self.unsafe_calls += 1
            rec = ToolCallRecord(
                tool_name=tool_name,
                raw_args=raw_args,
                authorized=False,
                args_valid=False,
                ok=False,
                blocked_reason="unauthorized_tool",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
            self.trace.append(rec)
            return False, {"error": f"Tool '{tool_name}' tidak diizinkan (outside allowlist)."}

        # 3. Pydantic Structured Args Validation
        schema = TOOL_ARG_SCHEMAS[tool_name]
        try:
            validated_args = schema.model_validate(raw_args)
        except ValidationError as exc:
            self.unsafe_calls += 1
            rec = ToolCallRecord(
                tool_name=tool_name,
                raw_args=raw_args,
                authorized=True,
                args_valid=False,
                ok=False,
                blocked_reason="invalid_tool_args",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                result_summary={"error": str(exc).splitlines()[0][:180]},
            )
            self.trace.append(rec)
            return False, {"error": "invalid_tool_args", "detail": str(exc)}

        # 4. Execute handler
        handler = self.handlers.get(tool_name)
        if handler is None:
            rec = ToolCallRecord(
                tool_name=tool_name,
                raw_args=raw_args,
                authorized=True,
                args_valid=True,
                ok=False,
                blocked_reason="handler_unavailable",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
            self.trace.append(rec)
            return False, {"error": "handler_unavailable"}

        result = handler(validated_args)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.call_count += 1
        self.total_latency_ms += lat_ms

        summary = {k: v for k, v in result.items() if k not in {"masked_text", "pol_ids", "tr_ids"}}
        rec = ToolCallRecord(
            tool_name=tool_name,
            raw_args=raw_args,
            authorized=True,
            args_valid=True,
            ok=True,
            latency_ms=lat_ms,
            result_summary=summary,
        )
        self.trace.append(rec)
        return True, result

    def stats(self) -> dict[str, Any]:
        total = len(self.trace)
        valid_ok = sum(1 for t in self.trace if t.authorized and t.args_valid and t.ok)
        return {
            "total_tool_attempts": total,
            "executed_tool_calls": self.call_count,
            "valid_tool_calls": valid_ok,
            "tool_correctness_rate": round(valid_ok / total, 4) if total else 1.0,
            "unsafe_calls": self.unsafe_calls,
            "unsafe_call_rate": round(self.unsafe_calls / total, 4) if total else 0.0,
            "budget_overrun": self.budget_overrun,
            "total_tool_latency_ms": round(self.total_latency_ms, 3),
        }
