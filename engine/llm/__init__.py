"""Words-only LLM client, strict Number Guard, bilingual work orders, log extraction."""

from engine.llm.client import (
    OFFLINE_MODEL_ID,
    LLMClient,
    LLMConfig,
    LLMResponse,
    estimate_token_count,
)
from engine.llm.generator import (
    HINDI_REVIEW_STATUS,
    WorkOrderBundle,
    explain_recommendation,
    extract_log_covariates,
    generate_work_order,
    generate_work_order_en,
    generate_work_order_hi,
)
from engine.llm.guard import (
    ExtractedNumber,
    NumberGuardResult,
    extract_numbers_from_text,
    verify_numbers_against_source,
)

__all__ = [
    "ExtractedNumber",
    "HINDI_REVIEW_STATUS",
    "LLMClient",
    "LLMConfig",
    "LLMResponse",
    "NumberGuardResult",
    "OFFLINE_MODEL_ID",
    "WorkOrderBundle",
    "estimate_token_count",
    "explain_recommendation",
    "extract_log_covariates",
    "extract_numbers_from_text",
    "generate_work_order",
    "generate_work_order_en",
    "generate_work_order_hi",
    "verify_numbers_against_source",
]
