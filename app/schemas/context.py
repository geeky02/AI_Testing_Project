"""ContextBundle — the explicit, auditable record of every data source
that was assembled into a prompt.

This schema makes the multi-source context pipeline observable:
every piece of information that reached the LLM can be traced back to
its origin table, row ID, and similarity score.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class ReferenceMatch:
    """A single reference-table row matched via CAG semantic search."""

    source_table: str          # e.g. "goal_types", "tone_profiles"
    row_id: uuid.UUID
    field_matched: str         # e.g. "code", "label"
    matched_value: str
    similarity_score: float
    from_cache: bool
    prompt_contribution: str   # the exact text this row contributed to the prompt


@dataclass
class KnowledgeChunkMatch:
    """A single knowledge_documents chunk matched via RAG vector search."""

    document_id: uuid.UUID
    title: str
    chunk_index: int
    similarity_score: float
    token_count: int | None
    source_url: str | None
    content_preview: str       # first 200 chars
    full_content: str          # the full chunk injected into the prompt


@dataclass
class TemplateResolution:
    """Records which template was loaded and how each variable was resolved."""

    template_id: uuid.UUID
    template_code: str
    template_version: int
    routing_action_applied: str | None   # e.g. "use_template:advanced_path_template"
    variable_resolutions: dict[str, VariableResolution] = field(default_factory=dict)


@dataclass
class VariableResolution:
    """How a single {variable} in a template was resolved."""

    variable_name: str
    resolved_value: str
    source: str                # e.g. "tone_profiles.system_prefix", "rag_chunk_assembly", "user_input"
    source_row_id: uuid.UUID | None = None


@dataclass
class ContextBundle:
    """The complete, auditable record of everything assembled into a prompt.

    This is the central artifact of the context pipeline. It answers:
    - Which reference rows drove the goal/tone/constraint selection? (CAG)
    - Which knowledge chunks were retrieved? (RAG)
    - Which template was used and how were its variables resolved?
    - What was the final assembled prompt?
    - What did the LLM produce?

    The bundle is stored as JSONB on workflow_runs for full audit trail.
    """

    # ── Input ──────────────────────────────────────────────────────────────────
    run_id: uuid.UUID
    submission_id: uuid.UUID
    user_text: str
    assembled_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # ── CAG Layer: Reference table matches ────────────────────────────────────
    cag_matches: list[ReferenceMatch] = field(default_factory=list)
    cag_confidence: float = 0.0
    cag_from_cache: bool = False

    # ── RAG Layer: Knowledge chunk matches ────────────────────────────────────
    rag_matches: list[KnowledgeChunkMatch] = field(default_factory=list)
    rag_fallback_used: bool = False

    # ── Template Layer: Variable resolution ──────────────────────────────────
    template_resolution: TemplateResolution | None = None

    # ── Final prompt ──────────────────────────────────────────────────────────
    final_system_prompt: str = ""
    final_user_prompt: str = ""
    total_context_tokens: int = 0

    # ── LLM Output ────────────────────────────────────────────────────────────
    llm_response: str = ""
    tokens_used: int = 0
    latency_ms: int = 0

    def to_audit_dict(self) -> dict:
        """Produce a JSON-serializable audit record for storage."""
        return {
            "run_id": str(self.run_id),
            "submission_id": str(self.submission_id),
            "assembled_at": self.assembled_at.isoformat(),
            "cag": {
                "confidence": round(self.cag_confidence, 4),
                "from_cache": self.cag_from_cache,
                "matches": [
                    {
                        "table": m.source_table,
                        "row_id": str(m.row_id),
                        "matched_value": m.matched_value,
                        "similarity": round(m.similarity_score, 4),
                        "contribution_preview": m.prompt_contribution[:120],
                    }
                    for m in self.cag_matches
                ],
            },
            "rag": {
                "fallback_used": self.rag_fallback_used,
                "chunks": [
                    {
                        "doc_id": str(m.document_id),
                        "title": m.title,
                        "chunk_index": m.chunk_index,
                        "similarity": round(m.similarity_score, 4),
                        "preview": m.content_preview,
                    }
                    for m in self.rag_matches
                ],
            },
            "template": {
                "code": self.template_resolution.template_code if self.template_resolution else None,
                "version": self.template_resolution.template_version if self.template_resolution else None,
                "routing_action": (
                    self.template_resolution.routing_action_applied
                    if self.template_resolution
                    else None
                ),
                "variable_sources": {
                    k: {
                        "source": v.source,
                        "source_row_id": str(v.source_row_id) if v.source_row_id else None,
                        "value_preview": v.resolved_value[:100],
                    }
                    for k, v in (
                        self.template_resolution.variable_resolutions.items()
                        if self.template_resolution
                        else {}
                    )
                },
            },
            "metrics": {
                "total_context_tokens": self.total_context_tokens,
                "llm_tokens_used": self.tokens_used,
                "latency_ms": self.latency_ms,
            },
        }
