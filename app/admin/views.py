"""sqladmin ModelView definitions for all database tables.

Available at /admin (after authentication).

Views are organized into three sections:
    Reference Data  — tables that drive prompt construction
    Core Data       — runtime submissions and workflow runs
    Knowledge Base  — document chunks for RAG retrieval
"""
from sqladmin import ModelView

from app.models.core import SemanticCache, Submission, WorkflowRun
from app.models.knowledge import KnowledgeDocument
from app.models.reference import (
    ContentConstraint,
    GoalType,
    PromptTemplate,
    RoutingRule,
    ToneProfile,
)


# ─── Reference Data Views ─────────────────────────────────────────────────────

class GoalTypeAdmin(ModelView, model=GoalType):
    name = "Goal Type"
    name_plural = "Goal Types"
    icon = "fa-solid fa-bullseye"
    category = "Reference Data"

    column_list = [
        GoalType.code,
        GoalType.label,
        GoalType.difficulty,
        GoalType.is_active,
        GoalType.created_at,
    ]
    column_searchable_list = [GoalType.code, GoalType.label]
    column_sortable_list = [GoalType.code, GoalType.difficulty, GoalType.created_at]
    column_filters = [GoalType.difficulty, GoalType.is_active]

    # embedding excluded — populated by reembed script, not manually
    form_columns = [
        GoalType.code,
        GoalType.label,
        GoalType.description,
        GoalType.difficulty,
        GoalType.is_active,
    ]

    column_details_list = [
        GoalType.id,
        GoalType.code,
        GoalType.label,
        GoalType.description,
        GoalType.difficulty,
        GoalType.is_active,
        GoalType.created_at,
    ]


class ToneProfileAdmin(ModelView, model=ToneProfile):
    name = "Tone Profile"
    name_plural = "Tone Profiles"
    icon = "fa-solid fa-comment"
    category = "Reference Data"

    column_list = [
        ToneProfile.code,
        ToneProfile.label,
        ToneProfile.is_active,
        ToneProfile.created_at,
    ]
    column_searchable_list = [ToneProfile.code, ToneProfile.label]
    column_sortable_list = [ToneProfile.code, ToneProfile.created_at]

    # embedding excluded — populated by reembed script
    form_columns = [
        ToneProfile.code,
        ToneProfile.label,
        ToneProfile.system_prefix,
        ToneProfile.example_style,
        ToneProfile.is_active,
    ]


class ContentConstraintAdmin(ModelView, model=ContentConstraint):
    name = "Content Constraint"
    name_plural = "Content Constraints"
    icon = "fa-solid fa-lock"
    category = "Reference Data"

    column_list = [
        ContentConstraint.code,
        ContentConstraint.label,
        ContentConstraint.is_active,
        ContentConstraint.created_at,
    ]
    column_searchable_list = [ContentConstraint.code, ContentConstraint.label]
    column_sortable_list = [ContentConstraint.code, ContentConstraint.created_at]

    # embedding excluded — populated by reembed script
    form_columns = [
        ContentConstraint.code,
        ContentConstraint.label,
        ContentConstraint.description,
        ContentConstraint.prompt_modifier,
        ContentConstraint.is_active,
    ]


class PromptTemplateAdmin(ModelView, model=PromptTemplate):
    name = "Prompt Template"
    name_plural = "Prompt Templates"
    icon = "fa-solid fa-file-code"
    category = "Reference Data"

    column_list = [
        PromptTemplate.code,
        PromptTemplate.name,
        PromptTemplate.version,
        PromptTemplate.is_active,
        PromptTemplate.updated_at,
    ]
    column_searchable_list = [PromptTemplate.code, PromptTemplate.name]
    column_sortable_list = [PromptTemplate.code, PromptTemplate.version, PromptTemplate.updated_at]
    column_filters = [PromptTemplate.is_active]

    form_columns = [
        PromptTemplate.code,
        PromptTemplate.name,
        PromptTemplate.goal_type_id,
        PromptTemplate.description,
        PromptTemplate.system_prompt,
        PromptTemplate.user_template,
        PromptTemplate.required_vars,
        PromptTemplate.version,
        PromptTemplate.is_active,
    ]
    # Show full prompt text in detail view
    column_details_list = [
        PromptTemplate.id,
        PromptTemplate.code,
        PromptTemplate.name,
        PromptTemplate.goal_type_id,
        PromptTemplate.description,
        PromptTemplate.system_prompt,
        PromptTemplate.user_template,
        PromptTemplate.required_vars,
        PromptTemplate.version,
        PromptTemplate.is_active,
        PromptTemplate.created_at,
        PromptTemplate.updated_at,
    ]


class RoutingRuleAdmin(ModelView, model=RoutingRule):
    name = "Routing Rule"
    name_plural = "Routing Rules"
    icon = "fa-solid fa-route"
    category = "Reference Data"

    column_list = [
        RoutingRule.code,
        RoutingRule.condition_field,
        RoutingRule.condition_op,
        RoutingRule.condition_value,
        RoutingRule.action,
        RoutingRule.priority,
        RoutingRule.is_active,
    ]
    column_searchable_list = [RoutingRule.code, RoutingRule.action]
    column_sortable_list = [RoutingRule.priority, RoutingRule.code]
    column_filters = [RoutingRule.is_active, RoutingRule.condition_field]

    form_columns = [
        RoutingRule.code,
        RoutingRule.condition_field,
        RoutingRule.condition_op,
        RoutingRule.condition_value,
        RoutingRule.action,
        RoutingRule.priority,
        RoutingRule.is_active,
    ]


# ─── Knowledge Base Views ─────────────────────────────────────────────────────

class KnowledgeDocumentAdmin(ModelView, model=KnowledgeDocument):
    name = "Knowledge Document"
    name_plural = "Knowledge Documents"
    icon = "fa-solid fa-book"
    category = "Knowledge Base"

    column_list = [
        KnowledgeDocument.title,
        KnowledgeDocument.chunk_index,
        KnowledgeDocument.goal_type_id,
        KnowledgeDocument.token_count,
        KnowledgeDocument.is_active,
        KnowledgeDocument.created_at,
    ]
    column_searchable_list = [KnowledgeDocument.title, KnowledgeDocument.source_url]
    column_sortable_list = [
        KnowledgeDocument.title,
        KnowledgeDocument.chunk_index,
        KnowledgeDocument.created_at,
    ]
    column_filters = [KnowledgeDocument.is_active, KnowledgeDocument.goal_type_id]

    # embedding excluded — populated by seed_knowledge_docs script
    form_columns = [
        KnowledgeDocument.title,
        KnowledgeDocument.source_url,
        KnowledgeDocument.content,
        KnowledgeDocument.chunk_index,
        KnowledgeDocument.goal_type_id,
        KnowledgeDocument.tags,
        KnowledgeDocument.token_count,
        KnowledgeDocument.is_active,
    ]

    column_details_list = [
        KnowledgeDocument.id,
        KnowledgeDocument.title,
        KnowledgeDocument.source_url,
        KnowledgeDocument.content,
        KnowledgeDocument.chunk_index,
        KnowledgeDocument.goal_type_id,
        KnowledgeDocument.tags,
        KnowledgeDocument.token_count,
        KnowledgeDocument.is_active,
        KnowledgeDocument.created_at,
    ]


# ─── Core Data Views ─────────────────────────────────────────────────────────

class SubmissionAdmin(ModelView, model=Submission):
    name = "Submission"
    name_plural = "Submissions"
    icon = "fa-solid fa-inbox"
    category = "Core Data"

    can_create = False  # Submissions are created by the API, not manually
    can_edit = False
    can_delete = True

    column_list = [
        Submission.id,
        Submission.goal_type,
        Submission.tone,
        Submission.status,
        Submission.created_at,
    ]
    column_searchable_list = [Submission.goal_type, Submission.status]
    column_sortable_list = [Submission.created_at, Submission.status]
    column_filters = [Submission.status, Submission.goal_type]

    column_details_list = [
        Submission.id,
        Submission.user_text,
        Submission.goal_type,
        Submission.constraints,
        Submission.tone,
        Submission.metadata_,
        Submission.ip_hash,
        Submission.status,
        Submission.created_at,
    ]


class WorkflowRunAdmin(ModelView, model=WorkflowRun):
    name = "Workflow Run"
    name_plural = "Workflow Runs"
    icon = "fa-solid fa-diagram-project"
    category = "Core Data"

    can_create = False
    can_edit = False
    can_delete = True

    column_list = [
        WorkflowRun.id,
        WorkflowRun.status,
        WorkflowRun.current_step,
        WorkflowRun.cag_confidence,
        WorkflowRun.tokens_used,
        WorkflowRun.latency_ms,
        WorkflowRun.started_at,
    ]
    column_sortable_list = [
        WorkflowRun.started_at,
        WorkflowRun.status,
        WorkflowRun.latency_ms,
    ]
    column_filters = [WorkflowRun.status]

    column_details_list = [
        WorkflowRun.id,
        WorkflowRun.submission_id,
        WorkflowRun.status,
        WorkflowRun.current_step,
        WorkflowRun.steps_completed,
        WorkflowRun.resolved_goal_type_id,
        WorkflowRun.resolved_tone_id,
        WorkflowRun.resolved_template_id,
        WorkflowRun.cag_confidence,
        WorkflowRun.cag_matched_constraints,
        WorkflowRun.rag_retrieved_doc_ids,
        WorkflowRun.final_prompt_hash,
        WorkflowRun.tokens_used,
        WorkflowRun.latency_ms,
        WorkflowRun.error_message,
        WorkflowRun.started_at,
        WorkflowRun.completed_at,
    ]


class SemanticCacheAdmin(ModelView, model=SemanticCache):
    name = "Semantic Cache Entry"
    name_plural = "Semantic Cache"
    icon = "fa-solid fa-database"
    category = "Core Data"

    can_create = False
    can_edit = False

    column_list = [
        SemanticCache.id,
        SemanticCache.confidence,
        SemanticCache.hit_count,
        SemanticCache.created_at,
        SemanticCache.last_hit_at,
    ]
    column_sortable_list = [
        SemanticCache.hit_count,
        SemanticCache.confidence,
        SemanticCache.created_at,
    ]

    column_details_list = [
        SemanticCache.id,
        SemanticCache.input_hash,
        SemanticCache.matched_goal_type_id,
        SemanticCache.matched_tone_id,
        SemanticCache.matched_constraint_ids,
        SemanticCache.confidence,
        SemanticCache.hit_count,
        SemanticCache.created_at,
        SemanticCache.last_hit_at,
    ]


# ─── All views exported for registration ─────────────────────────────────────

ALL_ADMIN_VIEWS = [
    GoalTypeAdmin,
    ToneProfileAdmin,
    ContentConstraintAdmin,
    PromptTemplateAdmin,
    RoutingRuleAdmin,
    KnowledgeDocumentAdmin,
    SubmissionAdmin,
    WorkflowRunAdmin,
    SemanticCacheAdmin,
]
