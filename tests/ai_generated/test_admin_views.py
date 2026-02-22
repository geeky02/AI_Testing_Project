"""Tests for Admin UI view configuration — AI-generated.

Generation prompt used:
    "Generate tests that verify the sqladmin ModelView definitions.
     Tests should verify:
     - All expected views are in ALL_ADMIN_VIEWS
     - Embedding columns are excluded from all forms
     - Audit tables (Submission, WorkflowRun) have can_create=False
     - Required column lists are non-empty
     No real DB or HTTP needed — these are configuration tests."
"""
import pytest

from app.admin.views import (
    ALL_ADMIN_VIEWS,
    ContentConstraintAdmin,
    GoalTypeAdmin,
    KnowledgeDocumentAdmin,
    PromptTemplateAdmin,
    RoutingRuleAdmin,
    SemanticCacheAdmin,
    SubmissionAdmin,
    ToneProfileAdmin,
    WorkflowRunAdmin,
)


def test_all_admin_views_list_contains_all_expected_views():
    """ALL_ADMIN_VIEWS must include views for all 9 tables."""
    expected_names = {
        "Goal Type",
        "Tone Profile",
        "Content Constraint",
        "Prompt Template",
        "Routing Rule",
        "Knowledge Document",
        "Submission",
        "Workflow Run",
        "Semantic Cache Entry",
    }
    actual_names = {v.name for v in ALL_ADMIN_VIEWS}
    assert expected_names == actual_names


def test_all_admin_views_list_has_no_duplicates():
    """ALL_ADMIN_VIEWS must not contain duplicated view classes."""
    view_classes = [type(v) if not isinstance(v, type) else v for v in ALL_ADMIN_VIEWS]
    assert len(view_classes) == len(set(view_classes))


def test_goal_type_admin_excludes_embedding_from_form():
    """GoalTypeAdmin form_columns must not include the embedding column."""
    from app.models.reference import GoalType

    assert GoalType.embedding not in GoalTypeAdmin.form_columns


def test_tone_profile_admin_excludes_embedding_from_form():
    """ToneProfileAdmin form_columns must not include the embedding column."""
    from app.models.reference import ToneProfile

    assert ToneProfile.embedding not in ToneProfileAdmin.form_columns


def test_content_constraint_admin_excludes_embedding_from_form():
    """ContentConstraintAdmin form_columns must not include the embedding column."""
    from app.models.reference import ContentConstraint

    assert ContentConstraint.embedding not in ContentConstraintAdmin.form_columns


def test_knowledge_document_admin_excludes_embedding_from_form():
    """KnowledgeDocumentAdmin form_columns must not include the embedding column."""
    from app.models.knowledge import KnowledgeDocument

    assert KnowledgeDocument.embedding not in KnowledgeDocumentAdmin.form_columns


def test_submission_admin_cannot_create():
    """Submissions are created by the API, not manually. can_create must be False."""
    assert SubmissionAdmin.can_create is False


def test_submission_admin_cannot_edit():
    """Submissions are immutable audit records. can_edit must be False."""
    assert SubmissionAdmin.can_edit is False


def test_workflow_run_admin_cannot_create():
    """WorkflowRuns are created by the workflow engine. can_create must be False."""
    assert WorkflowRunAdmin.can_create is False


def test_workflow_run_admin_cannot_edit():
    """WorkflowRuns are immutable audit records. can_edit must be False."""
    assert WorkflowRunAdmin.can_edit is False


def test_semantic_cache_admin_cannot_create():
    """SemanticCache entries are created by the CAGService. can_create must be False."""
    assert SemanticCacheAdmin.can_create is False


def test_prompt_template_admin_has_searchable_columns():
    """PromptTemplateAdmin must be searchable by code and name."""
    from app.models.reference import PromptTemplate

    searchable = PromptTemplateAdmin.column_searchable_list
    assert PromptTemplate.code in searchable
    assert PromptTemplate.name in searchable


def test_all_reference_views_have_category_set():
    """All reference data views must be categorized as 'Reference Data'."""
    reference_views = [
        GoalTypeAdmin,
        ToneProfileAdmin,
        ContentConstraintAdmin,
        PromptTemplateAdmin,
        RoutingRuleAdmin,
    ]
    for view in reference_views:
        assert view.category == "Reference Data", (
            f"{view.__name__} must have category='Reference Data'"
        )


def test_knowledge_document_view_has_correct_category():
    """KnowledgeDocumentAdmin must be in 'Knowledge Base' category."""
    assert KnowledgeDocumentAdmin.category == "Knowledge Base"


def test_all_core_views_have_correct_category():
    """Submission, WorkflowRun, and SemanticCache must be in 'Core Data'."""
    core_views = [SubmissionAdmin, WorkflowRunAdmin, SemanticCacheAdmin]
    for view in core_views:
        assert view.category == "Core Data", (
            f"{view.__name__} must have category='Core Data'"
        )


def test_workflow_run_admin_has_latency_in_column_list():
    """WorkflowRunAdmin should display latency_ms so slow runs are visible."""
    from app.models.core import WorkflowRun

    assert WorkflowRun.latency_ms in WorkflowRunAdmin.column_list


def test_prompt_template_admin_detail_shows_full_prompt_text():
    """PromptTemplateAdmin detail view must show system_prompt and user_template."""
    from app.models.reference import PromptTemplate

    details = PromptTemplateAdmin.column_details_list
    assert PromptTemplate.system_prompt in details
    assert PromptTemplate.user_template in details
