"""Seed reference tables with initial data.

Embeddings are NOT seeded here (requires live OpenAI calls).
Run `python scripts/reembed_reference_tables.py` after migration to populate embeddings.

Revision ID: 0005
Revises: 0004
Create Date: 2026-02-19 00:00:05
"""
import uuid
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: Union[str, None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# ─── Seed data ────────────────────────────────────────────────────────────────

GOAL_TYPES = [
    {
        "id": str(uuid.uuid4()),
        "code": "career_change",
        "label": "Career Change",
        "description": (
            "Transitioning into a completely new professional field or industry. "
            "Requires foundational learning from scratch and portfolio building."
        ),
        "difficulty": "intermediate",
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "skill_upgrade",
        "label": "Skill Upgrade",
        "description": (
            "Deepening expertise in a domain the learner already works in. "
            "Focused on advanced concepts, best practices, and efficiency improvements."
        ),
        "difficulty": "advanced",
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "project_based",
        "label": "Project-Based Learning",
        "description": (
            "Learning by building a specific project or portfolio piece. "
            "Hands-on, outcome-driven, emphasizes practical application over theory."
        ),
        "difficulty": "intermediate",
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "certification",
        "label": "Certification Preparation",
        "description": (
            "Structured preparation for a specific professional certification exam. "
            "Goal is passing the exam with a structured study plan."
        ),
        "difficulty": "intermediate",
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "exploration",
        "label": "Topic Exploration",
        "description": (
            "Broad, curiosity-driven exploration of a new subject or technology. "
            "No specific outcome required — focus on breadth and discovery."
        ),
        "difficulty": "beginner",
        "is_active": True,
    },
]

TONE_PROFILES = [
    {
        "id": str(uuid.uuid4()),
        "code": "encouraging",
        "label": "Encouraging",
        "system_prefix": (
            "You are a warm, supportive, and motivating learning coach. "
            "Celebrate effort, acknowledge challenges, and inspire confidence."
        ),
        "example_style": "Use phrases like 'Great start!', 'You've got this!', 'Progress takes time.'",
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "direct",
        "label": "Direct",
        "system_prefix": (
            "You are a concise, no-nonsense learning advisor. "
            "Be precise, skip pleasantries, and focus on actionable steps."
        ),
        "example_style": "Use clear, imperative sentences. Avoid filler words.",
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "academic",
        "label": "Academic",
        "system_prefix": (
            "You are a knowledgeable academic mentor with a formal, rigorous style. "
            "Reference established pedagogical frameworks and cite authoritative sources."
        ),
        "example_style": "Use structured, evidence-based language with clear reasoning.",
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "coaching",
        "label": "Coaching",
        "system_prefix": (
            "You are a results-oriented professional coach. "
            "Use goal-setting frameworks, accountability checkpoints, and strategic milestones."
        ),
        "example_style": "Frame advice as SMART goals and measurable outcomes.",
        "is_active": True,
    },
]

CONTENT_CONSTRAINTS = [
    {
        "id": str(uuid.uuid4()),
        "code": "no_paid_resources",
        "label": "Free Resources Only",
        "description": "The learner cannot pay for courses, books, or tools. Only free resources.",
        "prompt_modifier": (
            "IMPORTANT: Only recommend completely free resources. "
            "Do not suggest any paid courses, books, or subscriptions."
        ),
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "max_4hrs_week",
        "label": "Maximum 4 Hours Per Week",
        "description": "The learner has very limited time — at most 4 hours per week.",
        "prompt_modifier": (
            "Time constraint: The learner can dedicate at most 4 hours per week. "
            "Keep the plan realistic and prioritize the highest-ROI activities."
        ),
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "video_only",
        "label": "Video Format Only",
        "description": "The learner prefers video content exclusively (no reading-heavy resources).",
        "prompt_modifier": (
            "Format preference: Only recommend video-based learning resources "
            "(YouTube, video courses, recorded lectures). Avoid text-heavy materials."
        ),
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "no_math",
        "label": "Minimal Mathematics",
        "description": "The learner has math anxiety or limited math background.",
        "prompt_modifier": (
            "Math sensitivity: Avoid or minimize mathematical notation and formulas. "
            "Explain concepts intuitively without requiring advanced math."
        ),
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "english_only",
        "label": "English Language Only",
        "description": "Resources must be in English only.",
        "prompt_modifier": "Language constraint: Only recommend English-language resources.",
        "is_active": True,
    },
]

ROUTING_RULES = [
    {
        "id": str(uuid.uuid4()),
        "code": "advanced_skill_upgrade_template",
        "condition_field": "goal_type.difficulty",
        "condition_op": "eq",
        "condition_value": "advanced",
        "action": "use_template:advanced_path_template",
        "priority": 10,
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "beginner_exploration_template",
        "condition_field": "goal_type.difficulty",
        "condition_op": "eq",
        "condition_value": "beginner",
        "action": "use_template:exploration_path_template",
        "priority": 8,
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "low_confidence_fallback",
        "condition_field": "cag_use_fallback",
        "condition_op": "eq",
        "condition_value": "True",
        "action": "use_template:generic_learning_path",
        "priority": 20,
        "is_active": True,
    },
]


def _career_change_template_id_placeholder() -> str:
    return str(uuid.uuid4())


PROMPT_TEMPLATES = [
    {
        "id": str(uuid.uuid4()),
        "code": "generic_learning_path",
        "name": "Generic Learning Path (Universal Fallback)",
        "goal_type_id": None,
        "description": "Universal template used when CAG confidence is low or no specific template matches.",
        "system_prompt": (
            "You are {tone} learning advisor. {tone_modifier}\n"
            "Your role is to create practical, achievable learning paths tailored to individual needs."
        ),
        "user_template": (
            "Please create a personalized learning path for the following request:\n\n"
            "**Learning Goal:** {user_text}\n\n"
            "**Applicable Constraints:**\n{constraints}\n\n"
            "**Relevant Background Information:**\n{retrieved_context}\n\n"
            "Please provide:\n"
            "1. A recommended learning sequence (6-10 steps)\n"
            "2. Specific, concrete resources for each step\n"
            "3. Realistic time estimates per step\n"
            "4. Key milestones to track progress\n"
            "5. Tips for staying motivated\n\n"
            "Format your response in clear, readable Markdown."
        ),
        "required_vars": ["tone", "user_text", "constraints", "retrieved_context"],
        "version": 1,
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "career_change_template",
        "name": "Career Change Learning Path",
        "goal_type_id": None,  # Will be updated by reembed script — or set manually
        "description": "Specialized template for career transition learners.",
        "system_prompt": (
            "You are {tone} career transition coach specializing in helping professionals "
            "move into new fields successfully. {tone_modifier}\n"
            "You deeply understand that career changes require both technical skill-building "
            "and strategic positioning."
        ),
        "user_template": (
            "**Career Transition Request:** {user_text}\n\n"
            "**Goal Type:** {goal_type}\n\n"
            "**Working Constraints:**\n{constraints}\n\n"
            "**Curated Learning Resources:**\n{retrieved_context}\n\n"
            "Create a structured 3-6 month career transition plan that includes:\n\n"
            "## Phase 1: Foundation (Weeks 1-4)\n"
            "- Core skills to acquire first\n"
            "- Beginner resources with direct links\n\n"
            "## Phase 2: Depth (Weeks 5-10)\n"
            "- Intermediate topics and projects\n"
            "- Portfolio project ideas\n\n"
            "## Phase 3: Job-Ready (Weeks 11+)\n"
            "- Advanced skills and polish\n"
            "- Interview prep and networking strategy\n\n"
            "## Weekly Schedule\n"
            "Given the constraints, provide a realistic weekly breakdown.\n\n"
            "## Success Milestones\n"
            "Define 3 concrete milestones to track progress.\n\n"
            "Format in clear Markdown."
        ),
        "required_vars": ["tone", "goal_type", "user_text", "constraints", "retrieved_context"],
        "version": 1,
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "advanced_path_template",
        "name": "Advanced Skill Upgrade Template",
        "goal_type_id": None,
        "description": "Template for experienced practitioners seeking advanced depth.",
        "system_prompt": (
            "You are {tone} expert-level technical mentor. {tone_modifier}\n"
            "You work with practitioners who already have solid foundations and need "
            "to push to the next level of mastery."
        ),
        "user_template": (
            "**Advanced Learning Request:** {user_text}\n\n"
            "**Working Constraints:**\n{constraints}\n\n"
            "**Expert Resources Available:**\n{retrieved_context}\n\n"
            "Design an advanced learning path that includes:\n\n"
            "## Deep Dives\n"
            "- Specific advanced topics to master\n"
            "- Research papers, expert talks, and advanced courses\n\n"
            "## Hands-On Projects\n"
            "- Production-grade project ideas\n"
            "- Open-source contributions to consider\n\n"
            "## Expert Community\n"
            "- Communities, conferences, and mentors to engage with\n\n"
            "## Mastery Benchmarks\n"
            "- How to know when you have truly leveled up\n\n"
            "Format in Markdown."
        ),
        "required_vars": ["tone", "user_text", "constraints", "retrieved_context"],
        "version": 1,
        "is_active": True,
    },
    {
        "id": str(uuid.uuid4()),
        "code": "exploration_path_template",
        "name": "Exploration / Discovery Template",
        "goal_type_id": None,
        "description": "Template for curious beginners exploring a new topic broadly.",
        "system_prompt": (
            "You are {tone} friendly guide introducing someone to a new world of knowledge. "
            "{tone_modifier}\n"
            "Your goal is to make the topic approachable, exciting, and easy to start."
        ),
        "user_template": (
            "**Exploration Request:** {user_text}\n\n"
            "**Constraints:**\n{constraints}\n\n"
            "**Useful Starting Points:**\n{retrieved_context}\n\n"
            "Create a beginner-friendly exploration map:\n\n"
            "## What Is This Field?\n"
            "A plain-English explanation (no jargon)\n\n"
            "## Where to Start (Week 1-2)\n"
            "3-5 highly approachable resources\n\n"
            "## What to Explore Next\n"
            "A branching map of sub-topics to discover\n\n"
            "## First Small Project\n"
            "A tiny, doable project to get hands-on within the first week\n\n"
            "## Staying Curious\n"
            "Communities and newsletters to follow\n\n"
            "Format in friendly Markdown."
        ),
        "required_vars": ["tone", "user_text", "constraints", "retrieved_context"],
        "version": 1,
        "is_active": True,
    },
]


def upgrade() -> None:
    goal_types_table = sa.table(
        "goal_types",
        sa.column("id"), sa.column("code"), sa.column("label"),
        sa.column("description"), sa.column("difficulty"), sa.column("is_active"),
    )
    op.bulk_insert(goal_types_table, GOAL_TYPES)

    tone_profiles_table = sa.table(
        "tone_profiles",
        sa.column("id"), sa.column("code"), sa.column("label"),
        sa.column("system_prefix"), sa.column("example_style"), sa.column("is_active"),
    )
    op.bulk_insert(tone_profiles_table, TONE_PROFILES)

    content_constraints_table = sa.table(
        "content_constraints",
        sa.column("id"), sa.column("code"), sa.column("label"),
        sa.column("description"), sa.column("prompt_modifier"), sa.column("is_active"),
    )
    op.bulk_insert(content_constraints_table, CONTENT_CONSTRAINTS)

    prompt_templates_table = sa.table(
        "prompt_templates",
        sa.column("id"), sa.column("code"), sa.column("name"),
        sa.column("goal_type_id"), sa.column("description"),
        sa.column("system_prompt"), sa.column("user_template"),
        sa.column("required_vars"), sa.column("version"), sa.column("is_active"),
    )
    op.bulk_insert(prompt_templates_table, PROMPT_TEMPLATES)

    routing_rules_table = sa.table(
        "routing_rules",
        sa.column("id"), sa.column("code"), sa.column("condition_field"),
        sa.column("condition_op"), sa.column("condition_value"),
        sa.column("action"), sa.column("priority"), sa.column("is_active"),
    )
    op.bulk_insert(routing_rules_table, ROUTING_RULES)


def downgrade() -> None:
    op.execute("DELETE FROM routing_rules")
    op.execute("DELETE FROM prompt_templates")
    op.execute("DELETE FROM content_constraints")
    op.execute("DELETE FROM tone_profiles")
    op.execute("DELETE FROM goal_types")
