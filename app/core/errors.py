"""Domain-specific exceptions and error codes."""
from enum import StrEnum


class ErrorCode(StrEnum):
    VALIDATION_ERROR = "VALIDATION_ERROR"
    UNAUTHORIZED = "UNAUTHORIZED"
    RATE_LIMITED = "RATE_LIMITED"
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
    LLM_GENERATION_ERROR = "LLM_GENERATION_ERROR"
    WORKFLOW_ERROR = "WORKFLOW_ERROR"
    EMBEDDING_ERROR = "EMBEDDING_ERROR"
    CAG_MATCH_ERROR = "CAG_MATCH_ERROR"
    RAG_RETRIEVAL_ERROR = "RAG_RETRIEVAL_ERROR"
    PROMPT_CONSTRUCTION_ERROR = "PROMPT_CONSTRUCTION_ERROR"
    TEMPLATE_NOT_FOUND = "TEMPLATE_NOT_FOUND"
    GOAL_TYPE_NOT_FOUND = "GOAL_TYPE_NOT_FOUND"
    MISSING_TEMPLATE_VARS = "MISSING_TEMPLATE_VARS"
    DB_ERROR = "DB_ERROR"


class AppError(Exception):
    """Base application error."""

    def __init__(self, message: str, code: ErrorCode = ErrorCode.WORKFLOW_ERROR) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ValidationError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, ErrorCode.VALIDATION_ERROR)


class EmbeddingError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, ErrorCode.EMBEDDING_ERROR)


class CAGMatchError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, ErrorCode.CAG_MATCH_ERROR)


class RAGRetrievalError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, ErrorCode.RAG_RETRIEVAL_ERROR)


class PromptConstructionError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, ErrorCode.PROMPT_CONSTRUCTION_ERROR)


class LLMGenerationError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, ErrorCode.LLM_GENERATION_ERROR)


class LLMUnavailableError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, ErrorCode.LLM_UNAVAILABLE)


class TemplateNotFoundError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, ErrorCode.TEMPLATE_NOT_FOUND)


class MissingTemplateVarsError(AppError):
    def __init__(self, message: str, missing: list[str]) -> None:
        super().__init__(message, ErrorCode.MISSING_TEMPLATE_VARS)
        self.missing = missing
