"""OpenAI LLM service with real async token streaming."""
from collections.abc import AsyncGenerator

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.errors import LLMGenerationError, LLMUnavailableError
from app.core.log import get_logger
from app.schemas.internal import AssembledPrompt

logger = get_logger(__name__)


class LLMService:
    """Calls the OpenAI chat completions API and yields tokens as they arrive.

    The stream is a real server-sent token stream — no buffering, no mock.
    Usage statistics are extracted from the final stream chunk.
    """

    def __init__(self, client: AsyncOpenAI | None = None) -> None:
        self._client = client or AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    async def stream(
        self,
        prompt: AssembledPrompt,
    ) -> tuple[AsyncGenerator[str, None], "TokenCounter"]:
        """Return (token_stream, counter) where counter is populated after iteration."""
        counter = TokenCounter()

        async def _token_gen() -> AsyncGenerator[str, None]:
            try:
                response = await self._client.chat.completions.create(
                    model=settings.LLM_MODEL,
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=settings.LLM_MAX_TOKENS,
                    stream=True,
                    stream_options={"include_usage": True},
                    messages=[
                        {"role": "system", "content": prompt.system_prompt},
                        {"role": "user", "content": prompt.user_prompt},
                    ],
                )

                async for chunk in response:
                    # Capture usage from the final chunk
                    if chunk.usage is not None:
                        counter.tokens_used = chunk.usage.total_tokens

                    if not chunk.choices:
                        continue

                    delta = chunk.choices[0].delta
                    if delta.content:
                        yield delta.content

            except Exception as exc:
                logger.error(
                    "llm_stream_error",
                    model=settings.LLM_MODEL,
                    error=str(exc),
                )
                raise LLMGenerationError(f"LLM stream failed: {exc}") from exc

        return _token_gen(), counter

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def generate_sync(self, prompt: AssembledPrompt) -> tuple[str, int]:
        """Non-streaming generation; used in tests and fallback scenarios."""
        try:
            response = await self._client.chat.completions.create(
                model=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS,
                stream=False,
                messages=[
                    {"role": "system", "content": prompt.system_prompt},
                    {"role": "user", "content": prompt.user_prompt},
                ],
            )
            content = response.choices[0].message.content or ""
            tokens = response.usage.total_tokens if response.usage else 0
            return content, tokens
        except Exception as exc:
            logger.error("llm_generate_failed", error=str(exc))
            raise LLMUnavailableError(f"LLM generation failed: {exc}") from exc


class TokenCounter:
    """Mutable container populated with usage data after stream exhaustion."""

    def __init__(self) -> None:
        self.tokens_used: int = 0
