"""Seed the knowledge_documents table with chunked learning resources.

Usage:
    python -m scripts.seed_knowledge_docs

Chunks are ~512 tokens with 64-token overlap.
Each chunk gets embedded via OpenAI and stored with its vector.
"""
import asyncio
import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings
from app.core.log import configure_logging, get_logger
from app.models.knowledge import KnowledgeDocument
from app.services.embedding_service import EmbeddingService

logger = get_logger(__name__)

# ─── Sample knowledge base ────────────────────────────────────────────────────
# In production this would be loaded from files, URLs, or a document ingestion pipeline.

RAW_DOCUMENTS = [
    {
        "title": "Data Science Career Transition Guide",
        "source_url": "https://example.com/ds-career-guide",
        "goal_type_code": "career_change",
        "content": """
Transitioning into data science from another field is one of the most rewarding career moves
in today's job market. The key is to build a structured foundation before diving into advanced topics.

Start with Python programming fundamentals. Platforms like Codecademy, freeCodeCamp, and CS50P
(Harvard's Python course, completely free) are excellent starting points. Spend the first month
getting comfortable with Python syntax, data structures, and basic algorithms.

Next, learn data manipulation with pandas and NumPy. These libraries are the backbone of
every data scientist's workflow. The official pandas documentation and the book 'Python for
Data Analysis' by Wes McKinney are definitive resources.

Statistics is non-negotiable. Without understanding probability distributions, hypothesis testing,
and statistical inference, you cannot properly interpret data. Khan Academy and StatQuest on YouTube
provide excellent free statistical intuition.
        """.strip(),
        "tags": ["career_change", "data_science", "python", "beginner"],
    },
    {
        "title": "Machine Learning Roadmap for Career Changers",
        "source_url": "https://example.com/ml-roadmap",
        "goal_type_code": "career_change",
        "content": """
Once you have Python and statistics foundations, machine learning becomes accessible.

Start with scikit-learn, Python's most widely used ML library. Andrew Ng's Machine Learning
Specialization on Coursera is the gold standard — it covers regression, classification,
clustering, and neural networks with practical assignments. The course is auditable for free.

Build portfolio projects as you learn. Each project should solve a real problem:
1. A housing price prediction model (regression)
2. A customer churn classifier (classification)
3. A recommendation system (collaborative filtering)

Deploy your projects using Streamlit or Gradio — both are free and let you turn models
into interactive web apps that impress hiring managers.

For the job search, target companies that are 'data-mature' — they have established data pipelines
and defined data science roles, which is better for career changers than early-stage startups.
        """.strip(),
        "tags": ["career_change", "machine_learning", "portfolio", "job_search"],
    },
    {
        "title": "Free Resources for Learning Data Science in 2026",
        "source_url": "https://example.com/free-ds-resources",
        "goal_type_code": "career_change",
        "content": """
The best free data science resources available in 2026:

**Python & Programming:**
- freeCodeCamp Python Course (YouTube, 12 hours)
- CS50's Introduction to Programming with Python (Harvard, edX)
- Python.org official tutorial

**Mathematics & Statistics:**
- Khan Academy Statistics & Probability (free, excellent)
- 3Blue1Brown's Essence of Linear Algebra (YouTube)
- StatQuest with Josh Starmer (YouTube, world-class explanations)

**Machine Learning:**
- Andrew Ng's ML Specialization (Coursera, audit for free)
- fast.ai Practical Deep Learning (completely free)
- Google's Machine Learning Crash Course (free)

**SQL & Databases:**
- Mode Analytics SQL Tutorial (free, browser-based)
- SQLZoo (free interactive exercises)

**Practice & Projects:**
- Kaggle (free competitions, datasets, notebooks)
- GitHub (host your portfolio for free)
- Google Colab (free GPU notebooks)

No money required — just time and consistency.
        """.strip(),
        "tags": ["free_resources", "career_change", "data_science"],
    },
    {
        "title": "Advanced Python Engineering Patterns",
        "source_url": "https://example.com/advanced-python",
        "goal_type_code": "skill_upgrade",
        "content": """
For senior engineers looking to deepen Python expertise:

**Concurrency and Async:**
The asyncio library unlocks true async I/O in Python. Study the event loop internals,
async context managers, and structured concurrency patterns. The book 'Using Asyncio in Python'
by Caleb Hattingh is the definitive resource.

**Performance Optimization:**
Profile before optimizing — use cProfile and line_profiler to find actual bottlenecks.
Learn Cython for performance-critical code, and understand Python's GIL and when to use
multiprocessing vs threading vs asyncio.

**Design Patterns:**
Advanced Python developers use dataclasses, Protocol classes (structural subtyping),
and metaclasses deliberately. The 'Fluent Python' book by Luciano Ramalho is essential reading.

**Testing at Scale:**
Property-based testing with Hypothesis, mutation testing with mutmut, and contract testing
with Pact separate senior engineers from the rest.
        """.strip(),
        "tags": ["skill_upgrade", "python", "advanced", "architecture"],
    },
    {
        "title": "Building a Web Development Portfolio from Scratch",
        "source_url": "https://example.com/webdev-portfolio",
        "goal_type_code": "project_based",
        "content": """
A compelling web development portfolio requires 3-5 projects that demonstrate different skills:

**Project 1: Personal Portfolio Website**
Build your own portfolio site with HTML, CSS, and JavaScript. Deploy it on Netlify or Vercel
(both free). This demonstrates you can ship working software.

**Project 2: Full-Stack CRUD Application**
Build a task manager, blog, or e-commerce site with a backend API and database.
Use React or Vue for the frontend, Node.js or FastAPI for the backend, and PostgreSQL or SQLite
for data. Deploy the backend on Railway or Render (free tiers available).

**Project 3: A Real Problem Solver**
Pick a problem you personally face and build a tool to solve it. Authentic motivation shows
in the code quality and feature depth. This project becomes your best interview story.

**What Hiring Managers Look For:**
- Clean, readable code (not clever code)
- README files with setup instructions
- Tests (even basic unit tests stand out)
- Deployment that actually works
        """.strip(),
        "tags": ["project_based", "web_development", "portfolio", "full_stack"],
    },
    {
        "title": "AWS Certified Developer Study Guide",
        "source_url": "https://example.com/aws-cert-guide",
        "goal_type_code": "certification",
        "content": """
The AWS Certified Developer - Associate exam covers core AWS services and best practices
for cloud-native application development.

**Study Timeline (8-12 weeks):**

Weeks 1-3: Core Services
- IAM (Identity and Access Management) — always on the exam
- EC2, S3, RDS, DynamoDB — understand use cases and limits
- Lambda — serverless fundamentals, event sources, execution model

Weeks 4-6: Application Development
- API Gateway + Lambda integration patterns
- SQS, SNS, EventBridge — messaging and event-driven patterns
- CloudFormation and SAM — infrastructure as code

Weeks 7-9: Security and Monitoring
- KMS encryption, Secrets Manager
- CloudWatch metrics, logs, and alarms
- X-Ray distributed tracing

Weeks 10-12: Practice Exams
- AWS Official Practice Exam (paid but worth it)
- TutorialsDojo practice exams (Jon Bonso) — most accurate free resource
- Whizlabs — additional question banks

**Free Study Resources:**
- AWS Free Tier account for hands-on practice
- AWS Skill Builder (some free digital training)
- freeCodeCamp AWS videos on YouTube
        """.strip(),
        "tags": ["certification", "aws", "cloud", "developer"],
    },
    {
        "title": "Introduction to Artificial Intelligence for Beginners",
        "source_url": "https://example.com/ai-intro",
        "goal_type_code": "exploration",
        "content": """
Artificial Intelligence is transforming every industry, and understanding its basics
opens doors to countless opportunities.

**What Is AI, Really?**
AI is the field of computer science focused on creating systems that can perform tasks
that typically require human intelligence: understanding language, recognizing images,
making decisions, and generating content.

**The Three Waves of AI:**
1. Rule-based systems (1950s-1980s): explicit if-then rules
2. Machine learning (1990s-2010s): systems that learn from data
3. Deep learning and foundation models (2010s-present): neural networks at massive scale

**Where to Start:**
- 'AI for Everyone' by Andrew Ng (Coursera, free to audit) — no coding required
- '3Blue1Brown Neural Networks' playlist (YouTube) — beautiful visual explanations
- 'Elements of AI' by University of Helsinki (free online course)

**First Hands-On Project:**
Use Google's Teachable Machine (completely free, no coding) to train an image classifier
using your webcam. In 30 minutes, you'll have trained and deployed your first AI model.

**AI Sub-fields to Explore:**
Computer Vision, Natural Language Processing, Robotics, Generative AI, Reinforcement Learning.
Each is a universe of its own — explore what excites you most.
        """.strip(),
        "tags": ["exploration", "ai", "beginner", "introduction"],
    },
]


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Split text into overlapping chunks by approximate token count.

    Uses word-based splitting as a token approximation (1 word ≈ 1.3 tokens).
    """
    words = text.split()
    approx_chunk_words = int(chunk_size / 1.3)
    approx_overlap_words = int(overlap / 1.3)

    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = min(start + approx_chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - approx_overlap_words

    return chunks


async def seed_documents(
    session: AsyncSession,
    embedding_service: EmbeddingService,
) -> int:
    """Chunk, embed, and insert all sample documents."""
    from sqlalchemy import select, text
    from app.models.reference import GoalType

    # Load goal_type_id mapping
    result = await session.execute(select(GoalType.code, GoalType.id))
    goal_type_map: dict[str, uuid.UUID] = {row[0]: row[1] for row in result.all()}

    all_docs: list[KnowledgeDocument] = []
    all_texts: list[str] = []

    for doc_data in RAW_DOCUMENTS:
        chunks = chunk_text(doc_data["content"])
        goal_type_id = goal_type_map.get(doc_data["goal_type_code"])

        for chunk_idx, chunk_text_content in enumerate(chunks):
            doc = KnowledgeDocument(
                id=uuid.uuid4(),
                title=doc_data["title"],
                source_url=doc_data.get("source_url"),
                content=chunk_text_content,
                chunk_index=chunk_idx,
                goal_type_id=goal_type_id,
                tags=doc_data.get("tags", []),
                token_count=len(chunk_text_content.split()),
                embedding=[0.0] * settings.OPENAI_EMBEDDING_DIMENSIONS,  # placeholder
            )
            all_docs.append(doc)
            all_texts.append(chunk_text_content)

    logger.info("chunking_complete", chunks=len(all_docs))

    # Embed in batches
    all_embeddings: list[list[float]] = []
    for i in range(0, len(all_texts), 100):
        batch = all_texts[i : i + 100]
        embeddings = await embedding_service.embed_batch(batch)
        all_embeddings.extend(embeddings)
        logger.info("embedding_progress", embedded=min(i + 100, len(all_texts)), total=len(all_texts))

    # Assign embeddings and insert
    for doc, embedding in zip(all_docs, all_embeddings):
        doc.embedding = embedding
        session.add(doc)

    await session.commit()
    logger.info("seed_complete", documents_inserted=len(all_docs))
    return len(all_docs)


async def main() -> None:
    configure_logging()

    engine = create_async_engine(settings.DATABASE_URL, echo=False)
    SessionFactory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    embedding_service = EmbeddingService(client=client)

    async with SessionFactory() as session:
        count = await seed_documents(session, embedding_service)

    logger.info("seeding_done", chunks_inserted=count)
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
