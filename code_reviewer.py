from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import ollama
import sqlite3
import json
import re
import datetime
import os


# ============================================================
# 1. CONFIGURATION
# ============================================================

DB_PATH = "code_reviews.db"

# Defaults to localhost for running directly on Windows.
# In Docker Compose, set OLLAMA_HOST=http://ollama:11434 as an env var.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
client = ollama.Client(host=OLLAMA_HOST)


# ============================================================
# 2. DATABASE SETUP
# ============================================================

def init_db():
    """
    Creates the reviews table if it doesn't already exist.
    Called once when the app starts via lifespan.
    """

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            language TEXT NOT NULL,
            code_snippet TEXT NOT NULL,
            summary TEXT,
            rating INTEGER,
            issues_json TEXT,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ============================================================
# 3. LIFESPAN & FASTAPI APP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize database
    init_db()
    yield
    # Shutdown: cleanup code can go here if needed


app = FastAPI(
    title="AI Code Review Bot",
    description="Reviews code for bugs, security issues, and bad practices, and stores review history",
    version="1.0",
    lifespan=lifespan
)


# ============================================================
# 4. REQUEST / RESPONSE MODELS
# ============================================================

class CodeReviewRequest(BaseModel):
    code: str
    language: str = "python"


class Issue(BaseModel):
    line: Optional[int] = None
    severity: str          # "critical", "warning", "suggestion"
    category: str          # "bug", "security", "style", "performance"
    description: str
    suggestion: str


class CodeReviewResponse(BaseModel):
    review_id: Optional[int] = None
    summary: str
    rating: Optional[int] = None   # 1 (bad) to 10 (good)
    issues: list[Issue]
    error: str = ""


class ReviewHistoryItem(BaseModel):
    id: int
    language: str
    summary: str
    rating: Optional[int] = None
    created_at: str


# ============================================================
# 5. HELPERS - Extract JSON & Calculate Simple Rating (1-10)
# ============================================================

def extract_json(text: str) -> dict:
    """
    LLMs sometimes wrap JSON in markdown code fences or add
    extra text before/after. This pulls out the first valid
    JSON object found in the text.
    """

    cleaned = re.sub(r"```json|```", "", text).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")

    if start == -1:
        raise ValueError("No JSON object found in model output")

    depth = 0

    for i in range(start, len(cleaned)):

        if cleaned[i] == "{":
            depth += 1

        elif cleaned[i] == "}":
            depth -= 1

            if depth == 0:
                candidate = cleaned[start:i + 1]
                return json.loads(candidate)

    raise ValueError("Could not find a complete JSON object in model output")


def calculate_rating(issues: list[Issue]) -> int:
    """
    Simple 1-10 rating:
    Start at 10, subtract points for each issue, minimum is 1.
    """

    rating = 10

    for issue in issues:
        sev = issue.severity.lower()

        if sev == "critical":
            rating -= 4
        elif sev == "warning":
            rating -= 2
        elif sev == "suggestion":
            rating -= 1

    return max(1, rating)


# ============================================================
# 6. MAIN ENDPOINT - REVIEW CODE
# ============================================================

@app.post("/review-code", response_model=CodeReviewResponse)
def review_code(request: CodeReviewRequest):

    if not request.code.strip():
        raise HTTPException(
            status_code=400,
            detail="Code snippet cannot be empty"
        )

    prompt = f"""
You are a practical senior code reviewer.

Language: {request.language}

Code to review:
{request.code}

Analyze this code for:
- Bugs / logic errors
- Security vulnerabilities
- Bad practices / style issues
- Performance concerns

Respond ONLY with a JSON object in exactly this format, no extra text:

{{
  "summary": "1-2 sentence overall summary of code quality",
  "issues": [
    {{
      "line": 12,
      "severity": "critical",
      "category": "bug",
      "description": "What is wrong",
      "suggestion": "How to fix it"
    }}
  ]
}}

Rules:
- "severity" must be one of: "critical", "warning", "suggestion"
- "category" must be one of: "bug", "security", "style", "performance"
- Report each distinct issue ONLY ONCE — never repeat the same issue under multiple categories
- Do NOT invent nitpicks for clean, idiomatic code (e.g., do not ask for runtime type checks when type hints are already present)
- If there are no real issues, return an empty "issues": [] list
- "line" can be null if the issue isn't tied to a specific line
"""

    # ------------------------------------------------------
    # Call the LLM (with error handling)
    # ------------------------------------------------------

    try:

        result = client.chat(
            model="llama3.2",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={"temperature": 0.1}
        )

        raw_text = result["message"]["content"]

    except Exception as e:

        return CodeReviewResponse(
            summary="",
            rating=None,
            issues=[],
            error=f"Could not reach the AI model: {e}"
        )

    # ------------------------------------------------------
    # Parse the LLM's JSON output & calculate rating
    # ------------------------------------------------------

    try:

        parsed = extract_json(raw_text)

        summary = parsed.get("summary", "").strip()
        raw_issues = parsed.get("issues", [])

        issues = [Issue(**issue) for issue in raw_issues]
        rating = calculate_rating(issues)

    except (ValueError, json.JSONDecodeError, TypeError) as e:

        return CodeReviewResponse(
            summary="",
            rating=None,
            issues=[],
            error=f"Could not understand the AI model's response: {e}"
        )

    # ------------------------------------------------------
    # Save review to database
    # ------------------------------------------------------

    review_id = None

    try:

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO reviews
                (language, code_snippet, summary, rating, issues_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                request.language,
                request.code,
                summary,
                rating,
                json.dumps([issue.model_dump() for issue in issues]),
                datetime.datetime.now().isoformat()
            )
        )

        conn.commit()

        review_id = cursor.lastrowid

        conn.close()

    except sqlite3.Error as e:

        # Review still succeeded, just couldn't be saved to history
        print(f"Database error while saving review: {e}")

    return CodeReviewResponse(
        review_id=review_id,
        summary=summary,
        rating=rating,
        issues=issues
    )


# ============================================================
# 7. GET REVIEW HISTORY (LIST)
# ============================================================

@app.get("/reviews", response_model=list[ReviewHistoryItem])
def list_reviews(limit: int = 20):

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id, language, summary, rating, created_at
        FROM reviews
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,)
    )

    rows = cursor.fetchall()
    conn.close()

    return [
        ReviewHistoryItem(
            id=row["id"],
            language=row["language"],
            summary=row["summary"],
            rating=row["rating"],
            created_at=row["created_at"]
        )
        for row in rows
    ]


# ============================================================
# 8. GET SINGLE REVIEW (FULL DETAIL, INCLUDING ISSUES + CODE)
# ============================================================

@app.get("/reviews/{review_id}")
def get_review(review_id: int):

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM reviews WHERE id = ?",
        (review_id,)
    )

    row = cursor.fetchone()
    conn.close()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"No review found with id {review_id}"
        )

    return {
        "id": row["id"],
        "language": row["language"],
        "code_snippet": row["code_snippet"],
        "summary": row["summary"],
        "rating": row["rating"],
        "issues": json.loads(row["issues_json"]),
        "created_at": row["created_at"]
    }


# ============================================================
# 9. ROOT ENDPOINT (health check)
# ============================================================

@app.get("/")
def root():
    return {"status": "Server is running", "docs": "/docs"}


# ============================================================
# 10. RUN DIRECTLY
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "code_reviewer:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )