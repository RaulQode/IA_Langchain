import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from dotenv import load_dotenv

load_dotenv()

from schemas import CVInput, CVAnalysis
from chains import analyze_cv

app = FastAPI(
    title="CV Analyzer",
    description="Analyze CVs using LangChain and OpenAI GPT-4o-mini",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
async def health_check():
    """Returns API health status."""
    return {"status": "ok"}


@app.post("/analyze", response_model=CVAnalysis, tags=["CV Analysis"])
async def analyze(input: CVInput):
    """
    Receive a CV text and return a structured analysis:
    strengths, weaknesses, suggested roles, and an executive summary.
    """
    if not input.cv_text or not input.cv_text.strip():
        raise HTTPException(status_code=400, detail="cv_text cannot be empty.")

    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is not configured on the server.",
        )

    try:
        result = await analyze_cv(input.cv_text)
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Model error: {str(exc)}",
        ) from exc


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the built-in HTML frontend."""
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"message": "CV Analyzer API is running. Use POST /analyze to analyze a CV."}
