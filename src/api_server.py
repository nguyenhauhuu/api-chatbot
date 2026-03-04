from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.agent_workflow import app_workflow

app = FastAPI()


# =========================
# Request model
# =========================

class QuestionRequest(BaseModel):
    question: str


# =========================
# API
# =========================

@app.post("/chat")
async def chat(data: QuestionRequest):

    question = data.question

    if not question:
        raise HTTPException(status_code=400, detail="Vui lòng cung cấp câu hỏi")

    result = app_workflow.invoke({
        "question": question
    })

    docs = result.get("final_context", [])

    context = [
        {
            "source": d.metadata.get("source", "unknown"),
            "type": d.metadata.get("source_type", "DOC"),
            "content": d.page_content
        }
        for d in docs
    ]

    return {
        "question": question,
        "context": context,
        "answer": result.get("final_answer", "")
    }


# =========================
# Health check
# =========================

@app.get("/health")
async def health():
    return {"status": "ok"}