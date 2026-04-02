from fastapi import APIRouter
from pydantic import BaseModel
import asyncio
import logging

# Import core modules
from app.core.ingest import read_events
from app.core.llm_call import ask_llm

logger = logging.getLogger(__name__)
router = APIRouter()

class QueryIn(BaseModel):
    q: str

class AnswerOut(BaseModel):
    answer: str

def _build_simple_prompt(query, events):
    """Build a concise prompt from recent events for fast LLM response."""
    header = (
        "You are a brief surveillance assistant. "
        "Answer in 1-3 sentences using ONLY the log data below.\n\n"
    )
    
    # Take only last 10 events for speed
    recent = events[-10:] if len(events) > 10 else events
    
    context_lines = []
    for e in recent:
        evt_type = e.get("type", "unknown")
        msg = e.get("message", e.get("msg", str(e)))
        context_lines.append(f"[{evt_type}] {msg}")
    
    context = "\n".join(context_lines)
    
    return header + "Logs:\n" + context + "\n\nQuestion: " + query + "\nAnswer:"

@router.post("/qa", response_model=AnswerOut)
async def qa_endpoint(query: QueryIn):
    """
    QA Endpoint:
    1. Reads recent events directly
    2. Builds concise prompt with event context
    3. Generates answer via local LLM (Ollama)
    """
    try:
        # 1. Read recent events (last 10 for speed)
        events = read_events(limit=10)
        
        # 2. Build a concise prompt
        prompt = _build_simple_prompt(query.q, events)
        
        # 3. Call LLM in a thread to avoid blocking the event loop
        logger.info(f"Processing QA query: {query.q}")
        answer_text = await asyncio.to_thread(ask_llm, prompt)
        logger.info(f"QA response generated successfully")
        
        return {"answer": answer_text}
    except Exception as e:
        logger.error(f"QA endpoint error: {e}", exc_info=True)
        return {"answer": f"Error processing your query: {str(e)}"}
