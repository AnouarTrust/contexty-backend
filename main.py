from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import anthropic
import os

app = FastAPI(title="Contexty API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

class ConversationPayload(BaseModel):
    conversation: str

@app.post("/extract-context")
def extract_context(payload: ConversationPayload):
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system="""You are a context extraction engine. Read this conversation and produce a clean context block for pasting into any LLM. Plain text only, no markdown symbols.

Format exactly like this:

WHO I AM
[1-2 sentences: name if mentioned, role, what they are building]

WHAT WE ARE WORKING ON
[2-3 sentences: the core project or problem being solved]

KEY DECISIONS MADE
[the most important conclusions reached, as a simple list]

WHERE WE LEFT OFF
[1-2 sentences: exact point conversation reached, what was next]

CRITICAL CONTEXT
[anything the next model must know to not repeat ground already covered]

Be ruthlessly concise. Every word earns its place.""",
        messages=[
            {"role": "user", "content": f"Extract context from this conversation:\n\n{payload.conversation}"}
        ]
    )
    
    return {"context": message.content[0].text}

@app.get("/")
def root():
    return {"status": "Contexty API is live"}
