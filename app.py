from fastapi import FastAPI
from pydantic import BaseModel
from generate import generate_text

app = FastAPI(title="Small GPT Model API")

class GenerationRequest(BaseModel):
    prompt: str = ""
    max_tokens: int = 200

@app.post("/generate")
def generate_endpoint(request: GenerationRequest):
    output = generate_text(prompt=request.prompt, max_new_tokens=request.max_tokens)
    return {"prompt": request.prompt, "generated_text": output}
