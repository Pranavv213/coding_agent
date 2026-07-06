from fastapi import FastAPI

app = FastAPI()

@app.post("/chat")
async def chat(message: str):
    return {"message": message}
