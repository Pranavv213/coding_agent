from fastapi import FastAPI

app = FastAPI()

@app.("/hello")
def read_root():
    return {"message": "Hello World"}