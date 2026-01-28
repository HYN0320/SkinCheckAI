from fastapi import FastAPI
from app.routers import analyze

app = FastAPI(title="SkinCheck AI Server sh")

app.include_router(analyze.router)