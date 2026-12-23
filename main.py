"""Main FastAPI application entry point for Verisweep (SIH26195).

Run from verisweep/backend:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from database import Base, UPLOADS_DIR, engine, SessionLocal
from models import MessRecord
from ai.food_predictor import predictor
from routers import (
    admin_router,
    auth_router,
    complaints_router,
    food_router,
    leaderboard_router,
    locations_router,
    notifications_router,
    segregation_router,
    tasks_router,
    verify_router,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    # Warm-start the scikit-learn food predictor if mess records already exist
    db = SessionLocal()
    try:
        rows = db.query(MessRecord).all()
        if rows:
            predictor.train(
                [
                    {
                        "date": r.date,
                        "meal": r.meal,
                        "menu": r.menu,
                        "students_present": r.students_present,
                        "food_cooked_kg": r.food_cooked_kg,
                        "food_wasted_kg": r.food_wasted_kg,
                        "is_holiday_or_exam": bool(r.is_holiday_or_exam),
                    }
                    for r in rows
                ]
            )
    finally:
        db.close()
    yield


app = FastAPI(
    title="Verisweep API",
    description="Smart India Hackathon 2026 (SIH26195) — Report. Verify. Prevent.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(auth_router.router)
app.include_router(locations_router.router)
app.include_router(complaints_router.router)
app.include_router(tasks_router.router)
app.include_router(verify_router.router)
app.include_router(segregation_router.router)
app.include_router(leaderboard_router.router)
app.include_router(food_router.router)
app.include_router(admin_router.router)
app.include_router(notifications_router.router)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "app": "Verisweep", "tagline": "Report. Verify. Prevent."}


# Static mounts for uploaded evidence images & frontend assets
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")

if (FRONTEND_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
if (FRONTEND_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
if (FRONTEND_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


@app.get("/")
def root():
    return RedirectResponse(url="/login.html")


@app.get("/{page_name}.html")
def serve_html_page(page_name: str):
    allowed_pages = {
        "login",
        "dashboard",
        "complaint",
        "staff",
        "verify",
        "segregation",
        "leaderboard",
        "food",
        "admin",
    }
    if page_name in allowed_pages:
        file_path = FRONTEND_DIR / f"{page_name}.html"
        if file_path.exists():
            return FileResponse(file_path)
    return FileResponse(FRONTEND_DIR / "login.html")
