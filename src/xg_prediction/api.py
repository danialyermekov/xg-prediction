from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, status

from xg_prediction.predictor import XGPredictor
from xg_prediction.schemas import HealthResponse, PredictionResponse, ShotFeatures


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    try:
        app.state.predictor = XGPredictor()
    except FileNotFoundError:
        app.state.predictor = None
    yield
    app.state.predictor = None


def get_predictor(request: Request) -> XGPredictor:
    predictor: XGPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Predictor not loaded",
        )
    return predictor


PredictorDep = Annotated[XGPredictor, Depends(get_predictor)]


app = FastAPI(lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    if getattr(request.app.state, "predictor", None) is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(status="ok", model_loaded=True)


@app.post("/predict", response_model=PredictionResponse)
def predict(shot: ShotFeatures, predictor: PredictorDep) -> PredictionResponse:
    proba = predictor.predict_proba(shot.model_dump())
    return PredictionResponse(xg=proba)
