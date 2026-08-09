from fastapi import APIRouter, File, UploadFile, HTTPException
from PIL import Image
import io

import torch

from inference.predict import load_model, predict_image
from api.schemas import PredictionResponse


router = APIRouter()

# Load the model once when the API starts.
model = load_model()


@router.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "AetherVision",
        "device": str(next(model.parameters()).device)
    }


@router.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict(
    file: UploadFile = File(...)
):

    try:

        contents = await file.read()

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        # Save temporary image
        temp_path = "temp/api_image.jpg"

        image.save(temp_path)

        predicted_class, confidence = predict_image(
            model,
            temp_path
        )

        return PredictionResponse(
            class_name=predicted_class,
            confidence=confidence,
            device=str(
                next(model.parameters()).device
            )
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )