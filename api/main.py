from fastapi import FastAPI

from api.routes import router


app = FastAPI(
    title="AetherVision API",
    description="Computer Vision inference API powered by EfficientNet-B0",
    version="1.0.0"
)


app.include_router(router)


@app.get("/")
def root():

    return {
        "message": "AetherVision API is running",
        "docs": "/docs"
    }