from fastapi import APIRouter, HTTPException
from app.core.config import settings
from app.core.models import SettingsUpdate
from datetime import datetime

router = APIRouter()  # Ensure this is named 'router'

@router.get("/get-settings")
def get_settings():
    return settings.dict()

@router.patch("/update-settings")
def update_settings(update: SettingsUpdate):
    try:
        update_dict = update.dict(exclude_unset=True)
        if "llm_model_name" in update_dict:
            update_dict["MODEL_NAME"] = update_dict.pop("llm_model_name")
        for key, value in update_dict.items():
            setattr(settings, key.upper(), value)
        return {"message": "Settings updated"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))