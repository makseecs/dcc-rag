from fastapi import Header, APIRouter, Depends, HTTPException, status
from app.core.config import db
from app.core.models import UserChatSettings
from app.core.services.auth_service import verify_token
from datetime import datetime

router = APIRouter()  # Ensure this is named 'router'

@router.post("/save-settings", response_model=dict)
async def save_settings(settings: dict, authorization: str = Header(None)):
    """
    Save or update the user's chat settings in the database.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  # Extract the token from "Bearer <token>"
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    

    # Check if the user already has settings
    existing_settings = await db.userChatSettings.find_one({"user_id": user_id})

    # Prepare the document to insert or update
    settings_data = {
        "user_id": user_id,
        **settings,
        "updated_at": datetime.utcnow(),
    }

    if existing_settings:
        # Update existing settings
        result = await db.userChatSettings.update_one(
            {"_id": existing_settings["_id"]}, {"$set": settings_data}
        )
    else:
        # Insert new settings
        result = await db.userChatSettings.insert_one(settings_data)

    if result.acknowledged:
        return {"message": "Settings saved successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to save settings")    