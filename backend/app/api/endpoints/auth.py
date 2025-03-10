from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from app.core.services.auth_service import (
    create_user,
    authenticate_user,
    hash_password,
    create_access_token,
    verify_token,
)
from app.core.models import User
from app.core.config import db
from datetime import timedelta

router = APIRouter(tags=["Authentication"])
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")


@router.post("/signup", response_model=dict)
async def signup(user: User):
    """
    Endpoint to register a new user.
    """
    print("Creating user")
    try:
        # Create a new user in the database
        result = await create_user(
            username=user.username, email=user.email, password=user.password_hash
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/login", response_model=dict)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """
    Endpoint to authenticate a user and generate an access token.
    """
    print("Logging in")
    user = await authenticate_user(email=form_data.username, password=form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Generate JWT token
    access_token_expires = timedelta(minutes=3000)
    access_token = create_access_token(
        data={"sub": user["user_id"]}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@router.post("/forgot-password", response_model=dict)
async def forgot_password(email: str):
    """
    Endpoint to handle forgot password requests.
    """
    user = await db.users.find_one({"email": email})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found"
        )

    # TODO: Implement password reset logic (e.g., send reset link via email)
    return {"message": "Password reset link sent to your email"}


@router.post("/reset-password", response_model=dict)
async def reset_password(token: str, new_password: str):
    """
    Endpoint to reset a user's password using a reset token.
    """
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token"
        )

    # Hash the new password and update the user's record
    hashed_password = hash_password(new_password)
    result = await db.users.update_one(
        {"_id": user_id}, {"$set": {"password_hash": hashed_password}}
    )
    if result.modified_count == 0:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update password",
        )

    return {"message": "Password updated successfully"}