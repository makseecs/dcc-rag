from typing import List, Optional
from datetime import datetime, timedelta
from bson import ObjectId
from passlib.context import CryptContext
from jose import JWTError, jwt
from app.core.config import settings, db
from app.core.models import User

# Password Hashing Context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Password Hashing and Verification Functions
def hash_password(password: str) -> str:
    """
    Hash a plain-text password using bcrypt.
    """
    return pwd_context.hash(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a plain-text password against a hashed password.
    """
    return pwd_context.verify(plain_password, hashed_password)

# JWT Token Functions
def create_access_token(data: dict, expires_delta: timedelta = None):
    """
    Create a JWT access token.
    """
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=30)  # Default expiration: 30 minutes
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm="HS256")

def verify_token(token: str):
    """
    Verify a JWT token and extract the user ID.
    """
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=["HS256"])
        user_id: str = payload.get("sub")
        if user_id is None:
            return None
        return user_id
    except JWTError:
        return None

# User Management Services
async def create_user(username: str, email: str, password: str) -> dict:
    """
    Create a new user in the database.
    """
    print("Creating user")
    existing_user = await db.users.find_one({"email": email})
    if existing_user:
        raise ValueError("Email already registered")
    hashed_password_value = hash_password(password)
    user_data = User(username=username, email=email, password_hash=hashed_password_value, created_at=datetime.utcnow()).dict()
    result = await db.users.insert_one(user_data)
    return {"user_id": str(result.inserted_id), "message": "User registered successfully"}

async def authenticate_user(email: str, password: str) -> Optional[dict]:
    """
    Authenticate a user by email and password.
    """
    user = await db.users.find_one({"email": email})
    if not user or not verify_password(password, user["password_hash"]):
        return None
    return {"user_id": str(user["_id"]), "username": user["username"], "email": user["email"]}