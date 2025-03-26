from fastapi import WebSocket, WebSocketDisconnect
from jose import JWTError, jwt
import logging
from app.core.config import settings as config
from app.api.endpoints.chat import add_message_to_chat  # Ensure this import is correct

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SECRET_KEY = config.SECRET_KEY
ALGORITHM = "HS256"

async def websocket_chat_endpoint(websocket: WebSocket, token: str = None):
    if token is None:
        await websocket.close(code=1008, reason="Missing token")
        logger.info("WebSocket connection rejected: Missing token")
        return

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if user_id is None:
            await websocket.close(code=1008, reason="Invalid token")
            logger.info("WebSocket connection rejected: Invalid token")
            return
    except JWTError as e:
        await websocket.close(code=1008, reason="Token validation failed")
        logger.info(f"WebSocket connection rejected: Token validation failed - {str(e)}")
        return

    await websocket.accept()
    logger.info(f"WebSocket connection accepted for user: {user_id}")
    try:
        while True:
            data = await websocket.receive_json()
            logger.info(f"Received message from frontend: {data}")
            async for response in add_message_to_chat(
                chat_id=data["chat_id"],
                role=data["role"],
                content=data["content"],
                user_id=user_id,
                title=data.get("title"),
                doc_id=data.get("doc_id"),
            ):
                await websocket.send_json(response)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")
        await websocket.send_json({"error": str(e)})
    finally:
        await websocket.close()