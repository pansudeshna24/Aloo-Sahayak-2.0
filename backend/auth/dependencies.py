from fastapi import (
    Depends,
    HTTPException,
    status
)

from fastapi.security import OAuth2PasswordBearer

from backend.auth.jwt_handler import verify_token

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/login"
)


def get_current_user(
    token: str = Depends(oauth2_scheme)
):

    # Verify JWT token
    payload = verify_token(token)

    if payload is None:

        raise HTTPException(

            status_code=status.HTTP_401_UNAUTHORIZED,

            detail="Invalid or Expired Token",

            headers={
                "WWW-Authenticate": "Bearer"
            }
        )

    # Extract user info safely
    user_email = payload.get("sub")

    user_id = payload.get("user_id")

    if user_email is None:

        raise HTTPException(

            status_code=status.HTTP_401_UNAUTHORIZED,

            detail="Invalid Token Payload"
        )

    return {

        "email": user_email,

        "user_id": user_id
    }