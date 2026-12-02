from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from pydantic import BaseModel

from backend.database.db import get_db
from backend.database.models import User

from backend.auth.otp_service import (
    send_otp,
    verify_otp
)

from backend.auth.password_hash import hash_password


router = APIRouter(
    prefix="/auth",
    tags=["Auth"]
)


pending_signup_users = {}


class SignupRequest(BaseModel):

    username: str

    email: str

    password: str


class VerifySignupOtpRequest(BaseModel):

    email: str

    otp: str


@router.post("/signup")
async def signup(
    user_data: SignupRequest,
    db: Session = Depends(get_db)
):

    existing_user = db.query(User).filter(
        User.email == user_data.email
    ).first()

    if existing_user:

        raise HTTPException(
            status_code=400,
            detail="Email already registered"
        )

    existing_username = db.query(User).filter(
        User.username == user_data.username
    ).first()

    if existing_username:

        raise HTTPException(
            status_code=400,
            detail="Username already taken"
        )

    pending_signup_users[user_data.email] = {
        "username": user_data.username,
        "email": user_data.email,
        "password": user_data.password
    }

    await send_otp(user_data.email)

    return {
        "message": "OTP sent to email. Please verify OTP to complete signup."
    }


@router.post("/verify-signup-otp")
def verify_signup_otp(
    request: VerifySignupOtpRequest,
    db: Session = Depends(get_db)
):

    pending_user = pending_signup_users.get(request.email)

    if not pending_user:

        raise HTTPException(
            status_code=400,
            detail="Signup request not found. Please signup again."
        )

    is_verified, message = verify_otp(
        request.email,
        request.otp
    )

    if not is_verified:

        raise HTTPException(
            status_code=400,
            detail=message
        )

    existing_user = db.query(User).filter(
        User.email == request.email
    ).first()

    if existing_user:

        del pending_signup_users[request.email]

        raise HTTPException(
            status_code=400,
            detail="Email already registered"
        )

    new_user = User(
        username=pending_user["username"],
        email=pending_user["email"],
        hashed_password=hash_password(
            pending_user["password"]
        ),
        email_verified=True
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    del pending_signup_users[request.email]

    return {
        "message": "Signup completed successfully",
        "user_id": new_user.id,
        "email": new_user.email
    }