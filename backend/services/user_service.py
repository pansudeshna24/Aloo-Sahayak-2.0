from datetime import (
    datetime,
    timedelta
)

from sqlalchemy.orm import Session

from backend.database.models import User


MAX_FAILED_ATTEMPTS = 5

LOCK_TIME_MINUTES = 15


def get_user_profile(
    user_id: int,
    db: Session
):

    user = db.query(User).filter(
        User.id == user_id
    ).first()

    if not user:

        return {
            "success": False,
            "message": "User Not Found"
        }

    return {
        "success": True,
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "phone_number": user.phone_number,
            "otp_verified": user.otp_verified,
            "created_at": user.created_at
        }
    }


def increment_failed_attempts(
    user,
    db: Session
):

    user.failed_attempts = (user.failed_attempts or 0) + 1

    if user.failed_attempts >= MAX_FAILED_ATTEMPTS:

        user.account_locked_until = datetime.utcnow() + timedelta(
            minutes=LOCK_TIME_MINUTES
        )

    db.commit()
    db.refresh(user)

    return user


def reset_failed_attempts(
    user,
    db: Session
):

    user.failed_attempts = 0

    user.account_locked_until = None

    db.commit()
    db.refresh(user)

    return user


def is_account_locked(user):

    if not user.account_locked_until:

        return False

    if user.account_locked_until > datetime.utcnow():

        return True

    return False