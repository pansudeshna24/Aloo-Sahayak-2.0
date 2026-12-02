from datetime import (
    datetime,
    timedelta
)

# Session Expiry Duration
SESSION_TIMEOUT_MINUTES = 60


def create_session_expiry():

    return datetime.utcnow() + timedelta(

        minutes=SESSION_TIMEOUT_MINUTES
    )


def is_session_expired(expiry_time):

    return datetime.utcnow() > expiry_time


def get_remaining_session_time(expiry_time):

    remaining = expiry_time - datetime.utcnow()

    return max(

        int(remaining.total_seconds()),

        0
    )