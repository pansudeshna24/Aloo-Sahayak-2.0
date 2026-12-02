from sqlalchemy import (
    Column,
    Integer,
    String,
    Boolean,
    DateTime,
    Text,
    ForeignKey
)

from sqlalchemy.ext.declarative import declarative_base

from datetime import datetime

Base = declarative_base()


class User(Base):

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)

    username = Column(String, unique=True, nullable=False)

    email = Column(String, unique=True, nullable=False)

    hashed_password = Column(String, nullable=False)

    google_id = Column(String, nullable=True)

    phone_number = Column(String, nullable=True)

    otp_verified = Column(Boolean, default=False)

    email_verified = Column(Boolean, default=False)

    failed_attempts = Column(Integer, default=0)

    account_locked_until = Column(DateTime, nullable=True)

    refresh_token = Column(String, nullable=True)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )


class SessionTable(Base):

    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id")
    )

    jwt_token = Column(String)

    expires_at = Column(DateTime)

    active = Column(Boolean, default=True)


class Feedback(Base):

    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id")
    )

    feedback_text = Column(Text)

    rating = Column(Integer)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

class ChatHistory(Base):

    __tablename__ = "chat_history"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    question = Column(
        Text,
        nullable=False
    )

    answer = Column(
        Text,
        nullable=False
    )

    language = Column(
        String,
        default="en"
    )

    confidence = Column(
        String
    )

    sources = Column(
        Text
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )


class DiagnosisHistory(Base):

    __tablename__ = "diagnosis_history"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    image_name = Column(
        String
    )

    disease = Column(
        String
    )

    confidence = Column(
        String
    )

    treatment = Column(
        Text
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )