from sqlalchemy.orm import Session

from backend.database.models import Feedback


def process_feedback(

    user_id: int,

    feedback_text: str,

    rating: int,

    db: Session
):

    # Validate Rating
    if rating < 1 or rating > 5:

        return {

            "success": False,

            "message": "Rating must be between 1 and 5"
        }

    # Save Feedback
    feedback = Feedback(

        user_id=user_id,

        feedback_text=feedback_text,

        rating=rating
    )

    db.add(feedback)

    db.commit()

    db.refresh(feedback)

    return {

        "success": True,

        "message": "Feedback Saved Successfully",

        "feedback_id": feedback.id
    }