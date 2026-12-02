from backend.services.groq_service import generate_answer

response = generate_answer(
    "What is potato late blight?"
)

print(response)