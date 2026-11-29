
from llm_backend import generate_text

response = generate_text(
    prompt="Explain dry reforming of methane in three sentences.",
    system_prompt="You are a chemical engineering research assistant.",
    max_tokens=150
)

print("\nResearchPilot Response:\n")
print(response)
