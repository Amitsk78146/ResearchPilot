from paper_summarizer import ask_llm

response = ask_llm(
    "Explain why catalyst stability is important in "
    "dry reforming of methane in three sentences.",
    max_tokens=150
)

print("\nResearchPilot Summariser Backend Test:\n")
print(response)