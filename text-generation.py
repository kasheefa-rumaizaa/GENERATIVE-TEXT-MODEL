# Import pipeline from transformers
from transformers import pipeline

print("Loading GPT model...")

# Load GPT-2 model
generator = pipeline(
    "text-generation",
    model="gpt2"
)

# User topic input
topic = input("Enter a topic: ")

print("\nGenerating text...\n")

# Generate paragraph
result = generator(
    topic,
    max_length=8000,
    num_return_sequences=1,
    truncation=True,
    pad_token_id=50256
)

# Print generated text
print(result[0]["generated_text"])