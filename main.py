from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

print("Type 'exit' or 'quit' to stop.")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    prompt = f"User: {user_input}\nAI:"
    outputs = generator(
        prompt,
        max_new_tokens=100,
        truncation=True,
        temperature=0.7,
        top_p=0.9,
        num_return_sequences=1,
        pad_token_id=50256
    )

    generated_text = outputs[0]['generated_text']
    ai_reply = generated_text[len(prompt):].strip()

    print(f"AI: {ai_reply}\n")
