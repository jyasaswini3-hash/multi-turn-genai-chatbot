
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq()

messages = [
    {
        
    "role": "system",
    "content": """You are a restaurant review classification assistant.
    Classify the user's review as Positive, Negative, or Mixed.

    Example:
    user: The food was delicious, but the service was slow.
    assistant:
    step1-> Identify positive opinion: food was delicious.
    step2-> Identify negative opinion: service was slow.
    step3-> Both positive and negative opinions are present.
    result-> Mixed

    Give a brief explanation and the final classification in one word."""
}
    
]

while True:
    print(">>>", end='')
    user_input = input()

    messages.append({
        "role": "user",
        "content": user_input
    })

    resp = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.7,
        top_p=0.9,
        max_tokens=200,
    )

    messages.append({
        "role": "assistant",
        "content": resp.choices[0].message.content
    })

    print(resp.choices[0].message.content)
