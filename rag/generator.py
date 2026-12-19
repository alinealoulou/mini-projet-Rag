from groq import Groq
from rag.config import GROQ_API_KEY, LLM_MODEL, REASONING_EFFORT, TEMPERATURE

client = None


def get_client():
    global client
    if client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is missing: put it in the .env file (see .env.example)")
        client = Groq(api_key=GROQ_API_KEY)
    return client


def generate(messages, model=LLM_MODEL):
    params = {
        "model": model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_completion_tokens": 2048,
    }
    if "gpt-oss" in model:
        params["reasoning_effort"] = REASONING_EFFORT
    response = get_client().chat.completions.create(**params)
    return (response.choices[0].message.content or "").strip()


if __name__ == "__main__":
    reply = generate([
        {"role": "system", "content": "Réponds en une phrase courte, en français."},
        {"role": "user", "content": "Dis bonjour et donne ton nom de modèle."},
    ])
    print(f"Model : {LLM_MODEL}")
    print(f"Reply : {reply}")
