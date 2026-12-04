import os
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


client = OpenAI(
    api_key=os.environ.get("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[{"role": "user", "content": "Do you have an understanding of AGENTIC AI workflows and in the implementation in BUILDING HVAC over Rule based and MPC baselines."}],
)


print(response.choices[0].message.content)
