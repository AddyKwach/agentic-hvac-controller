import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Open your .env file and load the secret keys
load_dotenv()

# 2. Set up the messenger to call Google's Gemini server
client = OpenAI(
    api_key=os.environ.get("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# 3. Send one short test message to Gemini
response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[{"role": "user", "content": "Do you have an understanding of AGENTIC AI workflows and in the implementation in BUILDING HVAC over Rule based and MPC baselines."}],
)

# 4. Print Gemini's reply in your terminal
print(response.choices[0].message.content)