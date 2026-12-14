import json        # Saves our log data in JSON format
import os          # Reads secret keys from our computer
import traceback   # Captures the exact error message if code breaks
from dotenv import load_dotenv
from openai import OpenAI

# 1. Open the .env file and load our secret API keys
load_dotenv()

# 2. Set up the connection to Google Gemini
MODEL_NAME = "gemini-3.5-flash-lite"
client = OpenAI(
    api_key=os.environ.get("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# 3. Our 3 small HVAC tasks and 5 tests to grade each one
TASKS = [
    {
        "name": "keep_temp_safe",
        "prompt": (
            "Write a simple Python function called keep_temp_safe(temp). "
            "If temp is below 18, return 18. "
            "If temp is above 26, return 26. "
            "Otherwise return temp. "
            "Return only Python code, no explanations."
        ),
        "tests": """
assert keep_temp_safe(22) == 22
assert keep_temp_safe(30) == 26
assert keep_temp_safe(10) == 18
assert keep_temp_safe(18) == 18
assert keep_temp_safe() == 26
""",
    },
    {
        "name": "check_room_temp",
        "prompt": (
            "Write a simple Python function called check_room_temp(temp). "
            "If temp is below 20, return 'COLD'. "
            "If temp is above 24, return 'HOT'. "
            "Otherwise return 'OK'. "
            "Return only Python code, no explanations."
        ),
        "tests": """
assert check_room_temp(22) == "OK"
assert check_room_temp(17) == "COLD"
assert check_room_temp(28) == "HOT"
assert check_room_temp(20) == "OK"
assert check_room_temp(None) == "OK"
""",
    },
    {
        "name": "average_temp",
        "prompt": (
            "Write a simple Python function called average_temp(temps) "
            "that takes a list of temperatures and returns the average rounded to 1 decimal place. "
            "If the list is empty, return 0. "
            "Return only Python code, no explanations."
        ),
        "tests": """
assert average_temp([20, 22, 24]) == 22.0
assert average_temp([21, 22]) == 21.5
assert average_temp([20, 20, 21]) == 20.3
assert average_temp([]) == 0
assert average_temp([19, , 37]) == 19.0
""",
    },
]


# 4. Helper function that tests Gemini's code against our 5 asserts
def check_code(code, tests):
    box = {}  # Empty workspace to safely run the code
    try:
        exec(code, box)   # Load Gemini's function into the workspace
        exec(tests, box)  # Run our 5 tests on that function
        return True, ""   # All tests passed, no error
    except Exception:
        return False, traceback.format_exc()  # Test failed, return the exact error


# 5. Open a diary file to save every try (one JSON record per line)
log_file = open("logs/week1_checkpoint.jsonl", "w", encoding="utf-8")

# 6. Main agent loop: go through each of the 3 tasks one by one
for task in TASKS:
    print("\nTask:", task["name"])

    # Start with the original task prompt
    chat = [{"role": "user", "content": task["prompt"]}]

    # Give Gemini up to 3 tries to pass all tests
    for attempt in range(1, 4):
        # Send the prompt to Gemini and get the text reply
        response = client.chat.completions.create(model=MODEL_NAME, messages=chat)
        reply = response.choices[0].message.content or ""

        # Clean out ```python and ``` markers if Gemini added them
        code = reply.replace("```python", "").replace("```", "").strip()

        # Run our 5 tests on Gemini's code
        passed, error = check_code(code, task["tests"])

        # Save all details of this try into our log file
        log_entry = {
            "model": response.model,
            "task": task["name"],
            "attempt": attempt,
            "prompt": chat[-1]["content"],
            "reply": reply,
            "passed": passed,
            "error": error,
            "total_tokens": response.usage.total_tokens,
        }
        log_file.write(json.dumps(log_entry) + "\n")

        # If all 5 tests passed, stop trying this task and move to the next one
        if passed:
            print(f"  Try {attempt}: PASSED")
            break

        # If a test failed, ask Gemini to reflect on the error and try again
        else:
            print(f"  Try {attempt}: FAILED, reflecting...")
            reflection_prompt = (
                f"Original task: {task['prompt']}\n\n"
                f"Your previous code:\n{code}\n\n"
                f"Test error:\n{error}\n\n"
                "Reflect on what went wrong, fix the bug, and return only Python code."
            )
            chat = [{"role": "user", "content": reflection_prompt}]

# 7. Close the log file when all tasks are done
log_file.close()
print("\nFinished! Log saved to logs/week1_checkpoint.jsonl")