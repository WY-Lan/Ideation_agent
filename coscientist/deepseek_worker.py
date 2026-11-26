import json
import os
import sys
from pathlib import Path


def run(request: dict) -> dict[str, str]:
    try:
        from deepseek_harness import DeepSeekHarness
    except ImportError:
        return {"error": "DeepSeek Harness SDK is missing. Install requirements-deepseek.txt."}

    workspace = Path.cwd()
    try:
        with DeepSeekHarness(
            provider="deepseek-official",
            model=request["model"],
            cwd=str(workspace),
            dsh_home=str(workspace / ".dsh"),
            profile="sdk-minimal",
            patches=(str(Path(__file__).resolve().with_name("deepseek_worker.patch.yml")),),
            base_url=request["base_url"],
            api_key=os.environ["DEEPSEEK_API_KEY"],
            env={"DSH_SYSTEM_PROMPT": request["system_prompt"]},
        ) as harness:
            result = harness.run(request["prompt"])
    except Exception as error:
        return {"error": f"DeepSeek Harness SDK failed ({type(error).__name__}). Check the API key, endpoint, and model availability."}
    if result.finish_reason == "error" or not result.final_response:
        return {"error": "DeepSeek Harness turn failed. Check the API key, endpoint, and model availability."}
    return {"response": result.final_response}


if __name__ == "__main__":
    output = run(json.load(sys.stdin))
    print(json.dumps(output))
    sys.exit(int("error" in output))
