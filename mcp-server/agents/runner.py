import sys
import os
import json
import anyio
from contextlib import redirect_stdout

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from agents.orchestrator import run_agent
from agents.prompt_agent import generate_dataset_from_prompt, chat_with_dataset


import math


def sanitize_for_json(obj):
    """
    Recursively replaces NaN and infinite float values with None (JSON null)
    to guarantee strictly valid RFC 8259 JSON compliance.
    """
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


async def main():
    if len(sys.argv) < 2:
        print(json.dumps({
            "success": False,
            "error": "Arguments not provided"
        }))
        return

    # Mode 1: AI Prompt Dataset Generation & Analysis
    if sys.argv[1] == "--prompt-generate":
        if len(sys.argv) < 3:
            print(json.dumps({
                "success": False,
                "error": "Prompt text required"
            }))
            return
        user_prompt = sys.argv[2]
        output_path = sys.argv[3] if len(sys.argv) > 3 else None
        try:
            with redirect_stdout(sys.stderr):
                gen_res = generate_dataset_from_prompt(user_prompt, output_path)
                analysis_res = await run_agent(gen_res["filePath"])

            out_data = {
                "success": True,
                "source": "prompt",
                "prompt": user_prompt,
                "filePath": gen_res["filePath"],
                "data": analysis_res
            }
            print(json.dumps(sanitize_for_json(out_data), ensure_ascii=False))
        except Exception as e:
            print(json.dumps({
                "success": False,
                "error": str(e)
            }))
        return

    # Mode 2: AI Chat with Dataset
    if sys.argv[1] == "--chat":
        if len(sys.argv) < 3:
            print(json.dumps({
                "success": False,
                "error": "Question required"
            }))
            return
        question = sys.argv[2]
        file_path = sys.argv[3] if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else None
        summary = None
        if len(sys.argv) > 4 and os.path.exists(sys.argv[4]):
            try:
                with open(sys.argv[4], "r", encoding="utf-8") as f:
                    summary = json.load(f)
            except Exception:
                pass
        history = None
        if len(sys.argv) > 5 and os.path.exists(sys.argv[5]):
            try:
                with open(sys.argv[5], "r", encoding="utf-8") as f:
                    history = json.load(f)
            except Exception:
                pass
        try:
            with redirect_stdout(sys.stderr):
                answer = chat_with_dataset(question, file_path=file_path, dataset_summary=summary, history=history)
            print(json.dumps({
                "success": True,
                "answer": answer
            }, ensure_ascii=True))
        except Exception as e:
            print(json.dumps({
                "success": False,
                "error": str(e)
            }))
        return

    # Mode 3: Standard File Analysis
    file_path = os.path.abspath(sys.argv[1])

    if not os.path.exists(file_path):
        print(json.dumps({
            "success": False,
            "error": f"Dataset not found: {file_path}"
        }))
        return

    try:
        with redirect_stdout(sys.stderr):
            result = await run_agent(file_path)

        out_data = {
            "success": True,
            "data": result
        }
        print(json.dumps(sanitize_for_json(out_data), ensure_ascii=False))

    except Exception as e:
        print(json.dumps({
            "success": False,
            "error": str(e)
        }))


if __name__ == "__main__":
    anyio.run(main)

