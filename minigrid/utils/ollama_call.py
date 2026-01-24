# ollama_call.py
import json
import os
import time
import urllib.request
import urllib.error
from typing import Any, Dict, Optional


def _ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _save_json(path: str, obj: Any) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _http_post_json(url: str, payload: Dict[str, Any], timeout_s: int = 120) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def _extract_first_json_object(text: str) -> str:
    """
    Phi-3 may sometimes include extra text.
    This extracts the first {...} block.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output")
    return text[start : end + 1]


def ollama_generate_json(
    prompt: str,
    model: str = "phi3:mini",
    host: str = "http://localhost:11434",
    timeout_s: int = 180,
    num_retries: int = 2,
    temperature: float = 0.0,
    top_p: float = 0.9,
    log_dir: str = "ollama_logs",
    log_tag: Optional[str] = None,
    save_latest: bool = True,
) -> Dict[str, Any]:
    """
    Calls Ollama /api/generate with format=json and stream=false.
    Logs prompt + raw response + meta.

    Returns a dict parsed from the model's JSON output.
    """
    base_url = host.rstrip("/")
    url = f"{base_url}/api/generate"

    _ensure_dir(log_dir)

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": float(temperature),
            "top_p": float(top_p),
        },
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    tag = log_tag or "run"
    base = f"{ts}_{tag}"

    prompt_path = os.path.join(log_dir, f"{base}_prompt.json")
    _save_json(prompt_path, payload)
    if save_latest:
        _save_json(os.path.join(log_dir, "latest_prompt.json"), payload)

    start = time.time()
    last_err: Optional[Exception] = None

    for attempt in range(num_retries + 1):
        try:
            out = _http_post_json(url, payload, timeout_s=timeout_s)
            duration_s = time.time() - start

            resp_path = os.path.join(log_dir, f"{base}_response.json")
            _save_json(resp_path, out)
            if save_latest:
                _save_json(os.path.join(log_dir, "latest_response.json"), out)

            meta = {
                "ok": True,
                "url": url,
                "model": model,
                "timeout_s": timeout_s,
                "retries": num_retries,
                "attempt_used": attempt,
                "duration_s": duration_s,
                "prompt_file": prompt_path,
                "response_file": resp_path,
            }
            _save_json(os.path.join(log_dir, f"{base}_meta.json"), meta)
            if save_latest:
                _save_json(os.path.join(log_dir, "latest_meta.json"), meta)

            # Ollama /api/generate returns "response" as a JSON string when format="json"
            if "response" not in out:
                raise ValueError(f"Ollama response missing 'response' field: keys={list(out.keys())}")

            resp_text = out["response"]
            if isinstance(resp_text, dict):
                return resp_text
            if not isinstance(resp_text, str):
                raise ValueError(f"Unexpected type for 'response': {type(resp_text)}")

            try:
                return json.loads(resp_text)
            except json.JSONDecodeError:
                return json.loads(_extract_first_json_object(resp_text))

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < num_retries:
                time.sleep(0.5 * (attempt + 1))
                continue

            duration_s = time.time() - start
            meta = {
                "ok": False,
                "url": url,
                "model": model,
                "timeout_s": timeout_s,
                "retries": num_retries,
                "attempt_used": attempt,
                "duration_s": duration_s,
                "error": repr(e),
                "prompt_file": prompt_path,
            }
            _save_json(os.path.join(log_dir, f"{base}_meta.json"), meta)
            if save_latest:
                _save_json(os.path.join(log_dir, "latest_meta.json"), meta)

            raise RuntimeError(f"Ollama call failed after retries: {e}") from e

    raise RuntimeError(f"Ollama call failed: {last_err}")


def build_phi3_prompt_for_shaping(
    phase_idx: int,
    phase_summary: Dict[str, Any],
    current_config: Dict[str, Any],
    prev_phase_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Output ONLY valid JSON with keys:
      {
        "suggested": { "weights": {...}, "gates": {...} },
        "note": "..."
      }

    IMPORTANT: allow 0 / negative weights to prevent farming.
    """
    current_weights = dict(current_config.get("weights", {}))
    current_gates = dict(current_config.get("gates", {}))

    allowed_weight_keys = list(current_weights.keys())

    # Gate schema keys we accept
    gate_schema = {
        "max_reward_per_event_per_episode": {
            # per-event integer caps; 0 disables that event reward entirely
            "key_bonus": "int",
            "pickup_bonus": "int",
            "unlock_bonus": "int",
            "open_bonus": "int",
            "toggle_bonus": "int",
            "drop_penalty": "int",
            "progress_bonus": "int",
            "idle_penalty": "int",
            "spin_penalty": "int",
            "goal_bonus": "int",
        },
        "max_total_shaping_per_episode": "number",
        "enable_progress": "bool",
    }

    instructions = [
        "Return ONLY valid JSON. No markdown. No extra text.",
        "Top-level keys must be exactly: suggested, note.",
        "suggested must be an object with keys: weights, gates.",
        "weights must include ONLY these keys: " + ", ".join(allowed_weight_keys),
        "Each weight value must be a number (can be 0 or negative).",
        "gates must follow this schema: " + json.dumps(gate_schema),
        "Do not change weights wildly unless necessary: for each weight keep within [0.25x, 4.0x] of current value, except you may set pickup_bonus to 0 or negative if pickup/drop is high.",
        "If pickup+drop are high while door_opened and goal_reached are low, reduce pickup_bonus (possibly <=0), set drop_penalty negative, and set max_reward_per_event_per_episode.pickup_bonus to 0 or 1.",
        "If toggle_on_door is near 0 and door_opened is 0, increase toggle_bonus and open_bonus, and allow up to 5 toggle_bonus per episode.",
        "If success_rate is high and avg_steps is low, reduce dense shaping: decrease progress_bonus and toggle_bonus caps gradually.",
    ]

    prompt_obj = {
        "role": "reward_shaping_teacher",
        "phase_idx": phase_idx,
        "instructions": instructions,
        "current_config": {
            "weights": current_weights,
            "gates": current_gates,
        },
        "phase_summary": phase_summary,
        "prev_phase_summary": prev_phase_summary,
        "output_schema": {
            "suggested": {
                "weights": {k: "number" for k in allowed_weight_keys},
                "gates": gate_schema,
            },
            "note": "string",
        },
    }

    return json.dumps(prompt_obj, ensure_ascii=False)
