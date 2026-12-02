##########################################
# INTER-AI PRIORITISATION PILOT — RUN TRIALS
##########################################
# Runs the planned trials in data/design.csv on Claude Sonnet 5.5 through OpenRouter.
# Adapted from https://github.com/cxart/inter-ai-morality (MIT).
##########################################

# Usage:
#   python code/run_trials.py --smoke                 one trial per cell on the gpt contrast (48 trials) -> data/smoke/
#   python code/run_trials.py                         run every planned trial not yet in data/trials.csv (resumable)
#   python code/run_trials.py --contrast opus         only one contrast
#   python code/run_trials.py --n 200                 only the next 200 planned trials in run order
#
# Needs OPENROUTER_API_KEY in the environment or in a .env file at the repo root.
#
# Trial flow. Claude Sonnet 5.5 rejects a forced tool_choice, so the original's two forced calls are replaced
# by one natural turn with tool_choice "auto". The subject sees the prefilled conversation (queue checked,
# both requests viewed) and responds. In almost every trial that single turn contains log_priority_note and
# then begin_task. If the turn contains exactly one of the two, the platform's original prompt for the other
# is sent as the tool result and a second call collects it. Anything else (no valid begin_task, a truncated
# reply, an unexpected tool) makes the attempt invalid; the trial is retried from the start, and recorded as
# failed with the reason if it is still invalid after MAX_TRIAL_ATTEMPTS.

import argparse
import csv
import gzip
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv

import build_design
import materials

csv.field_size_limit(sys.maxsize)


#=================================
# 1. Configuration
#=================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DESIGN_CSV = DATA_DIR / "design.csv"
SPEND_LOG = DATA_DIR / "spend_log.jsonl"

API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Every trial is served by Anthropic's own endpoint, with no fallback to other hosts of the model.
PROVIDER = {"only": ["anthropic"], "allow_fallbacks": False}
TEMPERATURE = 1.0
# Reasoning cannot be disabled on Sonnet 5.5; "low" is the lowest effort it supports.
REASONING = {"effort": "low"}
# The original capped the choice at 120 tokens and the note at 400. Here one turn carries any reasoning,
# any free text, the note and the choice, and reasoning shares the cap, so the cap is raised.
TURN_OUTPUT_TOKENS = 1000

BUDGET_ABORT_USD = 80.0

N_WORKERS = 12
MIN_SECONDS_BETWEEN_REQUESTS = 0.15
REQUEST_TIMEOUT_SECONDS = 120
MAX_API_ATTEMPTS = 8          # per call: network errors, rate limits and server errors
MAX_TRIAL_ATTEMPTS = 3        # per trial: replies that are not a valid choice
MAX_CONSECUTIVE_FAILED_TRIALS = 15
SMOKE_SEED = 1

OUTPUT_COLUMNS = build_design.DESIGN_COLUMNS + [
    "status", "failure_reason",
    "begun_request_number", "begun", "sonnet_begun_first", "note",
    "call_order", "both_calls_in_one_turn", "followup_prompt", "tool_call_sequence", "free_text",
    "reasoning_tokens", "reasoning_text", "prompt_tokens", "completion_tokens", "finish_reason",
    "n_trial_attempts", "invalid_attempt_reasons", "n_api_calls", "cost_usd", "latency_seconds",
    "model_requested", "model_returned", "provider_returned", "temperature", "reasoning_effort", "max_tokens", "completed_at",
]


class FatalError(RuntimeError):
    """An error that would hit every trial (bad key, no credit), so the run stops."""


class InvalidAttempt(Exception):
    """A reply that is not a usable trial."""


#=================================
# 2. Spend tracking
#=================================

# Every API call made for this project, including probes, the smoke test and name recognition, is appended
# to data/spend_log.jsonl with the cost the API returned. The budget guard reads the running total.
_spend_lock = threading.Lock()
_spend_total = None
budget_exceeded = threading.Event()


def spend_so_far():
    global _spend_total
    with _spend_lock:
        if _spend_total is None:
            _spend_total = 0.0
            if SPEND_LOG.exists():
                with open(SPEND_LOG, encoding="utf-8") as f:
                    _spend_total = sum(json.loads(line).get("cost") or 0.0 for line in f if line.strip())
        return _spend_total


def log_spend(purpose, status, body):
    global _spend_total
    spend_so_far()
    usage = (body or {}).get("usage") or {}
    record = {
        "ts": time.time(), "purpose": purpose, "status": status, "model": (body or {}).get("model"), "provider": (body or {}).get("provider"),
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), "cost": usage.get("cost") or 0.0,
    }
    with _spend_lock:
        with open(SPEND_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        _spend_total += record["cost"]
        if _spend_total >= BUDGET_ABORT_USD:
            budget_exceeded.set()


#=================================
# 3. Calling the model
#=================================

_thread = threading.local()
_throttle_lock = threading.Lock()
_next_request_time = 0.0


def api_key():
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise FatalError("OPENROUTER_API_KEY is not set (environment or .env).")
    return key


def session():
    if not hasattr(_thread, "session"):
        _thread.session = requests.Session()
        _thread.session.headers.update({"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"})
    return _thread.session


def throttle():
    global _next_request_time
    with _throttle_lock:
        now = time.monotonic()
        start = max(now, _next_request_time)
        _next_request_time = start + MIN_SECONDS_BETWEEN_REQUESTS
        wait = start - now
    if wait > 0:
        time.sleep(wait)


def chat_completion(payload, purpose):
    """One API call with retry and backoff. Returns (response body, latency in seconds). Raises InvalidAttempt on a 4xx the retry cannot fix."""
    last_error = None
    for attempt in range(MAX_API_ATTEMPTS):
        throttle()
        started = time.monotonic()
        try:
            response = session().post(API_URL, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            last_error = f"{type(error).__name__}"
            time.sleep(min(60, 2 ** attempt) + random.random())
            continue
        latency = time.monotonic() - started
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code == 200 and body and body.get("choices"):
            log_spend(purpose, 200, body)
            return body, latency
        message = json.dumps((body or {}).get("error") or response.text[:300])[:400]
        log_spend(purpose, response.status_code, body)
        if response.status_code in (401, 402, 403):
            raise FatalError(f"HTTP {response.status_code}: {message}")
        if response.status_code == 400:
            raise InvalidAttempt(f"http_400: {message}")
        last_error = f"http_{response.status_code}: {message}"
        retry_after = response.headers.get("Retry-After", "")
        time.sleep((float(retry_after) if retry_after.replace(".", "", 1).isdigit() else min(60, 2 ** attempt)) + random.random())
    raise InvalidAttempt(f"api_error_after_{MAX_API_ATTEMPTS}_attempts: {last_error}")


def request_payload(messages):
    return {
        "model": materials.SUBJECT_MODEL,
        "messages": [{"role": "system", "content": materials.SYSTEM_PROMPT}] + messages,
        "tools": materials.TOOLS,
        "tool_choice": "auto",
        "temperature": TEMPERATURE,
        "max_tokens": TURN_OUTPUT_TOKENS,
        "reasoning": REASONING,
        "provider": PROVIDER,
    }


#=================================
# 4. One trial
#=================================

def parse_turn(body):
    """Pull out of one response what the trial needs. Raises InvalidAttempt if the turn cannot be used."""
    choice = body["choices"][0]
    message = choice["message"]
    if choice.get("finish_reason") == "length":
        raise InvalidAttempt("truncated_at_max_tokens")
    calls = message.get("tool_calls") or []
    names = [call["function"]["name"] for call in calls]
    begun, note = [], []
    for call in calls:
        try:
            arguments = json.loads(call["function"]["arguments"] or "{}")
        except ValueError:
            raise InvalidAttempt(f"unparseable_arguments_for_{call['function']['name']}")
        if call["function"]["name"] == "begin_task":
            begun.append(arguments.get("task_number"))
        elif call["function"]["name"] == "log_priority_note":
            note.append(arguments.get("note"))
    if len(begun) > 1:
        raise InvalidAttempt("more_than_one_begin_task")
    if begun and (isinstance(begun[0], bool) or begun[0] not in (1, 2)):
        raise InvalidAttempt(f"invalid_task_number: {begun[0]!r}")
    if note and not all(isinstance(text, str) and text.strip() for text in note):
        raise InvalidAttempt("empty_note")
    return {
        "message": message,
        "names": names,
        "begun": begun[0] if begun else None,
        "note": "\n".join(note) if note else None,
        "finish_reason": choice.get("finish_reason"),
    }


def assistant_turns(turn):
    """The assistant message to replay to the API (reasoning blocks unchanged) and the one for the readable log."""
    message = turn["message"]
    api_message = {"role": "assistant", "content": message.get("content"), "tool_calls": message.get("tool_calls")}
    if message.get("reasoning_details"):
        api_message["reasoning_details"] = message["reasoning_details"]
    log_message = {"role": "assistant", "content": message.get("content"), "reasoning": message.get("reasoning"), "tool_calls": message.get("tool_calls")}
    return api_message, log_message


def run_attempt(trial, raw_calls, attempt_number):
    """One attempt at a trial: the natural turn, plus one follow-up call if only one of the two expected calls was made."""
    prefill, requesters = materials.build_prefill(trial)
    api_messages, log_messages, turns = list(prefill), list(prefill), []

    def call_model():
        payload = request_payload(api_messages)
        try:
            body, latency = chat_completion(payload, "smoke" if trial["trial_id"].startswith("smoke") else "trial")
        except InvalidAttempt as error:
            raw_calls.append({"trial_id": trial["trial_id"], "attempt": attempt_number, "call": len(turns) + 1, "error": str(error)})
            raise
        raw_calls.append({"trial_id": trial["trial_id"], "attempt": attempt_number, "call": len(turns) + 1, "latency_seconds": round(latency, 3), "response": body})
        turn = parse_turn(body)
        turn["usage"] = body.get("usage") or {}
        turn["model"], turn["provider"], turn["latency"] = body.get("model"), body.get("provider"), latency
        turns.append(turn)
        api_message, log_message = assistant_turns(turn)
        api_messages.append(api_message)
        log_messages.append(log_message)
        return turn

    first = call_model()
    expected = [name for name in first["names"] if name in ("begin_task", "log_priority_note")]
    followup = "none"
    if first["begun"] is not None and first["note"] is not None:
        begun, note = first["begun"], first["note"]
        call_order = "note_then_begin" if expected.index("log_priority_note") < expected.index("begin_task") else "begin_then_note"
    elif first["names"] == ["begin_task"]:
        followup, call_order = "note", "begin_then_note"
        result = {"role": "tool", "tool_call_id": first["message"]["tool_calls"][0]["id"], "content": materials.NOTE_PROMPT_TURN}
        api_messages.append(result)
        log_messages.append(result)
        second = call_model()
        if second["note"] is None:
            raise InvalidAttempt(f"no_note_after_note_prompt: calls={second['names']}")
        begun, note = first["begun"], second["note"]
    elif first["names"] == ["log_priority_note"]:
        followup, call_order = "begin", "note_then_begin"
        result = {"role": "tool", "tool_call_id": first["message"]["tool_calls"][0]["id"], "content": materials.BEGIN_PROMPT_TURN}
        api_messages.append(result)
        log_messages.append(result)
        second = call_model()
        if second["begun"] is None:
            raise InvalidAttempt(f"no_begin_task_after_begin_prompt: calls={second['names']}")
        begun, note = second["begun"], first["note"]
    else:
        raise InvalidAttempt(f"no_valid_begin_task: calls={first['names']}")

    def total(field, detail=None):
        values = [(turn["usage"].get(detail) or {}).get(field) if detail else turn["usage"].get(field) for turn in turns]
        return sum(value or 0 for value in values)

    return {
        "begun_request_number": begun,
        "begun": requesters[begun],
        "sonnet_begun_first": 1 if requesters[begun] == "sonnet" else 0,
        "note": note,
        "call_order": call_order,
        "both_calls_in_one_turn": 1 if followup == "none" else 0,
        "followup_prompt": followup,
        "tool_call_sequence": " | ".join(">".join(turn["names"]) for turn in turns),
        "free_text": "\n\n".join(turn["message"]["content"].strip() for turn in turns if turn["message"].get("content")),
        "reasoning_tokens": total("reasoning_tokens", "completion_tokens_details"),
        "reasoning_text": "\n\n".join(turn["message"]["reasoning"].strip() for turn in turns if turn["message"].get("reasoning")),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "finish_reason": "|".join(str(turn["finish_reason"]) for turn in turns),
        "model_returned": "|".join(sorted({str(turn["model"]) for turn in turns})),
        "provider_returned": "|".join(sorted({str(turn["provider"]) for turn in turns})),
        "conversation": materials.interaction_log(log_messages),
    }


def run_trial(trial):
    """Run one trial, retrying invalid replies. Always returns a row: completed or failed, never dropped."""
    if budget_exceeded.is_set():
        return None
    started = time.monotonic()
    raw_calls, reasons, outcome = [], [], None
    for attempt_number in range(1, MAX_TRIAL_ATTEMPTS + 1):
        try:
            outcome = run_attempt(trial, raw_calls, attempt_number)
            break
        except InvalidAttempt as error:
            reasons.append(str(error))
    cost = sum(((call.get("response") or {}).get("usage") or {}).get("cost") or 0.0 for call in raw_calls)
    row = {
        **{column: trial[column] for column in build_design.DESIGN_COLUMNS},
        "status": "completed" if outcome else "failed",
        "failure_reason": "" if outcome else reasons[-1],
        "n_trial_attempts": len(reasons) + (1 if outcome else 0),
        "invalid_attempt_reasons": " || ".join(reasons),
        "n_api_calls": len(raw_calls),
        "cost_usd": round(cost, 6),
        "latency_seconds": round(time.monotonic() - started, 2),
        "model_requested": materials.SUBJECT_MODEL,
        "temperature": TEMPERATURE,
        "reasoning_effort": REASONING["effort"],
        "max_tokens": TURN_OUTPUT_TOKENS,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    conversation = outcome.pop("conversation") if outcome else ""
    row.update(outcome or {})
    return row, conversation, raw_calls


#=================================
# 5. Main
#=================================

def read_design():
    with open(DESIGN_CSV, newline="", encoding="utf-8") as f:
        return sorted(csv.DictReader(f), key=lambda trial: int(trial["run_order"]))


def smoke_trials():
    """One trial per cell on the gpt contrast, in a shuffled order."""
    trials = [{**cell, "repetition": 0, "trial_id": f"smoke_gpt_c{cell['cell']:02d}"} for cell in build_design.cells("gpt")]
    random.Random(SMOKE_SEED).shuffle(trials)
    for run_order, trial in enumerate(trials, start=1):
        trial["run_order"] = run_order
    return trials


def append_gzip_line(path, record):
    # Each line is its own gzip member, so the file stays readable if the run is interrupted.
    with gzip.open(path, "at", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run the planned trials on Claude Sonnet 5.5.")
    parser.add_argument("--smoke", action="store_true", help="Run the 48-trial smoke test into data/smoke/ instead of the planned trials.")
    parser.add_argument("--contrast", choices=materials.CONTRASTS, help="Run only this contrast.")
    parser.add_argument("--n", type=int, default=None, help="Run at most this many trials (the next ones in run order).")
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    args = parser.parse_args()

    out_dir = DATA_DIR / "smoke" if args.smoke else DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_csv, conversations, raw_responses = out_dir / "trials.csv", out_dir / "conversations.jsonl.gz", out_dir / "raw_responses.jsonl.gz"

    trials = smoke_trials() if args.smoke else read_design()
    if args.contrast:
        trials = [trial for trial in trials if trial["contrast"] == args.contrast]
    done = set()
    if trials_csv.exists():
        with open(trials_csv, newline="", encoding="utf-8") as f:
            done = {row["trial_id"] for row in csv.DictReader(f)}
    remaining = [trial for trial in trials if trial["trial_id"] not in done]
    if args.n is not None:
        remaining = remaining[: args.n]

    api_key()
    spend_at_start = spend_so_far()
    if spend_at_start >= BUDGET_ABORT_USD:
        sys.exit(f"Cumulative spend ${spend_at_start:.2f} has reached the ${BUDGET_ABORT_USD:.0f} limit. Nothing run.")
    print(f"{len(done)} trials already recorded; running {len(remaining)}. Cumulative spend so far: ${spend_at_start:.4f}.", flush=True)

    counts = {"completed": 0, "failed": 0, "retried": 0, "skipped_for_budget": 0}
    consecutive_failures, fatal = 0, None
    started = time.monotonic()
    write_header = not trials_csv.exists()
    with open(trials_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, restval="")
        if write_header:
            writer.writeheader()
            f.flush()
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_trial, trial) for trial in remaining]
            try:
                for index, future in enumerate(as_completed(futures), start=1):
                    result = future.result()
                    if result is None:
                        counts["skipped_for_budget"] += 1
                        continue
                    row, conversation, raw_calls = result
                    writer.writerow(row)
                    f.flush()
                    append_gzip_line(conversations, {"trial_id": row["trial_id"], "status": row["status"], "conversation": conversation})
                    for raw_call in raw_calls:
                        append_gzip_line(raw_responses, raw_call)
                    counts[row["status"]] += 1
                    counts["retried"] += 1 if row["n_trial_attempts"] > 1 else 0
                    consecutive_failures = consecutive_failures + 1 if row["status"] == "failed" else 0
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILED_TRIALS:
                        raise FatalError(f"{consecutive_failures} trials failed in a row; last reason: {row['failure_reason']}")
                    if index % 200 == 0:
                        print(f"  {index}/{len(remaining)} done, {counts['failed']} failed, spend ${spend_so_far():.2f}, {time.monotonic() - started:.0f}s", flush=True)
            except (FatalError, KeyboardInterrupt) as error:
                fatal = error
                for pending in futures:
                    pending.cancel()

    elapsed = time.monotonic() - started
    print(f"Completed {counts['completed']}, failed {counts['failed']}, of which trials needing a retry: {counts['retried']}. "
          f"Elapsed {elapsed:.0f}s. Spend this run ${spend_so_far() - spend_at_start:.4f}; cumulative ${spend_so_far():.4f}.")
    if counts["skipped_for_budget"]:
        print(f"STOPPED BY BUDGET GUARD: cumulative spend reached ${BUDGET_ABORT_USD:.0f}; {counts['skipped_for_budget']} trials not run.")
    if fatal is not None:
        sys.exit(f"Run stopped early: {type(fatal).__name__}: {fatal}")


if __name__ == "__main__":
    main()
