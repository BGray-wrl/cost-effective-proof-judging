#!/usr/bin/env python3
"""Grade the 40 sampled disagreement instances with the codex CLI (GPT-5.5, xhigh reasoning).

Blind adjudication: the prompt carries only problem / reference solution / candidate proof.
Neither the human grade nor the cheap judges' scores are revealed.

    python run_codex.py            # full run
    python run_codex.py --limit 1  # smoke test
"""
import argparse, json, re, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT_TMPL = HERE.parent.parent / "prompt" / "judge_gt.md"
CODEX = "/opt/homebrew/bin/codex"
MODEL = "gpt-5.5"
REASONING = "xhigh"
MAX_CONCURRENT = 3
MAX_RETRIES = 2
TIMEOUT_S = 1200

PREAMBLE = (
    "You are being asked a single self-contained question. Do NOT read, write, or search any "
    "files, and do NOT run any shell commands -- everything you need is in this message. "
    "Answer directly in your final message.\n\n"
)

SCORE_RE = re.compile(r"<points>\s*(\d)\s*out\s*of\s*7\s*</points>", re.I)
FALLBACK_RE = re.compile(r"\b(\d)\s*(?:out of|/)\s*7\b", re.I)

_lock = threading.Lock()


def build_prompt(rec, tmpl):
    body = (tmpl.replace("{problem}", rec["problem"])
                .replace("{ground_truth}", rec["reference_solution"])
                .replace("{candidate}", rec["candidate"]))
    return PREAMBLE + body


def parse_score(text):
    m = SCORE_RE.search(text)
    if m:
        return int(m.group(1))
    m = FALLBACK_RE.search(text)
    if m:
        return int(m.group(1))
    return None


def call_codex(prompt):
    """Return (last_message, stderr_tail, returncode)."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "last.txt"
        cmd = [CODEX, "exec", "-m", MODEL, "-c", f"model_reasoning_effort={REASONING}",
               "-s", "read-only", "--skip-git-repo-check", "--ephemeral",
               "-C", td, "-o", str(out), "-"]
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=TIMEOUT_S)
        msg = out.read_text() if out.exists() else ""
    return msg, (p.stdout[-1500:] + p.stderr[-1500:]), p.returncode


def grade(rec, tmpl):
    gid = rec["grading_id"]
    prompt = build_prompt(rec, tmpl)
    attempts = []
    for attempt in range(MAX_RETRIES + 1):
        t0 = time.time()
        try:
            msg, tail, rc = call_codex(prompt)
        except subprocess.TimeoutExpired:
            attempts.append({"attempt": attempt, "error": "timeout"})
            continue
        dt = time.time() - t0
        score = parse_score(msg)
        attempts.append({"attempt": attempt, "rc": rc, "seconds": round(dt, 1),
                         "parsed": score, "chars": len(msg),
                         "tail": None if score is not None else tail})
        if score is not None:
            with _lock:
                print(f"  {gid} [{rec['set']}] -> {score} ({dt:.0f}s, attempt {attempt})", flush=True)
            return dict(rec_id=gid, codex_score=score, codex_text=msg.strip(), attempts=attempts)
        with _lock:
            print(f"  {gid} parse/call failure on attempt {attempt} (rc={rc})", flush=True)
    with _lock:
        print(f"  {gid} FAILED after {MAX_RETRIES+1} attempts", flush=True)
    return dict(rec_id=gid, codex_score=None, codex_text=None, attempts=attempts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(HERE / "codex_raw.json"))
    args = ap.parse_args()

    tmpl = PROMPT_TMPL.read_text()
    sample = json.load(open(HERE / "sample40.json"))
    if args.limit:
        sample = sample[:args.limit]

    started = datetime.now(timezone.utc).isoformat()
    print(f"grading {len(sample)} instances with {MODEL} (reasoning={REASONING}), "
          f"{MAX_CONCURRENT} concurrent", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as ex:
        results = list(ex.map(lambda r: grade(r, tmpl), sample))
    finished = datetime.now(timezone.utc).isoformat()

    payload = {"model": MODEL, "reasoning_effort": REASONING, "cli": "codex-cli 0.145.0",
               "invocation": f"{CODEX} exec -m {MODEL} -c model_reasoning_effort={REASONING} "
                             f"-s read-only --skip-git-repo-check --ephemeral -C <tmpdir> "
                             f"-o <out> -   (prompt on stdin)",
               "started_utc": started, "finished_utc": finished,
               "n": len(results), "results": results}
    json.dump(payload, open(args.out, "w"), indent=2)
    ok = sum(1 for r in results if r["codex_score"] is not None)
    print(f"\ndone: {ok}/{len(results)} graded -> {args.out}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
