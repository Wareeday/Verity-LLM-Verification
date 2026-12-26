# Verity · local evidence review

This release is for a human reviewing English factual answers on one trusted machine. Read BENCHMARK.md before use. **The verifier can approve incorrect claims and miss contradictions. Never automate publication or high-stakes decisions from these labels.**

## Run

Use Python 3.12. Install [Ollama](https://ollama.com/) and start its local service. In a shell in this directory run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download.py
ollama pull qwen2.5:0.5b
python -m unittest -v
python server.py
```

### Troubleshooting startup and requests

| Symptom | What to try |
| --- | --- |
| Startup fails while loading the verifier | The server warms up the local model before it starts listening. Run `python download.py` in the activated environment, check any custom `VERITY_MODEL` directory, then restart `python server.py`. |
| `/ready` returns `Ollama model unavailable` | Start Ollama, then run `ollama list`. If the default model is missing, run `ollama pull qwen2.5:0.5b`. For a custom setup, check that the installed tag matches `OLLAMA_MODEL` and the service uses `OLLAMA_PORT`. Retry `/ready`. |
| Address already in use | Another process is listening on port 8080. Start the server on a free port with `PORT=8081 python server.py` in a POSIX shell, then open `http://127.0.0.1:8081/`. |
| `Busy. Retry shortly.` (503) or `Please wait before retrying.` (429) | For 503, let an in-flight request finish before sending another. For 429, pause for a minute so the request window clears, then send fewer requests. |

On Windows PowerShell use `.venv\Scripts\Activate.ps1`. On Linux, if Ollama is not already running, use `ollama serve` in a second terminal. Open http://127.0.0.1:8080/. Paste answer works without Ollama. Both modes require the verified NLI files. Weights, datasets, Ollama and Python dependencies are separate downloads.

Choose **Ask Ollama**, paste a source, and ask one specific question. Or paste up to 16 standalone claims. Open each Evidence panel and decide whether the answer matches both the reference and the question. Approval is only available for eligible model suggestions. Download JSON to preserve the review. Changing inputs clears it. The UI has no persistent history.

## Contract

With the server running on the default port, try these commands in a second terminal.

### Check the services

```sh
curl http://127.0.0.1:8080/health
# {"verifier":"ready"}

curl http://127.0.0.1:8080/ready
# {"model":"qwen2.5:0.5b"}
```

`/health` responds after NLI warmup. `/ready` also checks whether Ollama lists the configured model. If it cannot find it, expect HTTP 503 with `{"error":"Ollama model unavailable"}`. Only ask mode tests generation.

### Check a draft

Use `source` for the reference and `draft` for the claim. Here the texts match exactly.

```sh
curl http://127.0.0.1:8080/audit -H 'Content-Type: application/json' \
  -d '{"source":"Apollo 11 landed on the Moon in 1969.","draft":"Apollo 11 landed on the Moon in 1969.","ask":false}'
```

The response includes one row per claim. This example omits the evidence list and engine name.

```json
{
  "review_required": true,
  "generator": "Manual",
  "rows": [{"claim": "Apollo 11 landed on the Moon in 1969.", "verdict": "Supported"}],
  "answer": "Apollo 11 landed on the Moon in 1969.",
  "short_answer": ""
}
```

### Ask a question

With `ask` set to `true`, put the question in `draft`. Ollama proposes an answer and a claim for the verifier to check.

```sh
curl http://127.0.0.1:8080/audit -H 'Content-Type: application/json' \
  -d '{"source":"Apollo 11 landed on the Moon in 1969.","draft":"When did Apollo 11 land on the Moon?","ask":true}'
```

One possible response, shortened as above. The wording and verdict can vary.

```json
{
  "review_required": true,
  "generator": "qwen2.5:0.5b",
  "rows": [{"claim": "Apollo 11 landed on the Moon in 1969.", "verdict": "Supported"}],
  "answer": "Apollo 11 landed on the Moon in 1969.",
  "short_answer": "1969"
}
```

Machine fields answer and short_answer are suggestions. Empty strings mean no eligible result. Only the browser export adds reviewed_answer and review choices. They are editable records without authenticated identity or signature. Keep the original reference for independent review. Model confidence is not truth probability.

Limits include 16,000 reference characters, 180 sentences, 4,000 draft characters, 600 characters per claim, 512 NLI tokens per pair and 3,500 UTF-8 bytes combined for generation. Validation returns 400. Other responses include 403 for invalid host/origin, 415 for invalid media, 429 for rate limits, 503 for saturation, and 502 for failed generation. Retry transient errors with backoff. The local server accepts two concurrent audits, 60 requests to /audit per minute per process, and at most 120 KB per request. The Ollama read timeout is 120 seconds.

## Deployment boundary

Waitress binds only to loopback. Configure PORT (8080), OLLAMA_PORT (11434), OLLAMA_MODEL or VERITY_MODEL (directory). To evaluate 3B, pull qwen2.5:3b and set OLLAMA_MODEL=qwen2.5:3b before starting the server. Use maintained dependencies and recheck behavior after model updates. The optional Linux systemd example assumes a readable, preinstalled /opt/verity including its virtual environment and verified model directory. It was not deployed here. Monitor readiness, error rate, queue pressure and reviewed mistakes. Keep the previous release with its weights and restore it if checks regress.

The application has no user authentication. Any local process may call the API. Keep it off shared or public networks. No application database or prompt logging is required. Check Ollama logging separately. Treat references as untrusted. Embedded instructions can bias generation. Exported JSON contains text and may be sensitive.

## How decisions work

* Segmentation splits lines, semicolons and sentence punctuation. For a single passage the verifier checks it directly. Otherwise Andrej Karpathy's [minbpe](https://github.com/karpathy/minbpe) learns up to 64 merges. Word and BPE bigram overlap rank up to three candidate sentences.
* Exact text matches count as support. [Quantized DeBERTa](https://huggingface.co/Xenova/nli-deberta-v3-xsmall) needs support at least 0.90 with matching numbers. Contradiction needs at least 0.80 and, for multiple candidates, half the claim's content words in common. Both signals give Conflict. Neither gives Unknown. A non-exact evidence–claim pair exceeding 512 model tokens remains Unknown with no score; other pairs are still evaluated. Score is the stronger of support and contradiction before guards.
* Ask mode requests a short answer and one claim using JSON schema. The answer must appear in both a supported claim and supporting evidence. This does not guarantee question relevance. A literal substring can be ambiguous. Compound statements, paraphrases, pronouns, omitted evidence and multi-sentence reasoning are limitations.
* Inspired by [PropSegmEnt](https://aclanthology.org/2023.findings-acl.565/) by Chen, Buthpitiya, Fabrikant, Roth and Schuster. This independent system uses heuristic splitting and a separate NLI model. No web search or PropSegmEnt training.

MIT. The bundled minbpe files retain the upstream Andrej copyright notice. Dependencies, datasets and weights remain under their respective terms.
