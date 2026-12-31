# Connecting a real model

OpenAGI now supports any model server that implements the OpenAI-compatible
`POST /chat/completions` schema. This includes hosted APIs and local inference
servers. The adapter uses Python's standard library; no vendor SDK is required.

## Configuration

Set the following environment variables before running the CLI:

- `OPENAGI_API_KEY` (or `OPENAI_API_KEY`): bearer token for the endpoint.
- `OPENAGI_MODEL`: exact model/deployment name understood by the endpoint.
- `OPENAGI_BASE_URL`: optional API root; defaults to `https://api.openai.com/v1`.
- `OPENAGI_TIMEOUT`: optional request timeout in seconds; defaults to 60.

Example (shell):

```sh
export OPENAGI_API_KEY="your-token"
export OPENAGI_MODEL="your-model-name"
export OPENAGI_BASE_URL="http://localhost:8000/v1" # omit for OpenAI
openagi "Solve this unfamiliar planning problem and state your assumptions"
```

If the key or model name is absent, OpenAGI deliberately uses its transparent
offline baseline. It does not silently pretend that the baseline is intelligent.
The adapter sends a system message and a user message, then returns the model's
text. It does not execute model-proposed tools or arbitrary code.

## Important limitations

This connection is an infrastructure milestone, not an intelligence milestone.
It does not add continual parameter learning, a world model, reliable planning,
or verified generalization. The adapter's confidence value is a placeholder
(0.5), not a calibrated probability. Evaluate model versions on held-out tasks
and independent graders before making capability claims. Never commit API keys.
