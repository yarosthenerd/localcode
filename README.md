# localcode

A small Claude-Code-style coding agent for local models. Single file, Python standard library only.

Zero config: finds Ollama (or any OpenAI-compatible server such as LM Studio, llama.cpp, vLLM, text-generation-webui) on localhost, picks a model, and gives it file and shell tools.

## Usage

```sh
python3 localcode.py                 # interactive session
python3 localcode.py "fix the tests" # one-shot prompt
python3 localcode.py -m qwen -u http://localhost:11434
```

Options:

| Flag | Purpose |
|---|---|
| `-m, --model` | model name (substring ok) |
| `-u, --url` | server URL (default: auto-detect) |
| `--api-key` | API key (or `LOCALCODE_API_KEY`) |
| `--ctx` | context window (default 32768; 131072 on Magnitude) |
| `--temperature` | sampling temperature (default 0.3, or `LOCALCODE_TEMPERATURE`) |
| `--resume` | continue the saved chat for this folder |
| `--yolo` | don't ask before running commands or editing files |
| `--no-think` | disable model reasoning |
| `--fallback-url/-api-key/-model` | server to switch to if the main one errors |
| `--serve PORT` | password-protected web UI on 127.0.0.1:PORT (password from `LOCALCODE_REMOTE_PASSWORD`) |

## Long sessions

- When the context is 75% full, old tool traffic is trimmed and older messages are summarised. Your requests are kept word for word.
- Interactive chats are saved after every step, per starting folder. Continue with `--resume` or `/resume`; the chat before that is kept as a `.prev` file.
- Dropped connections are retried, and a turn can run up to 200 steps.

Tests: `python3 -m unittest discover tests`

State, history and saved chats live in `~/.config/localcode/`.
