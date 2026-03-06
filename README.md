# AILA Fast Proof of Concept

This build is optimized for the lowest-latency proof of concept path:

- browser speech recognition for input
- streamed Ollama text generation
- browser speech synthesis for output
- server Whisper disabled by default

## Fastest run

```bash
./run_fast.sh
```

Then open `http://localhost:8000`.

## Recommended settings

- Use Chrome on `localhost`
- Keep **Use fastest browser speech input** checked
- Keep **Speak replies** checked
- Let Ollama use a small model like `llama3.2:1b`

## If port 8000 is busy

```bash
fuser -k 8000/tcp
PORT=8001 ./run_fast.sh
```

## If you really want server Whisper fallback

```bash
ENABLE_SERVER_WHISPER=1 ./run_fast.sh
```

That is slower and not recommended for the proof of concept.

## What changed

- shorter prompt
- smaller default context and history
- lower default max token budget
- browser STT path favored hard
- lazy Whisper loading only if you explicitly enable it
- chunked low-gap speech output instead of waiting for fully completed sentences
- verbose backend and frontend timing prints


## Recommended fastest start

```bash
ollama pull qwen2.5:0.5b
PORT=8001 ./run_fast.sh
```

If `qwen2.5:0.5b` is not installed, try `llama3.2:1b`.
