# jetson_duo

Run a small local LLM on an NVIDIA Jetson Orin Nano using vLLM in Docker, driven by `duo.py`.

> **Note on accuracy:** this README was written from the command-line help of `duo.py`
> and from the vLLM logs of real runs on this board, not from reading the script's source.
> Option descriptions marked with `*` are inferred from the option name. Check them with
> `python3 duo.py --help` and correct anything that is wrong.

---

## 1. Quick start (known-good setup)

This exact combination worked on an Orin Nano (7.43 GiB of shared memory):

```bash
python3 duo.py --keep-server \
    --model Qwen/Qwen3-0.6B \
    --gpu-mem 0.5 \
    --eager \
    --max-model-len 1024
```

Before you run it, free up memory (see section 3). If another server container is still
running from an earlier run, stop it first (section 6), because it keeps its memory.

To use a longer context window than 1024 tokens, see section 4.

---

## 2. What you need

- Jetson Orin Nano (8 GB), JetPack 6.2.x
- Docker with the NVIDIA runtime working
- Python 3 for `duo.py`
- Internet on the first run (the model weights are downloaded and cached)

---

## 3. The one thing that matters: memory

The Orin Nano has **7.43 GiB of RAM shared between the CPU and the GPU**. There is no separate
GPU memory. Almost every failure so far has been vLLM not finding enough of it.

### How vLLM uses `--gpu-mem`

`--gpu-mem` (vLLM's `gpu_memory_utilization`) is the fraction of the 7.43 GiB that vLLM may use.

1. At startup vLLM checks that this much memory is **actually free**. If not, it exits with
   `Free memory on device ... is less than desired GPU memory utilization`.
2. From that budget it subtracts the model weights, the peak memory of a warm-up run, and
   CUDA overhead.
3. Whatever is left becomes the **KV cache** (the memory that holds the conversation).
   If nothing is left, it exits with `No available memory for the cache blocks`.

### The rule for choosing `--gpu-mem`

```
--gpu-mem  <  (free memory in GiB) / 7.43
```

With 5.13 GiB free, the limit is 0.69. Leave a margin (for example 0.65 or lower).

### How to free memory

```bash
free -h                                              # how much is free right now
docker ps                                            # any old containers still running?
sudo systemctl isolate multi-user.target             # stop the desktop (use over SSH)
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' # drop cached files
```

On a fresh boot with the desktop running, only about 4.2 GiB was free. After stopping the
desktop and clearing caches, it was about 5.1 GiB.

---

## 4. Choosing a model and a context length

### Models tried

| Model | Result |
|---|---|
| `cyankiwi/Qwen3.5-4B-AWQ-4bit` | **Did not fit.** At `--gpu-mem 0.6` the KV cache came out at -1.17 GiB. It needs roughly 5.5 GiB or more, which is more than this board usually has free. It is also a hybrid model with experimental caching. |
| `Qwen/Qwen3-0.6B` | **Works** at `--gpu-mem 0.5`. |

For anything small and reliable, prefer a plain transformer model of about 1B parameters or less.

### Context length (`--max-model-len`)

If the chat stops because the context window is full, raise `--max-model-len`.
Each token of context costs KV-cache memory. For Qwen3-0.6B my estimate is about 112 KB per
token (28 layers x 8 KV heads x 128 dim x 2 for K and V x 2 bytes), which means roughly:

| `--max-model-len` | Approx. KV cache |
|---|---|
| 1024 | ~0.1 GiB |
| 4096 | ~0.45 GiB |
| 8192 | ~0.9 GiB |

These are estimates, not measurements. Increase the value step by step. If it is too large,
vLLM exits at startup with `No available memory for the cache blocks`, and the vLLM error
message tells you the maximum length that would fit. At that point either lower the value or raise
`--gpu-mem` (staying under the rule in section 3).

---

## 5. Options

Run `python3 duo.py --help` for the authoritative list.

| Option | Meaning |
|---|---|
| `--model MODEL` | Hugging Face model ID to serve. |
| `--image IMAGE` | Docker image that contains vLLM.* |
| `--port PORT` | Port the vLLM server listens on.* |
| `--gpu-mem GPU_MEM` | Fraction of the 7.43 GiB vLLM may use (see section 3). |
| `--max-model-len N` | Maximum context length in tokens (see section 4). |
| `--eager` | Disables `torch.compile` and CUDA graphs. Uses less memory and starts much faster (the compiled mode needed about 8 minutes of warm-up on this board), at the cost of slower generation. |
| `--allow-images` | Allows image inputs. By default the script sets the image limit to 0 (text only).* |
| `--vllm-arg ARG` | Pass an extra argument straight to vLLM. Attach the value with `=`, e.g. `--vllm-arg=--max-num-seqs=1`, because the value starts with `--`. |
| `--sudo` | Run Docker with sudo.* |
| `--keep-server` | Leave the server container running afterwards.* |
| `--server-url URL` | Use a server that is already running instead of starting one.* |
| `--print-docker-cmd` | Print the Docker command that would be used, to check what is being run.* |
| `--rounds`, `--max-tokens`, `--final-tokens` | Conversation length and token limits.* |
| `--think`, `--show-thinking` | Enable and display the model's reasoning output.* |
| `--once TEXT` | Send a single prompt and exit.* |
| `--no-color` | Plain terminal output. |

The script already sets some vLLM options itself (for example `--max-num-batched-tokens`,
`--max-num-seqs 2`, prefix caching). Passing the same option again via the script's own
flags or `--vllm-arg` only produces a harmless "duplicate keys" warning; the later value wins.

---

## 6. Stopping and cleaning up

`--keep-server` leaves the server running, and a running server **holds its memory**. That
makes the next start fail with "Free memory ... is less than desired". Before starting again:

```bash
docker ps               # find the running vLLM container
docker stop <container-id>
free -h                 # confirm the memory came back
```

---

## 7. Troubleshooting: error messages we have seen

| Message | Meaning | Fix |
|---|---|---|
| `Available KV cache memory: -1.17 GiB` then `No available memory for the cache blocks` | The model plus overhead needed more than the `--gpu-mem` budget. | Use a smaller model, or lower `--max-model-len`, or raise `--gpu-mem` if enough RAM is free. |
| `Free memory on device cuda:0 (X/7.43 GiB) on startup is less than desired GPU memory utilization` | Not enough RAM is free right now. Other processes (desktop, containers, cache) are using it. | Free memory (section 3) and/or lower `--gpu-mem` to below X / 7.43. |
| `unrecognized arguments: --max-num-batched-tokens 512` | That is a vLLM option, not a `duo.py` option. | `--vllm-arg=--max-num-batched-tokens=512` |
| `Found duplicate keys --max-num-batched-tokens` | The same vLLM option was set twice. | Harmless. |
| `Not enough SMs to use max_autotune_gemm mode`, `FutureWarning: TRANSFORMERS_CACHE ...`, `seq_len (16) < num_heads (32)` | Warnings only. | Ignore. |
| The chat stops because the context window is full | `--max-model-len` is too small. | See section 4. |

### Where to look

The vLLM server log is the most useful file for any failure. The log from the real runs was
`vllm_server.log` in the working directory. Search for the first line containing `ERROR` or
`ValueError`. The long traceback after it is only the error travelling up through the program.

---

## 8. Slow starts

- **First run:** the model weights are downloaded (a 4B model took about 100 seconds).
- **Without `--eager`:** vLLM compiles the model on the first start, which took about 8 minutes
  for the 4B model. The compile cache is saved inside the container, so if the container is
  deleted after each run, it is lost. Mount the cache directory as a volume if you want to keep it.
- **With `--eager`:** startup is much shorter, but generation is a bit slower.
