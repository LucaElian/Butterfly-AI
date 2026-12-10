# Experimental native vNext chat

Run with Autonomy idle; Ollama must already contain the chosen local model.

```bash
python -m butterfly chat --vnext-model llama3.1:8b --max-tokens 384 --temperature 0
```

This uses the existing ButterflyRuntime, including its unchanged deterministic
routing, local tools, action planning and confirmation requirements. Only the
neural fallback uses the new native chat protocol. The adapter never supplies
tools to Ollama and rejects returned tool calls. Generated text is not
executed by this adapter. The legacy BrainBackend interface and registry
remain unchanged; vNext is not installed as a trainable checkpoint. This is
an opt-in inference experiment, not a replacement for ACTIVE or LAB.

The last four history pairs and current request are sent to the locally
installed Ollama model, with a requested context of 4096 tokens and a
conservative byte-size guard. Exact token counting is unavailable through
this adapter; the guard is not an exact tokenizer. Response truncation is
reported. The model digest is checked before and after each generation.
No remote inference, downloads, automatic training or promotion. Ollama
device placement is controlled by Ollama, not Butterfly's PyTorch device.
The user-facing runtime can still perform its previously supported tools
under their existing policies; this is not a full sandbox.

The new CLI flag cannot be combined with legacy backend selection.
Exit the chat to return to the original runtime without the flag.

```bash
python -m pytest tests/test_vnext_chat.py tests/test_brain_backend.py -q
```
