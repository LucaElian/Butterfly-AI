# vNext CPU training feasibility

This is a two-optimizer-step LoRA smoke test, not a model-quality
benchmark. It checks whether an isolated small pretrained causal model
can actually be adapted and an adapter saved on CPU. It does not train
Ollama's GGUF artifacts, update the registry, feed Autonomy, deploy the
adapter or prove generalization. It uses one training-only dialogue.

With all Autonomy and practice processes stopped, use a separate
environment under the ignored .venv folder. Windows Git Bash:

```bash
python -m venv .venv/lora &&
.venv/lora/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu &&
.venv/lora/Scripts/python.exe -m pip install -r requirements-vnext-train.txt &&
.venv/lora/Scripts/hf.exe download Qwen/Qwen2.5-0.5B-Instruct --local-dir .venv/lora-model &&
.venv/lora/Scripts/python.exe -m butterfly vnext-train-smoke --model-dir .venv/lora-model --autonomy-idle
```

The first setup downloads a separate CPU PyTorch distribution and the
official Qwen checkpoint from Hugging Face (requires internet and several
GB of disk). No training-time network access is requested by the model
loader. Only local safetensors and the expected architecture are
accepted; remote custom model code is disabled. A minimum of 6 GiB
available RAM is a conservative preflight, not a guarantee against OOM.
The trial uses four or fewer threads, FP32, a 256-token cap, rank four
LoRA on query/value projections, and two steps on one example. It reports
loss, timing, adapter parameter change, and a local adapter hash.
The source checkpoint is not overwritten. The pilot adapter is stored
under ignored training_state/vnext-smoke/<attempt>. No model promotion.
The report is reports/vnext-train-smoke-latest.json. CI exercises only
the optimizer invariants with a tiny model, not the pretrained checkpoint.
A lower loss on this example is not evidence of improved general ability.

The next step after feasibility is a backend-specific learning interface
using verified development experiences and disjoint evaluation material.


## Supervised pilot on generated dialogue

Local smoke attempt 513d284b6da64208bf44346eda0e2063 completed with
7.46 GiB available RAM, 494032768 base parameters and 270336 trainable
parameters. Loss 1.110949 -> 0.901775, two steps in 0.757 and 0.753 s,
6.812 s total. Adapter changed and was saved; no generalization claim.

```bash
.venv/lora/Scripts/python.exe -m butterfly vnext-train-smoke --model-dir .venv/lora-model --autonomy-idle --pilot
```

Reuses the vNext dialogue generator, exact-match evaluator and protected
family metrics. A fresh adapter is trained on 24 development cases from
four generated banks (one step per case); a fifth bank supplies nine
validation cases with disjoint synthetic identifiers. Compare greedy
generation with the adapter disabled before training and enabled afterward,
without retrieved examples or answer hints. Validation is not used for
updates. Accept experimentally only strict improvement with no individual
or family regression. Public templates are not a sealed independent exam;
this is not Computer Use training or proof of general intelligence.
The adapter is retained as an isolated experimental artifact regardless
of score, never promoted; the source model file is hashed before/after.
The report preserves the seed, fingerprints, scores and rows locally.
A Ctrl+C stops the pilot without changing the registered brain. No new
packages or downloads. The original two-step smoke mode remains available.


## Bounded continuation of the accepted pilot

Local attempt 869fc09f6db64da9ab6766b231642761 completed in 114.402 s:
3/9 -> 9/9, reference 3/3 -> 3/3, correction 0/3 -> 3/3, ordered
format 0/3 -> 3/3, no case regressions. This is evidence for new
instances of the same generated templates, not broad capability.

```bash
.venv/lora/Scripts/python.exe -m butterfly vnext-train-smoke --model-dir .venv/lora-model --autonomy-idle --continue-pilot
```

Loads the accepted pilot report and adapter, verifies the base and adapter
hashes, reconstructs the original exam and recalculates its recorded
acceptance. Rechecks retention by generation before further updates.
At most two learning cycles: diagnose 24 fresh development cases,
choose failures and at most one correct rehearsal per family, freeze
training data, compare against nine fresh validation cases and the
original nine-case retention canary. No training if development is
mastered or validation has no headroom. If candidate improvement fails
or any protected canary case regresses, restore adapter tensors and
stop. A newly accepted adapter is saved separately under
training_state/vnext-continuation/<attempt>. The original report and
adapter remain untouched. A new report records decisions at
reports/vnext-train-continuation-latest.json. No registered brain change.
This command starts from the original pilot each invocation; two cycles
can build on each other within the invocation, not yet across future
invocations. The existing curriculum is still limited to the dialogue
families tested; a ceiling should trigger broader verified curriculum
development rather than repeated optimization of these cases.


## Using the trained adapter in the existing chat

Continuation attempt b513c8c0148a40b88f5bc379b10dedcc retained 9/9,
diagnosed 20/24 with four failures, and stopped without training because
the fresh nine-case validation had no headroom. The pilot remains the
source adapter. These results indicate the need for broader independent
evaluation rather than repeatedly resampling the same exam.

With other practice/training stopped, the optional CPU inference backend
loads the local accepted pilot, verifies source evidence and hashes,
and uses the existing ButterflyRuntime and native chat protocol:

```bash
.venv/lora/Scripts/python.exe -m pip install beautifulsoup4 &&
.venv/lora/Scripts/python.exe -m butterfly chat --vnext-lora-model-dir .venv/lora-model --autonomy-idle --show-route --temperature 0
```

No registry, default brain, action router, permissions or confirmation
policy is changed. The experimental backend generates text only; existing
runtime tools are still available subject to existing controls. It uses
a 1024-token combined context and at most 256 generated tokens. The
normal chat prompt and decoding differ from the pilot exam; actual chat
quality remains unverified. No automatic training from chat and no
promotion. The option loads the original pilot only; continuous adapter
selection and broader curriculum integration remain future work.


## Real chat feedback and routing regressions

A user trial successfully loaded the accepted LoRA adapter into the unified
chat, but it gave outdated facts and year, repeated a contradicted answer,
and treated conversational "no" as an action rejection without a pending
plan. This is negative evidence against broad conversational competence
despite the earlier 9/9 synthetic exam.

Calendar queries now use the existing system clock, explicit current or
currently valid fact questions use existing web retrieval and temporal
freshness policy, and short conversational yes/no feedback with history
uses native conversation only when no pending proposal/action exists.
Explicit confirmations remain blocked without a plan. Native system
instructions request reconsideration of corrections and uncertainty.
No current officeholder or year is hardcoded. The existing retrieval
pipeline may still fail to obtain or synthesize reliable evidence;
routing tests use a fake retrieval function, not live web results.
No model training, promotion or automatic learning from the transcript.


### Implicit factual queries

The follow-up trial confirmed that ordinary "no" no longer enters action
confirmation, but that an implicit current-officeholder question without
the word "actual" still falls back to the model and repeats obsolete
knowledge. The existing naive Bayes router is therefore reused for
advisory verification on short direct factual questions left unresolved
by deterministic native routing. A SEARCH score of at least 0.90 asks
the user to request verification explicitly via the existing /search
command. This score is a heuristic, not calibrated confidence or evidence
of truth. It does not send the prompt/history to the web, dispatch any
action, override offline requests, or replace the ordinary native router.
Coverage is limited and false positives/negatives remain possible.
The separate problem of understanding corrections is not solved.
The existing retrieval pipeline still needs end-to-end verification.


### Evidence boundary and verification consent

The native verification offer is now a one-turn state, distinct from
action confirmation. Only the explicit reply "verificar" authorizes
search of the exact displayed query; "no" declines it, and any other
turn expires it. No conversation history is appended to the request.
Pending action/proposal guards remain in force. Ordinary explicit search
routes are unchanged. The web retrieval path uses only documents fetched
successfully during the current request, not snippets from failed fetches
or old cache hits. Historical memory remains separately accessible.
A successful page fetch is not proof of factual truth or publication
freshness. Neither retrieved text nor user corrections are automatically
approved for neural training. No registry changes. Tests cover controlled
retrieval success/failure, consent and expiration; CI also runs existing
knowledge, search, synthesis, routing and action regression suites.
The broader verified-experience-to-LoRA learning bridge is still pending.


## Broad study and reduced-memory inference

The optional broad study reuses the existing tool routing training/held-out
dataset and Computer Use intent development/validation cases. Context
routing, the original pilot and cross-domain transfer examples are protected
canaries. The learner diagnoses development errors, chooses at most 24
balanced examples, trains only the LoRA adapter and accepts only a strict
held-out improvement with no individual regression and no incorrect
ambiguous-intent result. Predictions are text, never executed. No chat
transcripts, web evidence or exam answers are used as training examples.
The publicly authored fixed held-out sets are internal development gates,
not independent generalization evidence; repeated selection may overfit.
A separately hashed accepted artifact and report are preserved across
invocations; unsuccessful cycles do not replace them.

With other training and practice stopped:

```bash
.venv/lora/Scripts/python.exe -m butterfly autonomy-loop --lora-model-dir .venv/lora-model --cycles 2
```

This opt-in path runs at most two study sessions in this example, stops
on a failed or unneeded update, respects the existing STOP_AUTONOMY flag
between generations/optimizer steps, and does not run the legacy teacher
or training. The existing optional --computer-model diagnostic remains
available; it uses an independent Ollama model and owned fixtures, not
the LoRA adapter. No learning from UI transitions yet. No global process
lock; stop other processes manually.

```bash
.venv/lora/Scripts/python.exe -m butterfly chat --vnext-lora-model-dir .venv/lora-model --vnext-lora-study --vnext-lora-precision bf16 --autonomy-idle --show-route --temperature 0
```

BF16 is explicit and experimental: nominal base parameter storage is
half FP32, but total RAM and CPU throughput are not predicted by weights
alone. The 4 GiB preflight is provisional; actual working-set statistics
are printed, and the original pilot canary must pass without regression
before BF16 chat starts. FP32 remains the default with the original
6 GiB guard. BF16 may be slower on CPUs without native acceleration.
No precision changes during training. The chat flag selects only a
locally validated accepted study artifact, otherwise the original pilot.
Routing predictions from neural study are not wired into action dispatch.
No registry promotion or base checkpoint mutation.


### Study v2: replay and precision of diagnostics

Real study v1 attempt 28d903a704654bb683ca520e4a6e2aae (the initial
low-memory attempt) was blocked; the subsequent completed run improved
0/37 to 11/37 but lost one protected filename formatting case (11/34
to 10/34). Four previously invalid ambiguity answers became incorrect
concrete "corte" decisions. The candidate was correctly rejected.
V2 reserves eight of 24 optimizer steps for original pilot *training*
examples, eight for the complete existing intent development bank
(including its four ambiguous orders), and eight for balanced tool
routing practice. Learning rate is halved to 5e-5. It clarifies the
intent output contract rather than asking for a field name and a bare
value simultaneously. The unchanged reserved cases are remeasured
under the new protocol; results are not directly comparable to v1.
No acceptance thresholds are relaxed. Invalid abstention and wrong
concrete goal are reported separately. A distinct accepted pointer
preserves any v1 artifact; v2 starts from the verified pilot.
Short classification answers have a 12-token budget; other tasks retain
48. The run samples RSS and available RAM between operations and stops
cooperatively below 1.5 GiB available; the 6 GiB startup guard is unchanged.
These sampled values are not hard peak measurements. The loop prints
scores, error classes and resource observations without requiring
manual JSON extraction. No unverified web/user data is used.
