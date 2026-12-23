# 🔁 llm-harness

![Type](https://img.shields.io/badge/type-learning%20notes-8B5CF6.svg)

![License](https://img.shields.io/badge/license-MIT-green.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-orange.svg)

<p align="center">
  <img src="assets/banner.svg" alt="llm-harness, the loop and the context engineering that turn a language model into an agent" width="860">
</p>

---

## 📝 Project Description

A language model is **stateless**. It reads tokens, it writes a few more, and it forgets everything. Everything people call "an agent" lives in the program wrapped around that forward pass, and that program is the **harness**.

These are my **learning notes** on it, written to understand how it works rather than to ship one. They come from the public post-mortems of the **March 2026 Claude Code source leak**, the clean-room rewrites published afterwards, and a direct reading of a running harness from the inside.

---

## 🔬 One real loop

```
turn 1   user        "why does the training loss explode around step 400"
turn 1   model       stop_reason = tool_use
         harness     ├─ Grep(pattern="warmup", path="src/mllm")     ──┐ dispatched
         harness     └─ Read("configs/base.yaml")                 ──┘ in parallel (340 ms)

turn 2   model       stop_reason = tool_use
         harness     └─ Read("src/mllm/optim.py", offset=120, limit=60)   (12 ms)

turn 3   model       stop_reason = tool_use
         harness     └─ Read("outputs/logs/base_run-07/run.log", offset=380)
         harness        ERROR: file not found                            (3 ms)

turn 4   model       stop_reason = tool_use
         harness     └─ Glob("outputs/logs/**/run.log")                  (18 ms)

turn 5   model       stop_reason = end_turn
         model       "warmup ends at step 400 and the schedule hands over to
                      a cosine decay that restarts at the peak LR ..."
```

**Turn 3 is the interesting one.** The model guessed a path that did not exist, the harness returned the error as a normal result, and the model switched to `Glob` on its own. Nobody wrote that recovery, it falls out of the loop.

<details>
<summary>💰 <b>Why five turns do not cost five times as much</b></summary>

Five turns means five full API calls, each one re-sending the whole conversation. Counting the tokens each turn puts in front of the model:

| Turn | Conversation size | Billed without cache | Billed with cache |
|---|---|---|---|
| 1 | 14 200 | 14 200 | 14 200 |
| 2 | 15 100 | 15 100 | 900 |
| 3 | 15 400 | 15 400 | 300 |
| 4 | 15 900 | 15 900 | 500 |
| 5 | 16 700 | 16 700 | 800 |
| **Total paid** | | **77 300** | **16 700** |

Without a cache you pay 77 300 tokens for a conversation that only ever contained 16 700, because every turn re-bills the whole history. With a cache **the total cost of a session equals the final size of its window**, since each turn only bills what it added. Quadratic becomes linear, and that single row is why long agent sessions are affordable at all.

</details>

<details>
<summary>🧊 <b>What the cache actually holds</b></summary>

Not the text, the attention state: every token's key and value vectors, computed once and kept in the provider's VRAM, indexed by the exact token prefix that produced them. Each call still re-sends the whole conversation, the provider matches the longest identical prefix, reloads those vectors instead of recomputing them, and only the new tail goes through the model.

**One changed byte and the match stops right there**, which is why a clock in the prefix is fatal. Entries expire on a short timer (five minutes by default, an hour on request), so it is a hot-path optimisation and never storage.

</details>

<details>
<summary>🐢 <b>Where the latency comes from</b></summary>

From the model, not the tools. Four tool calls cost 373 ms together. Five forward passes cost several seconds. That is why independent calls are dispatched at once.

</details>

---

## 🗺️ How it works

![Architecture Diagram](assets/architecture.svg)

The centre column is the loop, small on purpose. The left column is everything competing for room in the window. The right column keeps a long session alive. The four mechanisms below cover them in order.

---

## 1️⃣ The loop

**Every harness has this, and nobody is impressed by it.** The quality is not here, it is in the tools the loop exposes and the window it builds.

```python
messages = [user_turn]

while True:
    response = provider.complete(system=system_prompt, messages=messages, tools=tool_schemas)
    messages.append(response)

    if response.stop_reason != "tool_use":
        return response.text                     # end_turn, done

    results = executor.run_all(response.tool_calls)   # independent calls in parallel
    messages.append(as_user_turn(results))            # results become the next turn
```

<details>
<summary>🩹 <b>Why a failing tool never crashes the loop</b></summary>

A failing tool returns a normal result containing the error. No raise, no retry policy, no abort. The harness has zero recovery logic, it just refuses to hide failure from the one component able to reason about it.

</details>

<details>
<summary>⚡ <b>Why parallelism is a prompt, not a scheduler</b></summary>

The harness cannot know which calls are independent, the model can. So the rule lives in the prompt, and the executor dispatches whatever arrived together.

</details>

---

## 2️⃣ The tools

**A tool description is not documentation, it is instruction text the model re-reads every turn.**

```python
Bash = Tool(
    description="""Executes a bash command and returns its output.

    - IMPORTANT: Avoid using this tool to run find, grep, cat, head, tail or sed,
      unless explicitly instructed. Use the dedicated tool instead.
    - Interactive flags (-i) are not supported in this environment.""",
)
```

Those two lines are behaviour, not API reference. They sit in the cached prefix, so they are the cheapest place in the whole system to put a rule.

<details>
<summary>📦 <b>How a good tool set is shaped</b></summary>

**Few tools, wide.** One `Bash` beats twenty command wrappers, one `Edit` beats `insert_line` plus `delete_line` plus `replace_range`. Every schema costs tokens permanently.

**Fail loudly, never guess.** `Edit` demands the exact string and refuses a non-unique match. A silent wrong guess costs ten turns, a clean error costs one.

</details>

<details>
<summary>🔌 <b>How MCP adds tools without touching the loop</b></summary>

At startup the harness asks each declared server for its tool list and drops the schemas into the same registry. The model cannot tell an MCP tool from a native one, so adding a capability becomes a config entry instead of a code change.

</details>

---

## 3️⃣ The window

**The window is finite, it is re-sent in full every turn, and every token competes with every other.**

```
┌─ stable prefix ─────────────────────────┐
│  identity, rules, environment            │  cached, paid once
│  tool schemas, skill index, CLAUDE.md    │
├─ cache boundary ────────────────────────┤  ← one timestamp above this line
│  turn 1 ... turn 47                      │     and the cache misses every turn
│  tool results, injected reminders        │  paid every turn
└─ volatile tail ─────────────────────────┘
```

<details>
<summary>🧊 <b>Why the history is append-only</b></summary>

A KV cache is only valid over a prefix, so changing a token at position `k` invalidates everything after it. Rewriting an old tool result costs more than the room it frees, so the harness never goes back and edits.

It shapes output on the way in instead. `Read` caps at 2 000 numbered lines and hands you `offset`, `Grep` stops at 250 matches, `WebFetch` runs the page through a small fast model so 50 000 tokens of HTML become 300 tokens of answer. Once inserted, that text is frozen forever.

Compaction is the one exception, and it is expensive: replacing the head of the conversation invalidates the whole cache, which is why it fires on a token budget and never continuously.

</details>

<details>
<summary>📇 <b>Disclosure on demand, the same idea at three scales</b></summary>

Keep a catalogue in the window, pay for the content only when it is used.

| Level | Always loaded | Loaded on demand |
|---|---|---|
| **Skills** | one description line each | the `SKILL.md` body, when invoked |
| **Tool schemas** | the tool name only | the full JSON schema, fetched by name |
| **Memory** | an index, one line per fact | the fact's own file, when relevant |

</details>

<details>
<summary>⏸️ <b>The pause that does not need to happen</b></summary>

A transformer *can* be paused and resumed, the KV cache is literally that state, and [`mllm.cache`](https://github.com/Thibault-GAREL/LLMs_modern_from_scratch/blob/main/src/mllm/cache.py) implements it. A cloud GPU does not wait for your tool because VRAM is the scarce resource, not because the maths forbids it. Run the model locally and that trade-off flips, the cache can simply stay resident.

</details>

---

## 4️⃣ The delegation

**A subagent is a second loop with its own window, and only its conclusion comes back.**

```markdown
---
name: ablation-runner
description: >
  Runs one Modern LLM ablation and reports the metric delta.
  Use when asked to compare two configs.
tools: Read, Grep, Glob, Bash
model: sonnet
---

You run a single ablation. Read the two configs, launch the training script,
follow the log, and report only the run number and the metric delta.
```

> **A prompt is a probabilistic request. A hook is a guarantee.** "Always run the formatter after editing" written in a prompt works most of the time. The same rule as a post-edit hook works every time and costs zero tokens.

<details>
<summary>🗜️ <b>Why delegation is compression</b></summary>

Reading forty files costs 90 000 tokens inside the subagent and 400 in the parent. A task that emits as much as it consumes gains nothing, which is why `Explore` is the one that actually gets used and "write this function" is a bad subagent job.

</details>

<details>
<summary>🔒 <b>What a subagent can and cannot do</b></summary>

`tools` is a restriction, not advice. An agent without `Edit` and `Write` **cannot** modify a file, whatever it decides. Same for the three isolation models, `fork` copies the parent window, `teammate` starts cold, `worktree` gets its own checkout.

</details>

<details>
<summary>🎣 <b>How skills are routed</b></summary>

By their description alone. No embedding, no classifier. The harness puts every skill's one-line description in the prefix, the model reads them as ordinary text, and emits `Skill(skill="...")`. **The description is the product**, a perfect body behind a vague line never loads.

</details>

---

## ⌨️ Command intake

**Not every line you type reaches the model.** The harness reads the raw input first, and the split is binary.

```
> /clear                  harness only, 0 tokens, the model is never called
> !git status             the shell runs it, only the output enters the window
> @src/mllm/model.py        the file is attached to the next turn
> /code-review high       SKILL.md expands into a prompt, the loop starts
> why is the loss noisy   plain text, the loop starts
```

`!git status` is **not** a `Bash` tool call. The model never decided it, never saw it, and no permission prompt fires.

<details>
<summary>🔎 <b>How the harness recognises and runs them</b></summary>

| Step | What happens | Example |
|---|---|---|
| **1. First character** | lexical dispatch, no model involved | `/`, `!`, `@`, or text |
| **2. Start of line only** | position 0 or it is prose | `/clear` fires, `run /clear later` does not |
| **3. Lookup** | built-ins first, then project skills, then user skills | a project `/deploy` shadows a personal one |
| **4a. Built-in** | the harness acts, the turn ends, nothing is appended | `/context` prints and stops, 0 tokens |
| **4b. Skill** | the markdown body becomes the prompt, arguments passed through | `/code-review high` → review instructions + `high` |
| **5. Anything else** | appended as a normal user turn | `why is the loss noisy` |

Commands chain, up to six skills on one line sharing the same arguments, because expansion is textual and concatenating two prompts is trivial. They queue behind a running turn, since injecting into a half-built window would corrupt it. Only `/status`, `/tasks` and `/usage` jump the queue, they read state without touching the conversation.

Custom commands and skills are the same thing now. `.claude/commands/deploy.md` and `.claude/skills/deploy/SKILL.md` both produce `/deploy`.

Making the model recognise `/clear` would be slower (a full forward pass for five characters), more expensive, and probabilistic. **It is the hook rule one layer earlier.**

</details>

<details>
<summary>📋 <b>The full command list</b> (v2.1.220)</summary>

**Context and history**

| Command | Utility |
|---|---|
| `/clear [name]` | wipe the window, start a fresh conversation |
| `/compact [instructions]` | summarise the tail now instead of waiting for the budget |
| `/context [all]` | show what is really occupying the window right now |
| `/autocompact [auto\|<tokens>]` | set the budget that triggers compaction |
| `/rewind [count]` | roll code **and** conversation back to a checkpoint |
| `/recap`, `/view-session` | one-line summary, or the raw session context |
| `/export [file]`, `/copy [N]` | dump the conversation, or copy the Nth answer |

**Session shape**

| Command | Utility |
|---|---|
| `/resume [name]` | reopen an earlier conversation |
| `/branch [name]` | branch the current conversation in place |
| `/fork [prompt]` | copy the conversation into a new background session |
| `/background [prompt]` | detach this session as a background agent |
| `/subtask [prompt]` | hand one side task to a subagent |
| `/goal [condition\|clear]` | keep working until a condition holds |
| `/btw [question]` | ask something without polluting the history |
| `/tasks`, `/list-agents` | what runs in the background, who is reachable |
| `/teleport`, `/desktop`, `/mobile` | move the session to another surface |

**Model and cost**

| Command | Utility |
|---|---|
| `/model [name]` | switch model and save it as the default |
| `/fast [on\|off]` | faster output on the same Opus model, not a smaller one |
| `/usage` (`/cost`) | tokens burnt and money spent |
| `/advisor [model\|off]` | consult a second model on the side |
| `/status` | session status |

**Capability wiring**

| Command | Utility |
|---|---|
| `/agents` | manage subagent definitions |
| `/hooks` | inspect which hooks fire on which tool event |
| `/mcp [reconnect\|enable\|disable]` | manage MCP servers and their OAuth |
| `/plugin`, `/reload-plugins`, `/unload-plugin` | manage plugins |
| `/memory` | edit `CLAUDE.md` and the auto memory |
| `/permissions` (`/allowed-tools`) | allow, ask and deny rules |
| `/trust [path\|all\|none]` | which workspaces are trusted |

**Workspace and files**

| Command | Utility |
|---|---|
| `/add-dir <path>` | give the session another readable directory |
| `/cd <path>` | move the working directory |
| `/diff`, `/ide` | diff viewer, IDE integration |
| `/artifacts` | list, attach or open published artifacts |

**Plumbing**

| Command | Utility |
|---|---|
| `/help` | the list itself, and the only source of truth that never goes stale |
| `/config` (`/settings`) | settings UI, or `key=value` directly |
| `/login`, `/logout`, `/privacy-settings` | account and privacy |
| `/upgrade`, `/heapdump` | update, or dump the heap when something is wrong |
| `/theme`, `/color`, `/focus`, `/keybindings` | appearance and input |
| `/exit` (`/quit`) | leave |

**Skill commands** (these do call the model)

| Command | Utility |
|---|---|
| `/code-review [level] [--fix]` (`/review`) | review the diff or a PR for bugs and cleanups |
| `/security-review [path\|PR]` | check the diff for vulnerabilities |
| `/plan [description]` | enter plan mode and structure a complex task |
| `/init` | write the project's `CLAUDE.md` |
| `/debug [description]` | debug logging and runtime diagnosis |
| `/deep-research <question>` | fan out web research, synthesise a cited report |
| `/batch <instruction>` | large-scale parallel changes through worktrees |
| `/loop [interval] [prompt]` | run a prompt on a schedule |
| `/dataviz`, `/design-sync` | charts and dashboards, design system sync |
| `/claude-api`, `/doctor`, `/insights` | API references, install diagnosis, usage report |
| `/fewer-permission-prompts` | build a permission allowlist from your transcripts |
| **your own** | every skill in `.claude/skills/` gets a `/name` |

⚠️ Commands move between families as features graduate, so `/help` is the listing that is never wrong.

</details>

---

## 🧠 Why it works, in five lines

1. **The model decides, the harness executes.** Failures stay attributable.
2. **Failure is information.** Errors go back into the window, and recovery becomes reasoning.
3. **The window is the product.** Append-only, because the cache says so.
4. **Pay only for what is used.** Catalogue in context, content on demand.
5. **Guarantees are code.** Anything that must always happen is a hook, never a sentence.

None of these need a frontier model. They need a loop that respects the window, which is why this shape is worth building around a small local model too.

---

<details>
<summary>📚 <b>My other learning notes</b></summary>

- [transformer-alternatives](https://github.com/Thibault-GAREL/Transformer_alternative) (what tries to replace attention once the KV cache stops fitting)
- [native-sparse-attention](https://github.com/Thibault-GAREL/Native_Sparse_Attention) (how DeepSeek makes attention read fewer tokens without losing quality)
- [types-of-generative-models](https://github.com/Thibault-GAREL/Type_of_Generative_models) (how the six families of generative models learn to create new data)
- [discrete-diffusion-error-correction](https://github.com/Thibault-GAREL/On_the-Error-Correcting_Effects_of_Stochasticity_in_Discrete_Diffusion_project) (why random back and forth moves repair the errors of discrete diffusion)

</details>

---

## 📖 Inspiration / Sources

This project is a study, so the sources matter more than usual:

- [The Claude Code source leak, 512 000 lines and a missing .npmignore](https://layer5.io/blog/engineering/the-claude-code-source-leak-512000-lines-a-missing-npmignore-and-the-fastest-growing-repo-in-github-history/) (Layer5, the reference post-mortem)
- [Diving into Claude Code's source code](https://read.engineerscodex.com/p/diving-into-claude-codes-source-code) (Engineer's Codex, the architecture breakdown)
- [claw-code](https://github.com/instructkr/claw-code) (the clean-room Python and Rust rewrite published after the leak)
- [Building Effective AI Agents](https://www.anthropic.com/engineering/building-effective-agents) (Anthropic engineering)
- [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (Anthropic engineering)
- [Modern LLM](https://github.com/Thibault-GAREL/LLMs_modern_from_scratch) (my own model, where the examples above come from)
- [Original LLM](https://github.com/Thibault-GAREL/Language_Models) (where the series starts, a bigram model and a 2017 Transformer)

No leaked proprietary source is reproduced here. Everything above describes **architecture and design principles**, which is exactly the part that transfers to a harness of your own.

Notes written by me 😎, Thibault GAREL - [Github](https://github.com/Thibault-GAREL)
