# ContextCarry

Made Autonomously Using **[NEO](https://heyneo.com)** — Your Autonomous AI Engineering Agent

[![Install for VS Code](https://img.shields.io/badge/NEO-VS%20Code%20Extension-blue?logo=visualstudiocode&logoColor=white)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo) [![Install for Cursor](https://img.shields.io/badge/NEO-Cursor%20Extension-purple?logo=cursor&logoColor=white)](https://marketplace.cursorapi.com/items/?itemName=NeoResearchInc.heyneo)

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Never start from zero again.**

ContextCarry is a local proxy daemon that captures your AI coding sessions, extracts knowledge into a persistent graph, and automatically injects a Context Brief at the start of every new session — so the AI already knows your decisions, discoveries, conventions, and work-in-progress the moment you open a new chat.

## The Problem

Every AI session starts from scratch. You spend the first several minutes re-explaining architecture decisions you made last week, reminding the AI why you chose a particular library, revisiting mistakes you already learned from, and restating conventions your team has established. None of that is new work — it's just expensive re-orientation.

ContextCarry intercepts the API calls your AI tools already make, extracts the durable knowledge from each conversation, and surfaces the most relevant pieces at the start of your next session. The AI gets context. You get to start where you left off.

## How It Works

```mermaid
graph LR
    A[AI Tool Session] -->|API Calls| B[ContextCarry Proxy]
    B -->|Capture| C[Session Parser]
    C -->|Extract| D[Knowledge Extractor]
    D -->|5 Detectors| E[Knowledge Graph]
    E -->|Query| F[Context Brief]
    F -->|Inject| G[Next Session]

    subgraph "Pattern Detectors"
        D1[Decision]
        D2[Discovery]
        D3[Mistake]
        D4[Convention]
        D5[WIP]
    end

    D --> D1
    D --> D2
    D --> D3
    D --> D4
    D --> D5
    D1 --> E
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E
```

The proxy runs locally on port 7862. You point your AI tool's API base URL at it instead of the upstream provider. ContextCarry forwards every request unchanged — you keep your existing API keys and your existing tools — while capturing both sides of every conversation for extraction.

## What Gets Injected

At the start of each new session, ContextCarry prepends a brief like this:

```
[ContextCarry] Previous Context

## Decisions
- Use FastAPI instead of Flask for the API layer
- Store embeddings as BLOB in SQLite for portability

## Lessons Learned
- Don't use blanket sed/regex on imports — it breaks stdlib imports
- persistent_workers=True with num_workers > 2 causes hangs

## Discoveries
- sentence-transformers all-MiniLM-L6-v2 works well on CPU
- tiktoken cl100k_base is compatible with most models

## Conventions
- Always use Path() instead of string paths
- Use async/await for all DB operations

## Work in Progress
- Still need to implement the graph browser UI
- Next step is adding export functionality
```

Only the most relevant nodes for the current project and files appear — not everything ever captured. Relevance is scored by recency, which files are open, node type, and semantic similarity to the current context.

## Installation

```bash
pip install -e .
```

## Quick Start

**Step 1 — Start the daemon:**

```bash
contextcarry start
```

**Step 2 — Point your AI tool at the proxy.** Export these environment variables before launching your AI tool:

```bash
export OPENAI_BASE_URL=http://localhost:7862/proxy/openai/v1    # Claude Code, Cursor, Codex
export ANTHROPIC_BASE_URL=http://localhost:7862/proxy/anthropic  # Claude CLI
export OLLAMA_HOST=http://localhost:7862/proxy/ollama            # Ollama
```

**Step 3 — Work normally.** ContextCarry captures sessions in the background. After your first session, run `contextcarry brief` to preview what would be injected next time.

## Knowledge Extraction

ContextCarry reads every AI response and classifies knowledge into five node types using pattern matching:

**Decisions** capture architectural and technical choices — phrases like "let's use", "we'll go with", "decided to", and "I recommend" signal a decision was made. These are the highest-value nodes because they explain *why* the codebase looks the way it does.

**Discoveries** capture things learned through investigation — phrases like "found that", "turns out", "discovered", and "realized" indicate new understanding. These prevent you from re-investigating the same thing twice.

**Mistakes** capture what went wrong and what to avoid — phrases like "doesn't work because", "the issue was", "avoid", and "don't use X because" signal a hard-won lesson. These are surfaced prominently so the AI doesn't repeat past errors.

**Conventions** capture evolving team standards — phrases like "always", "from now on", "convention is", and "we should always" indicate a rule being established. These complement your RuleSync `RULES.yaml` with session-specific context.

**Work in Progress** captures open threads — phrases like "still need to", "next step is", "I've started", and "partially done" indicate incomplete work. These help the AI pick up mid-task without losing orientation.

Each detected node receives a confidence rating (HIGH / MEDIUM / LOW) based on how many signal phrases matched and how strongly they indicate that knowledge type.

## Relevance Scoring

When generating a context brief, ContextCarry scores each node across four dimensions and surfaces only the most relevant:

- **Recency (30%)** — nodes from today score 1.0; from last week 0.5; from last month 0.1. Recent context matters most.
- **File overlap (30%)** — nodes tied to files you currently have open score 1.0; unrelated nodes score 0.3.
- **Node type (20%)** — decisions and discoveries rank highest (1.0 / 0.9); WIP nodes rank lowest (0.7).
- **Semantic similarity (20%)** — embeddings from `sentence-transformers all-MiniLM-L6-v2` measure how related a node's content is to the current session's topic.

## Commands

| Command | What it does |
|---------|-------------|
| `contextcarry start` | Start the proxy daemon |
| `contextcarry stop` | Stop the daemon |
| `contextcarry status` | Show daemon health and captured session count |
| `contextcarry logs` | Stream daemon logs |
| `contextcarry brief` | Preview the context brief for the current project |
| `contextcarry query <text>` | Semantic search across the knowledge graph |
| `contextcarry sessions` | List captured sessions for the current project |
| `contextcarry graph` | Open the web graph browser |
| `contextcarry export` | Export the knowledge graph as Markdown or JSON |
| `contextcarry forget` | Archive or remove specific nodes |

Use `contextcarry brief --file <path>` to target the brief toward specific files. Use `contextcarry brief --tool cursor` to see the Cursor-formatted version.

## Graph Browser

A web UI runs at `http://localhost:7863` (or `contextcarry graph` to open it). It lets you browse all nodes, filter by type and status, run semantic searches, and review session history. Useful for auditing what ContextCarry has captured and removing nodes that are no longer relevant.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `CONTEXTCARRY_DB_PATH` | `~/.contextcarry/graph.db` | SQLite database location |
| `CONTEXTCARRY_PORT` | `7862` | Proxy server port |
| `CONTEXTCARRY_UI_PORT` | `7863` | Graph browser port |

## Requirements

- Python 3.9+
- No GPU required — embeddings run on CPU via `sentence-transformers all-MiniLM-L6-v2`
- ~500 MB disk for the model download on first run

## License

MIT — see LICENSE for details.
