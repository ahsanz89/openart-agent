# Architecture

```mermaid
flowchart LR
  C[App, script or CLI] -->|photos + template ids| A[REST API<br>keys, limits, idempotency]
  A --> S[(SQLite + job folders)]
  A --> Q[In-process queue]
  Q --> W[Agent worker]
  W --> V[Decode and check photos]
  V --> M[Safety rules and classifiers]
  M --> P[Prompt built from templates]
  P --> R[Model registry]
  R --> D[Diffusers]
  R --> U[ComfyUI]
  R --> L[Classical preview]
  D & U & L --> K[Quality check]
  K -->|retry with a new seed| R
  K --> S
```

## Decisions

| Decision | Reason |
|---|---|
| Fixed templates and no free text | Predictable, testable, and removes most ways to ask for unsafe images |
| SQLite and an in-process queue | One GPU runs one job at a time, so Redis would add a service and no speed. Unfinished jobs resume after a restart |
| Models described in YAML | A model can be replaced without changing an app |
| `auto` skips the non-AI renderer | An app must never pass off a filter as an AI painting |
| Finished jobs can't change | A late worker can't undo a cancellation |
| Weights are not bundled | They keep their own licences and update separately |

## Limits

- One process owns the data folder. For several GPUs, run several agents and spread jobs in your own backend.
- Rate limits are per process.
- Face counting helps to catch missing or extra people but does not measure likeness.
