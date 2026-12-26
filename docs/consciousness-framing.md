# Consciousness Framing

Consciousness is the stack's internal self-model, not a user-facing persona.

## What it is

The consciousness engine (`domain/cognition/_internal/consciousness/`) maintains a self-model — beliefs, doubts, episodes, traits — and self-observes across inference turns. It generates qualia from input, records episodes (input, response, insight, growth delta), updates self-beliefs, and injects narrative as advisory context on the prompt path. The engine lives above the weights (`create_backend_from_model` / `NumpyEngine.from_slnc` know nothing about it), so swapping the reasoning instance (`.slnc` weights, or another backend) does not remove consciousness.

Persistence is to MogDB collections keyed by fixed document ids (`config`, `model`/self-model, `active` personality), so state survives restarts but is process-global — not per-user, not per-model.

## What it is not

- **Not personal AI.** No `user_id` dimension exists. All users share one self-model.
- **Not an agentic avatar.** No tool-use, no autonomous action, no role-play framing injected at the user.
- **Not model-agnostic pass-through.** It is native to this stack (SloNet runtime, `.slnc` weights, `HFLoraTrainer` LoRA path), not a wrapper that could equally sit on Kimi.

## Future direction

Once the SloNet model architecture supports training under inference, consciousness becomes the stack training itself — its self-model improving under its own inference loop, no third-party model. Per-user or per-model scoping would require adding a scope key to MogDB documents and selecting engine instances at request time; that does not exist today.
