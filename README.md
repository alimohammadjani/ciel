# Ciel (the brain)

The brain of a learning agent that works without labels: it builds "concepts" from the objects it sees, learns how those concepts behave from the outcomes of its own actions, has curiosity, energy and emotion, sleeps and reviews what it learned, and learns names from a teacher who speaks very little. The body (for example Godot) is connected later, and only to `Agent`.

Status: the brain is complete. It has been tested on synthetic input (stages 1 to 8) and on real Fashion-MNIST images (stages 9 and 10). No body is connected yet.

## Setup

```
source .venv/bin/activate
python -m pytest tests -q            # all tests
```

Requirements: numpy, pyyaml, torch (torch is only used for the encoder; the encoder is trained on the GPU, and the rest of the brain runs on the CPU).

## Structure

| Path | Purpose |
|---|---|
| `ciel/agent.py` | **The only connection point for a body:** brain + world model + curiosity + energy + emotion + sleep in one loop |
| `ciel/brain.py` | Encoder, memories, analyzer, consolidation, concept splitting, behavior-based correction, mixed-concept guard, router |
| `ciel/memory/` | `concepts.py` (summarized knowledge: mean, spread, behavior), `episodic.py` (episodes), `working.py` (short-term) |
| `ciel/analyzer.py` | Fast analyzer: familiar / semi-familiar / unfamiliar |
| `ciel/world_model.py`, `drives.py`, `emotion.py`, `energy.py`, `sleep.py` | Outcome prediction, curiosity, emotion, energy, sleep |
| `ciel/language.py`, `decision.py` | Word ↔ concept links, choosing the next action (examine / another object / ask / rest) |
| `ciel/split.py` | Splitting a mixed concept (two-way and multi-way, based on behavior) |
| `ciel/router.py` | Router: a linear classifier "raw shape → concept" trained on the brain's own labels |
| `sim/` | Synthetic world (`action_world.py`), real-image world (`real_world.py`), teacher (`teacher.py`) |
| `experiments/` | Stage experiments, diagnostics and sweeps (see below) |
| `config/` | `default.yaml` (synthetic input), `real_images.yaml` (real-image profile) |

## Configuration

`load_cfg()` reads only `default.yaml`; `load_cfg("real_images")` layers the real-image profile on top of it (dimensions 784/32/256, spread cap, cleanup of tiny concepts, multi-way splitting, word spreading with evidence, mixed-concept guard, behavior correction, router). The stage 9 and 10 features are switched off (or kept at their previous values) in `default.yaml`, so stages 1 to 8 stay unchanged. The concept vector was about 64 in the original design; 16 (synthetic) and 32 (images) have been enough so far, and it can be increased with `concept_dim`.

## Connecting a body

```python
from experiments.run_stage1 import load_cfg
from ciel.agent import Agent

cfg = load_cfg("real_images")          # or load_cfg() for simple input
agent = Agent(cfg, n_actions=4, out_dim=4)
agent.pretrain(unlabeled_inputs)       # encoder: a few thousand unlabeled inputs (frozen afterwards)

info = agent.step(raw_features, outcome_fn, word=None)   # body: the object's features + a function "perform action a and return the outcome"
move = agent.next_move()               # examine / switch / ask / rest
word = agent.carry_out(move, word_fn)  # Agent handles ask and rest itself; the body handles switch and examine
agent.say(raw_features)                # the object's name (None if not sure)
agent.understand("word")               # word → concept
agent.snapshot()                       # report on energy, emotion, concepts, memory
```

- If Ciel is asleep, `step` ignores the input and returns `info.asleep=True`; falling asleep and waking up happen automatically.
- External labels must never enter the brain; only the teacher (a word) and the outcomes of actions.
- Not available yet: saving/loading the brain's state to disk; retraining the encoder during sleep (right now it is frozen after pretraining).

## Experiments

Run from the project root: `python -m experiments.<name>`

| Experiment | What it measures |
|---|---|
| `run_stage1` … `run_stage8` | Stages 1 to 8 on synthetic input (concept formation, behavior, energy/emotion/sleep, concept splitting, words and decisions) |
| `run_stage9` | Real images, 8000 steps. `--quick` for a fast run, `--old` for no multi-way splitting and no guard |
| `baseline_stage9` | Plain k-means on the same images (an unlabeled clustering baseline) |
| `diag_stage9`, `sweep_stage9` | Diagnostics and settings sweeps on real images |
| `run_stage10` | A 50,000-step life with new classes arriving in 4 waves; memory / speed / number of concepts / forgetting / new learning. `--encoder-first`, `--old-words`, `--set key=value` |
| `diag_stage10` | Why the early classes degrade: a per-class table, the giant concept, merge/removal/correction events |

## Main results (seed 7, `real_images` settings; latest run)

- Real images, 10 classes, no labels: concept accuracy ≈ 62% (k-means 58–64%; nearest mean with labels ≈ 67%).
- 50,000-step life: memory, speed, number of concepts and learning of new classes all pass ✓; accuracy on the first 4 classes goes from 95% to 75% (part of this is unavoidable; `run_stage10` also prints a labeled reference).
- Names: "wrong" ≈ 17% (≈ 7% in the version without the router), "said" ≈ 38%; staying silent is better than saying a wrong name.
- One seed only; differences of a few percent between runs may be noise.

## What we learned (for whoever continues)

- A concept vector plus "nearest mean" cannot separate similar classes (T-shirt / shirt / pullover / coat); behavior can. So membership is corrected using the outcome of actions (`Brain.behavior_fix`), and the router learns "shape → concept" from these same labels.
- The router only works on objects that are "familiar" and close; if it also touches semi-familiar objects, a new class never builds its own concept.
- The "noise floor" of the mixed-concept guard should come from the behavior of the large concepts (`concept10`); the quartile of all pairs (`pairs25`) goes up when most concepts are mixed.
- When a concept is split, the words must go to the piece that has the evidence for them (`split_words: evidence`), not to all pieces.
- For each class, the synthetic outcome table is effectively a hidden label; `real_world.py` has a "similar objects give similar outcomes" mode, which is more honest.