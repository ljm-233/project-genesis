# Project Genesis · Design and roadmap

[简体中文](vision.md) · **English**

[Home](../README.en.md) · [Experiment protocols](experiments.en.md) · [Observation and memory roadmap](genesis-memory-roadmap.en.md)

## One decision

A blue agent starts on the left side of a room. A red block sits on the right. A wall separates them, with a doorway near the bottom. Asked to push the block into the target zone, the agent proposes three sequences. It could go straight, follow the wall to the door or back up to clear a corner.

All three predictions start from the same internal state. The predictor advances each trajectory using the proposed actions. The planner weighs remaining distance, collision risk and uncertainty. The agent executes only the first action, observes the room again and replans. If the door suddenly closes, the viewer should show where the prediction first went wrong.

We start with a smaller question. Can a model anticipate a ball bouncing before it reaches the wall? If it can, we can test whether this improves decisions.

## How the components fit together

```mermaid
flowchart TD
    O[Current frame and previous action] --> E[Visual encoder]
    E --> H[State history and working memory]
    H --> A[Candidate action generator]
    G[Goal image or instruction] --> A
    H --> F[Action-conditioned predictor]
    A --> F
    F --> P[Compare predicted futures]
    G --> P
    P --> X[Execute the first action]
    A -->|Direct control baseline| X
    X --> O
    O --> R[Observed experience]
    R -->|Training and calibration| F
```

| Component | Input → output | First experiment |
| --- | --- | --- |
| Perception | Frames → features | Small CNN on 64×64 RGB images with a 128-dimensional latent state |
| Working memory | Previous memory, action and features → updated memory | Start with two frames and compare a GRU. One frame often leaves direction ambiguous |
| World model | State history and an action → next state | Reuse one predictor. Compare supervision at the endpoint alone with supervision at intermediate steps |
| Action proposals | Current state and goal → feasible sequences | Start with short discrete sequences, then train a goal-conditioned action head inspired by INTACT |
| Planning | Predictions, goal and costs → first action | Use model predictive control, observe after every step and log each candidate score |
| Interpretation | Predicted features → coordinates | Freeze the encoder and train a separate linear probe. Report its error independently |

**What the model can see.** Reserve simulator positions, velocities and collision flags for auditing, evaluation and independent probes. Experiment 00 explicitly allows ball coordinates as a baseline. The visual model can use future frames as training targets. During a rollout it can use only observations available at decision time, the goal and candidate actions.

**When to plan.** Compare direct control and planning with a fixed budget using the same observations and goals. After calibrating uncertainty, test whether disagreement among predictors can guide how many candidates to try. Keep the direct baseline to measure the cost of extra decision time.

## What the agent remembers

- **Working memory** retains motion cues. Move the ball behind a screen and measure how memory length affects the predicted position when it reappears.
- **Episodic memory** records time, scene, action, prediction and outcome. Start with SQLite event queries. Add vector search only once retrieval has measurable value.
- **Long-term learning** updates parameters by replaying earlier experience. After introducing each new object, retest familiar objects to measure forgetting.
- **Offline imagination** starts from an observed state and tries actions the agent did not take. Store synthetic trajectories separately with the model version and horizon. Check sampled branches against the simulator and shorten rollouts when they drift. Imagined data can guide a policy. Keep it out of the ground-truth labels for the world model.

## Curiosity experiment

Put a spring with learnable dynamics in one room and a screen displaying random noise in another. Rewarding surprise alone could keep the agent staring at noise.

Try rewarding learning progress. Measure error on the same independent probe samples before and after an update and smooth the difference over several updates. Exclude probe samples from training and reserve separate scenes for the final test. Track time in each room and prediction error on fresh trajectories. A change in room preference alone cannot show that the agent learned more.

## Viewer

The planned viewer uses FastAPI, WebSocket and browser Canvas. An observed replay on the left shares a timeline with predicted branches on the right. Pause, step forward, switch candidates or return to the first deviation. Align training curves, model versions and memory samples with trajectory timestamps.

For latent predictions, use the probe to plot positions and uncertainty ranges. Label observed frames, decoded predictions and simulator counterfactuals by source. Generate events from measured collisions, errors and decisions so readers can trace each explanation to its evidence.

## Roadmap

| Stage | Minimal scene | Test |
| --- | --- | --- |
| 0 · Trajectories | Ball and four walls | Replay actions exactly and withhold future observations |
| 1 · Visual prediction | Ball, block and varied starting speeds | Beat constant velocity on unseen collisions |
| 2 · Goal-directed planning | Navigation, obstacles and pushing | Improve goal completion within the same decision budget |
| 3 · Spatial memory | Occlusion and two rooms | Find a hidden object after leaving the room |
| 4 · Tools | Box, key and door | Move the box, get the key and unlock the door |
| 5 · Language | Color, direction and speed instructions | Test object selection and direction separately on unseen combinations |
| 6 · 3D | MuJoCo tabletop tasks | Handle new viewpoints, depth and contact |
| 7 · Multiple agents | Two agents moving one object | Change partners and limit shared information to test cooperation |

## Research influences

| Project | Idea | Question to test |
| --- | --- | --- |
| [JEPA](https://github.com/facebookresearch/ijepa) | Predict in representation space | Do features retain position and velocity? |
| [SADL](https://github.com/zju3dv/SADL) | Prevent representation collapse during training | Can small batches maintain feature diversity? |
| [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) | Predict actions from state and goal | Does sampling a few proposals improve planning? |
| [Roll-JEPA](https://github.com/teee000/Roll-JEPA) | Apply a shared predictor repeatedly | Can a training-time predictor support reliable online planning? |
| [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) | Align language with state changes | Do opposite instructions transfer to unseen objects? |
| [DreamerV3](https://github.com/danijar/dreamerv3) | Imagine trajectories inside a learned model | Do imagined policies transfer back to interaction? |

Genesis will test these ideas through a common data interface and separate ablations. Compatibility between the projects' weights remains unverified.
