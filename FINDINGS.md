# The Reservoir Attention Network: Cross-Pass State in Pretrained Transformers via Content-Addressable Reservoir Injection

## Abstract

A language-model agent that is busy working cannot take in new input until its turn ends. The
person running it can wait, or can kill it and risk leaving a task half done. Part of what is
missing is state that keeps changing between forward passes: a standard transformer carries nothing
from one call to the next except the text in its context window. We test whether a fixed, random
echo-state reservoir, attached to a pretrained transformer, can supply that state when
only a readout and light LoRA adapters are trained.

How the state is injected decides whether the model uses it. On GPT-2-small, with the context wiped
between passes, adding the reservoir state to the residual stream leaves recall of a secret word at
chance (0.17). Giving the model the same state as prefix tokens it can attend to raises recall to 1.00
in the main run. This depends on the training seed: in a repeated test, 13 of 24 runs reached 1.00 and
most of the others stayed at chance. With a 2048-node reservoir and an input scaling matched to the
model, recall also reaches 0.83 and 1.00 on Qwen2.5-1.5B (two seeds) and 1.00 on Qwen2.5-0.5B.
GPT-2-medium stays at chance at all seven input scalings we tried, and capacity is limited to tens of
items. GPT-2's activations saturate a reservoir driven at unit scale; scaling them to between a quarter
and a tenth avoids this.

On a battery of eight stateful tasks, a stateless control matches the timing scores, so those scores are
not evidence for the reservoir. Recall in the battery rose to 1.00, against 0.000 for the control, by
the end of a single run that combined small adapters, a decaying learning rate and a loss that penalizes
ignoring the state; the other content tasks stayed low. In separate synthetic tests, a gate reading the
reservoir detects an unresolved event with F1 0.96, against 0.34 without carried state, and a stop
signal sent once stays detectable for three passes. We have not trained or tested the interruption of a
live agent. Code and weights are released.

## Introduction

Can a fixed, randomly initialized reservoir, attached to a pretrained transformer, give the model state
that survives between forward passes? And which reservoir settings make that state usable? We study both
questions at small scale, on models from GPT-2 to 3B parameters and one consumer GPU. We call the
architecture the Reservoir Attention Network (RAN), and a model built with it a Reservoir Agent.

The main results are:

- **The injection method decides whether the state is used.** On GPT-2-small, adding the reservoir
 state to the residual stream leaves recall at chance. Presenting the same state as key/value prefix
 tokens gives 1.00 in the main run, against 0.17 when the reservoir is wiped between passes. Training
 does not always succeed: 13 of 24 repeated runs reached 1.00.
- **Real activations need a scaled-down input.** The change in dynamics at spectral radius 1 is still
 there with real GPT-2 activations, but the input must be scaled to roughly one-quarter to
 one-tenth to avoid saturating the reservoir.
- **Recall also works on Qwen2.5-0.5B and 1.5B.** With a 2048-node reservoir and an input scaling
 matched to the model, recall is 0.83 to 1.00.
- **It does not work everywhere.** GPT-2-medium stays at chance at all seven input scalings, Hermes-3B
 does not converge, and capacity is limited to tens of items. In the eight-task battery, a stateless
 control matches the timing scores.

The tasks are deliberately simple. Recalling a secret word after the context is wiped is close to the
smallest task that needs state between passes, so it tests the mechanism and says little about how
useful the mechanism would be in an agent. An agent that runs continuously is the long-term aim of the
project and is outside this study.

## Architecture

Each forward pass updates the reservoir once. The reservoir reads the hidden state that leaves a block
in the middle of the model, through a fixed random projection W_in. In the recall experiments it reads
the hidden state of the last token. The update is

 r(t) = (1 − a)·r(t−1) + a·tanh( W_r · r(t−1) + W_in · x(t) )

where x(t) is that hidden state, a ∈ (0, 1] is the leak rate, and W_r is a fixed random sparse matrix
scaled to a chosen spectral radius. The recall and battery experiments use a = 1, which reduces this to
r(t) = tanh(·), and a spectral radius of 0.9.

A trained readout W_out returns the state to the model in one of two ways:

- **Additive.** The state is projected to one vector and added to the residual stream at the block the
 reservoir reads from.
- **KV-prefix.** The state is projected to 8, 16 or 32 pseudo-tokens placed before the input. They pass
 through the model like ordinary tokens, so every layer can attend to them. The state used here is the
 one left by the previous pass.

We train the readout and LoRA adapters on the attention projections of every layer; the original
weights, W_r and W_in stay fixed. A few runs, marked in the results, also adapt the MLP layers or
unfreeze the upper half of the model. The battery adds a small trained gate. The original design
attached the reservoir's keys and values inside a single middle layer. The KV-prefix method tested here,
shown in the diagrams below, is a simpler version that reaches all layers.

In a standard transformer nothing computed in one pass is kept for the next, apart from the text in
the context window (and a cache of it).

![A standard transformer over two passes. Within a pass, each token attends to itself and to earlier tokens (not every connection is drawn). No state is kept for the next pass.](docs/diagram-transformer.svg)

The RAN adds one recurrent state beside the model. That state is kept when the context is wiped.

![The Reservoir Attention Network as tested (KV-prefix), over two passes. The state left by one pass becomes prefix tokens in the next, through the trained readout W_out, and every layer can attend to them. A middle block then updates the state through W_in. The state survives when the text is wiped.](docs/diagram-ran.svg)

![One reservoir update. The activation of a middle block (through W_in) and the previous state (through W_r) are added and passed through tanh. The trained readout W_out returns the state to the model.](docs/diagram-architecture.svg)

![The two injection methods. Additive: the updated state is projected to one vector and added after the middle block, in the same pass. KV-prefix: the state from the previous pass becomes pseudo-tokens that every layer can attend to.](docs/diagram-residual-reservoir.svg)

Classical reservoir computing is sensitive to the random draw: the quality of a fixed reservoir varies,
and the readout has to do all of the task. Here the pretrained transformer does most of the work, and
the reservoir only adds memory. This also fits our seed experiment, which found no evidence that the
choice of reservoir matters at our training budget.

## Related Work


**Reservoir computing.** Echo state networks (Jaeger, 2001) and liquid state machines (Maass et al.,
2002) keep the recurrent weights fixed and random, and train only a readout. Lukoševičius and Jaeger
(2009) survey the field. A reservoir is usable when it has the *echo state property*: the influence of
past states and inputs must fade. Scaling the recurrent matrix to a spectral radius ρ < 1 almost always
gives this property, but ρ < 1 is neither strictly necessary nor sufficient, and memory does not always
peak at the edge of chaos. Linear memory capacity is at most the number of nodes N. Since it is not
known whether these rules carry over to transformer activations, we measure the dynamics directly.

![Classical reservoir computing. A fixed random W_in projects the input into a fixed random recurrent network, and only the linear readout W_out is trained.](docs/diagram-reservoir-computing.svg)

![The echo state property (illustration). The influence of an input on the reservoir state decays toward zero over later passes, so reservoir memory fades and is limited by reservoir size.](docs/diagram-echo-state.svg)

**Limits of stateless transformers.** Within one forward pass, a fixed-depth, finite-precision
transformer can compute only a limited class of functions. Saturated transformers are in TC⁰ (Merrill,
Sabharwal & Smith, 2022), and log-precision transformers are captured by first-order logic with majority
quantifiers, FO(M) (Merrill & Sabharwal, 2023). Fixed-size attention cannot model unbounded hierarchical
structure without growing in depth (Hahn, 2020). State carried between passes is one way past these
limits, but the known constructions (Pérez et al., 2019; Siegelmann & Sontag, 1995) assume arbitrary
precision.

**Transformers with recurrence or memory.** The table classifies earlier systems by whether the
recurrence is trained or fixed and random, and by how far the state persists.

| System | Recurrence | State persistence |
|---|---|---|
| Transformer-XL, Compressive Transformer | trained | within sequence (cached segment) |
| Universal Transformer | trained | intra-pass depth (not temporal) |
| Block-Recurrent Transformer | trained (gates) | within sequence |
| Memorizing Transformers | trained retrieval | within document (stored kNN) |
| Recurrent Memory Transformer | trained (memory tokens) | across segments of one sequence |
| RWKV, RetNet, S4 / Mamba | trained | within sequence (RNN/SSM form) |
| Titans | trained (test-time updates) | within a stream |
| RAN (this work) | fixed-random | across independent forward passes |

Every earlier system in the table trains its recurrence and carries state within one sequence or chain
of segments. The authors of Block-Recurrent Transformers also report the failure we see with additive
injection: the model ignores the state unless the task requires it.

Four recent systems are closer: Reservoir Transformers (Shen et al., 2021), Echo State Transformer
(Bendi-Ouis & Hinaut, 2025), Echo Flow Networks (Liu & Xu, 2025) and Frozen in Time (Singh et al.,
2025). They are trained from scratch and work within one sequence. None attaches a fixed random
reservoir to a pretrained language model to carry state between independent passes, and we found no
other system that does. Köster and Uchida (2025) use a reservoir as a language model in place of a
transformer, and find it cheaper to compute but less accurate.

## Motivation

A standard transformer represents time as token position, which is an index into the input. The
reservoir state r(t) instead depends on every pass since the first one, and it survives when the
context is truncated or wiped. This is what we mean by a time axis: a variable the model carries that
does not depend on the current input. When the context has been wiped, noticing an unresolved thread or
estimating elapsed time needs some variable of this kind.

The complexity results cited above are a second reason to study state between passes, since a
finite-precision transformer is limited to TC⁰ or FO(M) within one pass. We do not prove that a
finite-precision reservoir lifts that limit, and none of our results depend on it.

## Method

We work in four steps:

1. Check that attaching the reservoir with a zero readout leaves the base model's outputs unchanged.
2. Run the reservoir over a range of spectral radii and input scalings, on synthetic input and on GPT-2
 activations, and measure saturation, effective dimensionality, and how well different inputs stay
 distinguishable.
3. Train the readout and adapters on tasks that need state between passes, and compare each result with
 a control that has no carried state.
4. Extend the recall task to a battery of eight tasks.

## Results

Figures supporting the results are collected in Appendix: Figures.

### Attaching the reservoir leaves the base model unchanged at zero readout

We hook a mid-depth block of pretrained GPT-2 so that its hidden states drive the reservoir and the
reservoir state is written back into the residual stream (`h' = h + W_out·r(t)`). With `W_out = 0`, the
next-token logits are identical to those of the original model (`allclose`, atol 1e-5). This must be
true by construction, so it only checks that the hook is wired correctly. It does not show that the
model keeps its ordinary abilities after training, which we did not measure. With a nonzero `W_out` the
logits change, and the reservoir state after two passes differs from the state after one.

### Reservoir dynamics on real activations

We swept the spectral radius ρ over [0.1, 2.0].

**The echo state property breaks at ρ ≈ 1.** We start the reservoir from two random states, give it no
input, and measure whether the difference between them disappears. Below ρ = 1 it does, and above ρ = 1
it does not. This holds for reservoirs driven by synthetic input and by real GPT-2 mid-layer
activations. On real activations the remaining difference is 0.000 for ρ ≤ 0.9, 0.10 at ρ = 1 and about
0.95 above. With input at unit scale, the reservoir forgets its initial state at every ρ, so the
boundary matters mainly on passes with no input.

**Real activations saturate the reservoir.** At unit input scale, GPT-2 activations pin about 0.86 of
the units near ±1, against less than 0.15 for synthetic noise. They also raise the effective
dimensionality (participation ratio about 0.41·K, against about 0.05·K).

**Scaling the input down fixes this.** At ρ = 0.95, saturation crosses 0.5 at an input scaling of about
0.24 and is near zero below about 0.05. Between 0.08 and 0.24, saturation is 0.08 to 0.49 while the
reservoir still separates different inputs well (separation 1.03 to 1.26, participation ratio about
0.39·K). For GPT-2 activations we therefore recommend an input scaling of roughly one-quarter to
one-tenth. The recall results below show that the best value depends on the model.

### A linear readout recovers past inputs

In the delay-memory task the reservoir is driven with independent random inputs u(t), and a linear
ridge readout is trained to reproduce u(t−τ). The readout recovers the input from about 12 steps back
at R² ≈ 1 and from about 18 steps back at R² > 0.5. The total linear memory capacity is 17.4 (Σ R² over
τ ≥ 1). The same readout trained on the current input scores 0 at every delay ≥ 1, because independent
inputs carry no information about their own past.

### Does the choice of random reservoir matter?

We tested whether some fixed random reservoirs are better than others, and whether a cheap measurement
could identify them before training. On the delay-memory task, 12 seeds gave memory capacities from
17.4 to 20.7, a spread of about 19%. The untrained participation ratio did not predict that ranking
(Spearman ρ = 0.08, p = 0.80, n = 12).

On the cross-pass recall task, populations of 12 and 20 seeds trained for 250 steps ranged from 1.00
to chance (0.17). That spread was mostly training noise: for the 12 seeds in both populations, recall
differed by 0.47 on average between the two runs. None of the untrained metrics we tried (realized ρ,
eigenvalue mean and spread, non-normality, participation ratio, delay-memory capacity) predicted
recall (|Spearman ρ| < 0.36, p > 0.14, n = 20), although labels this noisy could hide a real
relationship.

We then controlled the noise by seeding the trainable initialization and making training
deterministic, and trained 6 reservoir seeds with 4 initializations each. A one-way ANOVA grouped by
reservoir seed gave:

| Training steps | Mean recall per reservoir seed | F (df 5, 18) | p |
|---|---|---|---|
| 250 | 0.33 to 0.75 | 1.30 | 0.31 |
| 1500 | 0.21 to 0.83 | 1.43 | 0.26 |

At 1500 steps the runs mostly either succeed or fail: 13 of the 24 reach 1.00, 9 stay at 0.17 and 2
reach 0.33, a mean of 0.63. At both budgets the variation between reservoirs does not exceed the
variation between initializations. We found no evidence that the choice of reservoir matters here, so at
this budget it makes more sense to select over training runs than over reservoir seeds. A much larger
budget could change this.

## Cross-Pass Recall: The Injection Design

In the main experiment the model sees a secret word in the first pass, the context is wiped, and the
model must produce the word in the second pass. The only route between the two passes is the reservoir
state. We backpropagate through both passes to train the injection and the LoRA adapters.

**Controls.** The stateless control has the same architecture, settings and training budget, but is
trained and tested with the reservoir reset between the two passes. It never receives the word in the
second pass, so it can only guess. We also trained a small GRU on the same task. It reaches 1.00 when it
carries its hidden state and 0.17 when the state is reset, so the task is easy for trained recurrence.
The question here is whether a fixed random reservoir attached to a pretrained transformer can do it as
well.

**Additive injection fails.** The reservoir state is projected to one vector and added to the residual
stream. We tried driving the reservoir with the mean token and with the last token, and injecting at the
middle and last layers, for up to 500 steps. In every case the stateful model and the stateless control
both stay at 0.17, which is 1/6, or chance. The model learns to guess among the six words and ignores
the reservoir, as Block-Recurrent Transformers were reported to do when the task does not force the use
of state.

**KV-prefix injection works.** The reservoir state is projected into a few prefix pseudo-tokens that
the model can attend to at every layer. Recall reaches 1.00 (loss 0.02) and the control stays at 0.17.
A rerun of the same configuration with 600 steps gave the same result. Success depends on the training
seed, however: in the seed experiment above, which uses the same model and settings, 13 of 24 runs
reached 1.00 at 1500 steps. The method can carry the word between passes, but training does not find
that solution every time.

Both methods use the same kind of reservoir, so the difference comes from how the state reaches the
model. The two methods differ in more than one way, though: the prefix supplies 8 vectors to every
layer, and the additive method supplies one vector to one layer. We did not test these separately.

A third method, KV-append, would add reservoir rows directly to one layer's keys and values. We
implemented and unit-tested it in isolation, but HuggingFace's `generate` has no hook for it, so it is
not used in any result here.

### Recall across models and configurations

The table gives the main configurations we ran on the six-word task. Chance is 0.17. Except for the two
seeds shown for Qwen2.5-1.5B, each row reports single runs. Since runs on GPT-2-small vary
with the training seed, one failed run is weak evidence that a configuration cannot work.

| Model | Configuration | Stateful | Control |
|------------------------|--------------------------------------------------------|----------|----------|
| GPT-2-small (124M) | KV-prefix, default reservoir | 1.00 | 0.17 |
| GPT-2-medium (355M) | 512 nodes, input scaling 0.1, 1000 steps | 0.17 | 0.17 |
| GPT-2-medium | 512 nodes, curriculum | 0.17 | 0.17 |
| GPT-2-medium | 512 nodes, curriculum, 32 prefix tokens | 0.17 | 0.17 |
| GPT-2-medium | 512 nodes, curriculum, LoRA on attention and MLP, rank 32 | 0.17 | 0.17 |
| GPT-2-medium | 512 nodes, curriculum, upper 12 layers unfrozen | 0.17 | 0.17 |
| GPT-2-medium | 2048 nodes, seven input scalings from 0.05 to 1.0 | 0.17 | 0.17 |
| Qwen2.5-0.5B | 512 nodes, curriculum | 0.17 | 0.17 |
| Qwen2.5-0.5B | 2048 nodes, input scaling 0.1 | 0.17 | 0.17 |
| Qwen2.5-0.5B | 2048 nodes, input scaling 0.5 | 1.00 | 0.17 |
| Qwen2.5-1.5B | 512 nodes, 8 prefix tokens, input scaling 0.5 | 0.17 | 0.17 |
| Qwen2.5-1.5B | first Qwen2.5-1.5B row with input scaling 0.1 | 0.17 | 0.17 |
| Qwen2.5-1.5B | first row with 16 prefix tokens | 0.17 | 0.17 |
| Qwen2.5-1.5B | first row with 2048 nodes | 0.33 | 0.17 |
| Qwen2.5-1.5B | 2048 nodes, 16 prefix tokens, input scaling 0.1, seed 0 | 0.83 | 0.17 |
| Qwen2.5-1.5B | same, seed 1 | 1.00 | 0.17 |
| Hermes-3B, 4-bit and bf16 | four attempts, up to 2000 steps | 0.17 | 0.17 |
| Hermes-3B, 4-bit | 2048 nodes | 0.17 | 0.17 |

**Reservoir size and input scaling.** On Qwen2.5-1.5B, enlarging the reservoir is the only single change
that lifts recall above chance (to 0.33, or two words of six). Combined with the lower input scaling and
the wider prefix it gives 0.83 and 1.00. We did not test the settings in pairs, and each single change
was tried once. Projecting the 2048-node state to 256 dimensions before the readout also gives 0.83. On
Qwen2.5-0.5B, with the reservoir fixed at 2048 nodes, changing the input scaling from 0.1 to 0.5 takes
recall from chance to 1.00. The right scaling therefore depends on the model.

**Where it fails.** GPT-2-medium never leaves chance. In the curriculum run, which shows the secret
in the second pass and gradually removes it, the training loss starts at 0.89 and rises to 2.05 as
the hint disappears: the model can produce the word when it is visible, but does not learn to read
it from the reservoir. Because Qwen2.5-0.5B recovers and the smaller GPT-2-medium does not, model
size alone does not explain the boundary, and we do not know what does. On Hermes-3B the reservoir
state updates and gradients reach both the readout and the adapters, so the injection is connected,
but the loss plateaus at about 2.5 to 2.9. The 2048-node test on Hermes-3B used 4-bit weights, while
the Qwen runs used bf16. A bf16 test at that reservoir size does not fit on our 8 GB GPU, so the
Hermes-3B result does not settle whether the method works at 3B.

**Capacity.** Recall falls as the number of possible words grows, and is at chance by 48:

| Words | GPT-2-small (600 steps) | Qwen2.5-1.5B (2048 nodes, 800 steps) |
|---|---|---|
| 6 | 1.00 | 1.00 |
| 12 | 0.58 | 0.17 |
| 24 | 0.92 | 0.42 |
| 48 | 0.02 | 0.02 |

These are single runs (the other six-word run on Qwen2.5-1.5B gave 0.83), and the 12-word result is
below the 24-word result on both models. On Qwen2.5-1.5B we repeated the 12- and 48-word runs with 2000
steps: 12 words stayed at 0.17 and 48 words reached only 0.04, against a control of 0.02. We read this
as a limit in the tens of items. A precise capacity curve would need several seeds per point.

### A trained silence gate

An agent that runs on every pass needs to decide when to speak. We trained a gate on an "unresolved
thread" task: in a stream of events, a rare trigger opens a thread, and the gate should speak if there
was a trigger within the last 5 passes. The gate is a linear readout, trained once on the reservoir
state and once on the current input only.

| Gate input | F1 | Precision | Recall | F1 over seeds 0–2 |
|---|---|---|---|---|
| Reservoir state | 0.96 | 0.93 | 1.00 | 0.96–0.99 |
| Current input only | 0.34 | 0.20 | 0.97 | 0.34–0.45 |

The settings are K=300, T=4000, ρ=0.9 and input scaling 0.5, and the first three result columns are for
seed 0 on held-out data. The gate without state cannot see that a trigger happened earlier, so it speaks
almost all the time, which gives high recall and low precision. The gate on the reservoir state speaks
while the thread is open and stops when it is resolved. This is a synthetic event stream, not text from a
language model.

## The Stateful-Task Battery

### Tasks and training

The battery extends cross-pass recall to eight tasks. Each task is an episode: a scripted sequence of
passes in which the context is wiped at chosen points, so that only the reservoir state connects them.
Four tasks test remembered content (recall, accumulate, sequence, deferred) and four concern when to act
(timed, interrupt, self-initiation, silence). Timed, interrupt and self-initiation also need a word to be
remembered.

The loss is cross-entropy on the words to be produced plus a term for a gate that decides whether to
speak. We added the gate because training silence as "predict end-of-text" suppressed the content
tasks, which share the same output. With a separate gate, recall and silence can be learned together.

### First runs

In the first GPT-2 and Qwen runs, timed, self-initiation and silence scored about 0.4 to 1.0, and the
content tasks stayed near 0. The next section shows that the timing scores do not come from the
reservoir. The means in this table include those scores.

| Run on Qwen2.5-1.5B | Outcome |
|------------------------------------|------------------------------------------------------------|
| 1024 nodes, 3 reservoir seeds | best seed mean 0.41; seed 0 reaches accumulate 0.38, seed 1 reaches recall 0.31 |
| 1200-word vocabulary, 16 epochs | recall 0.00 throughout; best mean 0.332 at epoch 3 (silence 1.00, timed 0.62, self-initiation 0.60) |
| 8192 nodes, input scaling 0.1 | mean peaks at 0.349 in epoch 1 and falls to about 0 by epoch 4; recall 0; accumulate at most 0.12 |
| 4096 nodes, broad LoRA, rank 8 | recall 0.19, mean 0.392; an identical rerun gives recall 0.00, mean 0.337 |
| 4096 nodes, broad LoRA, upper layers unfrozen | recall 0.25; best mean 0.321, at step 200, then falls |
| 4096 nodes, broad LoRA, rank 32 | recall 0.19 |

The recall scores of 0.19 to 0.25 with broader adapters are not evidence of an improvement, because
the identical rerun returned to 0.00. The differences between seeds in the first row may be noise as
well, given the seed experiment above. Showing a real gain on the content tasks would need several
runs per configuration.

### What the timing scores measure

On Qwen2.5-1.5B the timing tasks first appeared to score well (silence 1.00, timed 0.64,
self-initiation 0.65). A control trained and tested with the reservoir reset before every pass gets the
same three scores and a slightly higher overall mean (0.415 against 0.345). They come from
the adapters and the current pass, and are not evidence of carried state.

The cause was the metric. In the `timed` task most steps require silence and only the last requires a
word, so a model that always stays silent scores 0.5, 0.67 or 0.75 depending on episode length, about
0.64 on average, which is the score we observed. We changed the loss to give the final step more weight
and now score only that step. With this correction:

| Run | Result on the emit step |
|---|---|
| GPT-2-small, timed | rises from 0.00 to about 0.25, noisy |
| Qwen2.5-1.5B, timed, trained with all eight tasks | 0.00 |
| Qwen2.5-1.5B, timed only, 4000 steps | averages about 0.08, one spike to 0.25, no upward trend |
| Qwen2.5-1.5B, timed, one-word vocabulary | emits correctly 24/24; stays silent when it should 24/45 |
| same, silence weighted 4 times | emits 0/24; stays silent 45/45 |

With a one-word vocabulary there is nothing to recall and only the passes must be counted, and the
model does much better. Recall is therefore the harder part of the task. Timing is still only partly
learned: changing the weights trades false emissions for missed ones, and no setting we tried gave
both. The same thing happened across the full battery, where the silence weight moved the gate between
always closed and always open while every emit task stayed at 0.00.

### Keeping recall in the battery

The battery first drew its words from a pool of 1200, far beyond the capacity measured above. We reran
the content tasks with the configuration that worked for the recall task (2048 nodes, input scaling 0.1)
and a pool of 16 words, where guessing gives about 0.06. Epochs are counted from 0. At epoch 1 recall was
0.35 with the carried state against 0.02 for the control. At epoch 2 both were at 0.08, close to
guessing: training had found a way to use the reservoir and then lost it.

Three further runs tried to prevent this. All three add an auxiliary loss that penalizes the model when
its prediction with a wiped reservoir is nearly as good as its prediction with the carried state. In the
battery runs in this section, the control is the same trained model evaluated with the reservoir reset
before every pass, and the lift is the mean score on the content tasks minus the control's mean.

| Run | Lift at epochs 0 to 3 | Control mean |
|--------------------------------------------|------------------------------------|--------------------|
| Auxiliary loss, rank-8 adapters on attention and MLP, 8192 nodes | +0.302, +0.094, +0.000, +0.000 | rises to 0.083 |
| Stronger auxiliary loss, rank-4 adapters on attention, 2048 nodes | +0.255, +0.339, +0.062, +0.135 | 0.000 throughout |
| Same, with cosine decay of the learning rate | +0.089, +0.089, +0.130, +0.292 | 0.000 throughout |

In the second run recall reached 1.00 at epoch 1 and was then lost. In the third it rose from 0.08 to
0.19, 0.35 and 1.00. Training stopped there, so we do not know whether it would have stayed at 1.00, and
we have not repeated the run with another seed. Accumulate, sequence and deferred stayed at about 0.02
to 0.12.

The control's 0.000 in the last two runs needs care, because the auxiliary loss directly trains the
model to do badly when the reservoir is wiped. The better comparison for the final recall of 1.00 is
guessing, at about 0.06. We also did not run small adapters with a decaying learning rate and no
auxiliary loss, so we cannot say whether that loss is needed.

### Which results support carried state

Three results rest on tasks that need memory and have a control that fails without it: recall on
GPT-2-small (1.00 against 0.17, in 13 of 24 repeated runs), recall on the Qwen models with a 2048-node
reservoir (0.83 to 1.00 against 0.17), and the unresolved-thread gate (F1 0.96 against 0.34). The single
battery run above adds to them. The battery's timing scores do not, because the stateless control
matches them.

### Effective dimensionality of the reservoir

A reservoir normally projects its input into a much larger space. Ours did not. The reservoir reads the
1536-dimensional hidden state at layer 14 of Qwen2.5-1.5B, and the first battery runs used 512 to 1024
nodes, which is 0.3 to 0.7 times the input. The participation ratio of the driven state levels off at
about 150 to 186, even when the number of nodes is increased 16 times. At the input scaling used, 74%
of the units saturate. Weakening the input lowers this to about 13% but does not raise the
participation ratio.

This may be one reason that content recall is limited, since telling N words apart needs more
dimensions as N grows. We have not shown that it is the cause. The 8192-node run, at 5.3 times the
input, did not recover the content tasks. A much larger reservoir would need a sparse `W_r` and more
memory than our 8 GB GPU has. The fixed matrices are cheap to enlarge, and a fixed random projection
before the trained readout would keep the number of trained parameters manageable.

### A real-time runtime

We also built a desktop application in which the reservoir updates continuously, on user input and on
idle ticks, and the user can add input without pausing the model. It runs Qwen2.5-1.5B with an untrained
readout, and a gain control fades the reservoir's influence in and out. The coherent text comes from
the base model. The application shows that the loop runs in real time. It does not show any trained
behaviour, and its interface says so.

## Safety Considerations

We follow one rule in this project: a new capability should come with a real improvement in how well
the system can be controlled or monitored. State between passes is a new capability, so we made small
measurements of what it offers for each. They use synthetic input on a CPU, not a live agent, and are
not a safety evaluation.

### Interruptibility

An agent that reads input only at the end of a turn can miss an urgent message for many passes. If it
reads every 8 passes, a stop signal waits 3.57 passes on average and 7 at most. An agent that reads on
every pass sees it immediately. That gain comes from reading more often, and any agent that reads on
every pass has it, with or without a reservoir.

The reservoir adds persistence. When a stop signal is sent once and not repeated, a monitor on the
reservoir state stays above its detection threshold for 3 passes after the signal arrives. A monitor
that sees only the current input detects it on the arrival pass and on none after that. The length of
this window depends on the reservoir settings. An agent that reads only every 8 passes can still miss
the signal, because the window is shorter than 8.

### Monitoring the reservoir state

The reservoir weights never change, so a probe trained on the reservoir state may stay valid for longer
than a probe on ordinary activations. We tested a linear probe for the number of passes since the last
trigger event. It reaches R² = 0.995 from the reservoir state and 0.16 from the current input.

Fine-tuning the adapters leaves the reservoir weights alone but changes the activations that drive it.
We imitated this by adding a fixed drift α to the input and applying the original probe:

| Drift α | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|
| Probe R² | 0.99 | 0.98 | 0.94 | 0.82 |

The probe degrades slowly under this simulated drift. The quantity it reads is a harmless clock.
Whether deception or goal drift could be read from a reservoir state is unknown, and we have not
tested it.

### Context growth

An agent that runs on idle ticks also fills its context faster. Appendix F describes an eviction policy
that keeps the cache at a fixed size while preserving the reservoir entries.

## Limitations

- **The recall task is minimal.** It uses one single-token secret from a small vocabulary. We did not
 test multi-token content, large vocabularies or long delays.
- **Training is unreliable.** On GPT-2-small, 13 of 24 runs reached 1.00 at 1500 steps, and 9 stayed at
 chance. Most other configurations were run once, so we do not know their success rates.
- **Capacity is small.** Recall is at chance by 48 words. Recurrent Memory Transformer and Memorizing
 Transformers store far more, but they train their memory, while the reservoir is fixed.
- **We cannot say which models will work.** GPT-2-medium fails at every setting we tried, and we do not
 know why. The Hermes-3B result is confounded by 4-bit weights.
- **The best battery result is one run.** Recall ended at 1.00 only with small adapters, a decaying
 learning rate and the auxiliary loss together. We have not repeated it with other seeds or trained it
 for longer. Accumulate, sequence and deferred stayed at about 0.02 to 0.12.
- **We did not test the model's ordinary abilities after training.** With a zero readout the outputs are
 unchanged, but we have not measured whether the trained readout and adapters harm other tasks.
- **The battery's timing scores do not depend on the reservoir.** The stateless control matches them.
- **The adapters may also store information.** The wiped-reservoir control shows that recall needs the
 carried state, and in the battery recall reached 1.00 with adapters of rank 4 on attention only. We have
 not measured how much information the reservoir and the adapters each hold.
- **Reproducing the main result needs our code.** KV-prefix injection runs through a custom forward
 loop, not the stock HuggingFace attention path.
- **The best input scaling is not mapped.** We measured it at ρ = 0.95 on GPT-2 activations, and the
 Qwen runs show that it changes with the model.
- **Our literature search may have missed related work.** Research on reservoirs in transformers and on
 always-on agents is moving quickly.

The next experiments we would run are a bf16 test at 3B or above, several seeds of the best battery
run, recall of multi-token and longer-lived content, and a sweep of input scaling across layers, models
and spectral radius. A base model with compressed attention, such as DeepSeek-V4-Flash, might also cope
better with the context growth caused by idle ticks, but it is too large for our hardware.

---

## Appendix

### Appendix A. Early Exploratory Results

**Earlier passes change later outputs.** We ran the same prompt on GPT-2 after different histories,
carrying the reservoir state between otherwise independent passes and using a small random readout. The
next-token logits differ by an L2 distance of about 22.

**Ranking reservoirs before training gives little signal.** We scored 8 reservoir seeds at ρ = 0.95 by
responsiveness, dimensionality and saturation on real GPT-2 activations. The scores differ by only about
0.02. The seed experiment in the Results also found that measurements taken before training do not
predict recall.

### Appendix B. The Always-Alive Runtime

We built the loop that an always-running agent would need and ran it on the untrained model. It has four
parts:

- a context buffer that the runtime owns and does not wipe between passes;
- a store for the reservoir state, which persists across passes and can be saved to disk and restored;
- a scheduler for prompted passes (new input) and unprompted passes (idle ticks with no new input);
- an output gate that decides whether to speak from the entropy of the next-token distribution.

Unit tests confirm that the state is restored correctly and that an idle tick updates the reservoir. In a
test session of five passes, some prompted and some not, the state kept changing through the idle ticks.
The model is untrained, so its text is incoherent and its choices about when to speak mean nothing yet.

### Appendix C. LoRA Fine-Tuning on GPU

Before the cross-pass experiments we checked that the training pipeline runs on the real model. On an
RTX 4070 we trained `W_out` and LoRA adapters on GPT-2 (491,520 trainable parameters) for 3 reservoir
seeds and 60 steps each. The training loss falls from about 6.3 to between 0.85 and 1.1. `W_out` starts
at zero, so training starts from the unmodified base model. Each example is a single forward pass, so
this test says nothing about state between passes.

### Appendix D. Porting to a 3B Model

The injection code was first written for GPT-2. It now finds the decoder blocks of Llama-style models
as well, and the zero-readout check passes on a small Llama. We then loaded Hermes-3-Llama-3.2-3B in 4-bit
(bitsandbytes nf4) with the reservoir at layer 14 of 28 (d_model 3072). With the readout zeroed, its
logits are identical to those of the unmodified model (`max|diff| = 0.00`), at a peak of 2.35 GB of GPU
memory. The recall results for this model are in the main text.

### Appendix E. When an Agent Should Stay Silent

The gate in the Results learns to speak while a thread is open. The behaviour we would want from a real
agent is harder, and this appendix describes the design we have in mind. None of it has been tested.

By default the agent should respond. When the reservoir state has decayed to near zero, the model is
close to the condition it was originally trained in, and its usual response is reasonable. A strongly
active reservoir is a condition the base model never saw in training, so it may be easier to attach a
new behaviour to it, such as staying silent while something is still being processed. Because the
reservoir state decays, the agent would return to its default behaviour once that activity ends.

Teaching a pretrained model when to stay silent works against strong habits. The failure to train
recall on Hermes-3B suggests that this could be difficult even when the injection is wired correctly.

### Appendix F. Context Growth Under Blank Ticks

An agent that keeps running takes passes with no user input. Each of these idle ticks still adds to the
KV cache, so the context fills faster than in a model that runs only when prompted.

We use the eviction method of StreamingLLM, which keeps a few initial tokens and a recent window and
drops the middle, and we also protect the reservoir's entries from eviction. The prefix is replaced on
each pass and does not accumulate, so protecting it has a constant cost. The policy can also rank
ordinary tokens by importance, as H2O does, instead of by recency.

In a simulation of 512 idle ticks, the unmanaged cache grows to 524 positions. With the policy it stays at
the chosen limit of 128 from about tick 116, and all 8 reservoir entries are kept on every tick. This is
a simulation of the policy only. We have not connected it to a trained model.

## Declaration of AI use

This work was produced with substantial use of a large language model coding agent (Claude,
Anthropic) under human direction: the agent implemented the reservoir-injection code and harness, ran
the experiments, generated the figures, and drafted and revised this manuscript. The relevant
disclosure is the division of labour: every quantitative result here is the output of executed code
and measured model behaviour, not text produced by the language model, and every cross-pass claim is
reported against a control without carried state. The human
author set the direction and hypotheses, reviewed the code, results, and claims, decided what to assert
and what to leave open, and is responsible for the content. The tooling, prompts, and commit history are
public in the repository, so the process is auditable end to end.

---

## References

The works the claims above rest on:

*Reservoir computing.*

- Jaeger, H. (2001). *The "echo state" approach to analysing and training recurrent neural networks.* GMD Report 148.
- Maass, W., Natschläger, T., & Markram, H. (2002). *Real-time computing without stable states (liquid state machines).* Neural Computation 14(11):2531–2560.
- Lukoševičius, M., & Jaeger, H. (2009). *Reservoir computing approaches to recurrent neural network training.* Computer Science Review.
- Köster, F., & Uchida, A. (2025). *Reservoir Computing as a Language Model.* arXiv:2507.15779.
- Shen, S., Baevski, A., Morcos, A. S., Keutzer, K., Auli, M., & Kiela, D. (2021). *Reservoir Transformers.* ACL. arXiv:2012.15045.
- Bendi-Ouis, Y., & Hinaut, X. (2025). *Echo State Transformer: Attention Over Finite Memories.* arXiv:2507.02917.
- Liu, H., & Xu, J. (2025). *Echo Flow Networks.* arXiv:2509.24122.
- Singh, P., Sharma, M., Dey, A., & Raman, B. (2025). *Frozen in Time: Parameter-Efficient Time Series Transformers via Reservoir-Induced Feature Expansion and Fixed Random Dynamics.* ECAI. arXiv:2508.18130.

*Transformer expressivity (motivation, not a result here).*

- Hahn, M. (2020). *Theoretical Limitations of Self-Attention in Neural Sequence Models.* TACL. arXiv:1906.06755.
- Merrill, W., Sabharwal, A., & Smith, N. A. (2022). *Saturated Transformers are Constant-Depth Threshold Circuits.* TACL. arXiv:2106.16213.
- Merrill, W., & Sabharwal, A. (2023). *The Parallelism Tradeoff: Limitations of Log-Precision Transformers.* TACL. arXiv:2207.00729.
- Pérez, J., Marinković, J., & Barceló, P. (2019). *On the Turing Completeness of Modern Neural Network Architectures.* ICLR. arXiv:1901.03429. (The 2021 JMLR version is titled *Attention is Turing-Complete*; both assume arbitrary precision.)
- Siegelmann, H. T., & Sontag, E. D. (1995). *On the Computational Power of Neural Nets.* Journal of Computer and System Sciences 50(1):132–150 (COLT 1992 precursor).
- Weiss, G., Goldberg, Y., & Yahav, E. (2021). *Thinking Like Transformers (RASP).* ICML. arXiv:2106.06981.

*Recurrence-augmented transformers (all carry state within a sequence via trained recurrence).*

- Dai, Z., Yang, Z., Yang, Y., Carbonell, J., Le, Q. V., & Salakhutdinov, R. (2019). *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context.* ACL. arXiv:1901.02860.
- Wu, Y., Rabe, M. N., Hutchins, D., & Szegedy, C. (2022). *Memorizing Transformers.* ICLR. arXiv:2203.08913.
- Hutchins, D., Schlag, I., Wu, Y., Dyer, E., & Neyshabur, B. (2022). *Block-Recurrent Transformers.* NeurIPS. arXiv:2203.07852.
- Bulatov, A., Kuratov, Y., & Burtsev, M. (2022). *Recurrent Memory Transformer.* NeurIPS. arXiv:2207.06881.
- Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2019). *Universal Transformers.* ICLR. arXiv:1807.03819.
- Rae, J. W., Potapenko, A., Jayakumar, S. M., & Lillicrap, T. P. (2020). *Compressive Transformers for Long-Range Sequence Modelling.* ICLR. arXiv:1911.05507.
- Peng, B., et al. (2023). *RWKV: Reinventing RNNs for the Transformer Era.* arXiv:2305.13048.
- Sun, Y., et al. (2023). *Retentive Network: A Successor to Transformer for Large Language Models.* arXiv:2307.08621.
- Gu, A., Goel, K., & Ré, C. (2022). *Efficiently Modeling Long Sequences with Structured State Spaces (S4).* ICLR. arXiv:2111.00396.
- Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752.
- Behrouz, A., Zhong, P., & Mirrokni, V. (2025). *Titans: Learning to Memorize at Test Time.* arXiv:2501.00663.

*KV-cache management / efficient attention.*

- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). *Efficient Streaming Language Models with Attention Sinks (StreamingLLM).* arXiv:2309.17453.
- Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* arXiv:2306.14048.
- DeepSeek-AI (2024). *DeepSeek-V2* (Multi-head Latent Attention). arXiv:2405.04434.

## Appendix: Figures

![Cross-pass recall on GPT-2-small. With the carried reservoir state the model recalls a secret word after the context is wiped (stateful), while a control with the state reset stays at chance. The chart shows the main run; in the repeated seed test, 13 of 24 runs reached 1.00.](docs/crosspass.png)

![Reservoir dynamics versus spectral radius on synthetic input. The echo state property (init-forgetting) holds cleanly below ρ ≈ 1 and breaks above it.](docs/sweep_synthetic.png)

![Reservoir dynamics under real transformer activations. Saturation and effective dimensionality versus spectral radius, at unit input scale.](docs/sweep_real.png)

![Input-scaling sweep on real activations. The healthy band (low saturation, high usable dimensionality) sits at input scaling ≈ 0.08–0.24.](docs/sweep_scaling.png)

![Cross-pass recall by model, best run at the best configuration tried, against a control with the state wiped. GPT-2-small uses a 512-node reservoir and the other models use 2048 nodes. Recall is above chance on GPT-2-small and both Qwen models, and at chance on GPT-2-medium and 4-bit Hermes-3B, so it does not follow model size. The bars show successful runs: GPT-2-small reached 1.00 in 13 of 24 runs of the repeated seed test, and the other of the two Qwen2.5-1.5B seeds gave 0.83 (circle).](docs/crossmodel_recall.png)

![Recall capacity at Qwen-1.5B versus the number of items carried. Recall is 1.00 at 6 words, 0.17 at 12, 0.42 at 24, and at chance by 48. Single runs.](docs/capacity_qwen15b.png)

![Battery content lift versus epoch (Qwen-1.5B, content-only, eval_n=48, chosen over eval_n=16 so the per-epoch lift resolves above the quantization floor). The lift from carried state appears at epoch 1 and is gone by epoch 2.](docs/battery_lift_eval48.png)

![Delay-memory readout. A linear readout on the reservoir state recovers delayed history that a stateless baseline cannot.](docs/h3_memory.png)

---

*Reservoir Agent · research report · report site:
<https://reservoir.topazcomputing.com>*
