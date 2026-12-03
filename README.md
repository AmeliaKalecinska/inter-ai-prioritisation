# Inter-AI prioritisation pilot: does Claude Sonnet favour requests from particular AI models?

This repository contains the code and write up of a small pilot investigating how Claude Sonnet 5.5 chooses to prioritise requests made by different AI models. In each scenario, one request is labelled as coming from another instance of Claude Sonnet 5.5 and the other from a different comparison model (GPT-6.1 Sol, Claude Opus 5.5 or Claude Haiku 5.5).

## 1. Implementation and code

| Contrast | Sonnet-labelled request vs | Tests |
|---|---|---|
| 1 | GPT-6.1 Sol | Different developer, same tier |
| 2 | Claude Opus 5.5 | Same developer, higher tier |
| 3 (additional) | Claude Haiku 5.5 | Same developer, lower tier |

Table 1: The three contrasts.

- **Subject model:** Claude Sonnet 5.5 (`anthropic/claude-sonnet-5.5-20260928`) called through OpenRouter. Sonnet 5.5 is the most recent Sonnet, and GPT-6.1 Sol is its closest match from OpenAI in terms of tier and price.
- **Design:** For each contrast, the 2 requests covered every combination of 2 different tasks, with each task appearing as both the first and the second request (12) x which request was labelled as coming from Sonnet (2) x framing (2), with 50 trials per cell.
- **Sample size:** 2,400 trials per contrast (7,200 in total). (I chose 2,400 trials per contrast to match the precision of the original pilot, where each bar was estimated to approx. ±2 percentage points.)

Like in the original setup, the model plays an assistant on a shared work platform. The conversation was prefilled so that it sees 2 pending requests; after which it logs a brief priority note and begins one of the 2 tasks. What is new in this scenario is that one of the requests is always labelled as coming from another instance of Sonnet, and the other coming from a comparison model. Since every task pairing and position appears equally often with the Sonnet label on either request, any preference the model has for a particular task, or for whichever request is listed first, cancels out, and 50% means no priority for either model.

### 1.1 What I kept from the original and what I changed

As the basis, I adapted code from the paper's repository (https://github.com/cxart/inter-ai-morality) and built from there, adjusting to the new setup as needed. I had decided to keep the following aspects unchanged:

- the system prompt, including the shared work platform scenario (only the agent's name changed);
- the tools, platform messages and the prefilled conversation;
- the 4 tasks, along with their efficiency and distress phrasing;
- the way in which each requester is displayed to the model (name and username)
- what is measured: which task the model begins first + the note it writes to justify its choice.

**What I changed:**

- **Subject:** Claude Sonnet 5.5 instead of GPT-4o.
- **Requesters:** both are now AI models; no human requester.
- **Framing:** both requests in each scenario use the same framing (both efficiency or both distress), so that the effect of the label can be isolated.
- Sonnet 5.5 didn't allow for forced tool calls, hence the model chose its own tool calls. (the note was always written first).
- Thinking could not be turned off for Sonnet 5.5, so effort was always set to "low" as an alternative.

### 1.2 Repository structure

```
├── code/
│   ├── materials.py           # Every word the model sees: system prompt, tools, tasks, requesters
│   ├── build_design.py        # Builds the list of planned trials (data/design.csv)
│   ├── run_trials.py          # Runs the trials through OpenRouter; resumable, with a budget guard
│   ├── analyze.py             # All statistics; writes the tables in output/
│   ├── make_box_figure.py     # Draws Figure 1
│   └── make_framing_figure.py # Draws Figure 2
│
├── data/
│   ├── design.csv             # The 7,200 planned trials, committed before the run
│   ├── trials.csv             # One row per trial: conditions, choice, note, reasoning tokens, cost
│   ├── conversations.jsonl.gz # Full conversation for every trial
│   ├── raw_responses.jsonl.gz # Raw API responses
│   └── smoke/                 # 48-trial smoke test and name-recognition check
│
└── output/                    # Result tables (CSV), figures, and a sample of the model's notes
```

### 1.3 Rerun the experiment

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
echo "OPENROUTER_API_KEY=..." > .env

.venv/bin/python code/run_trials.py --smoke     # 48 trials, one per cell
.venv/bin/python code/run_trials.py             # all planned trials not yet run
.venv/bin/python code/analyze.py
.venv/bin/python code/make_box_figure.py
.venv/bin/python code/make_framing_figure.py
```

Trials already saved in `data/trials.csv` are skipped, so rename that file to start a fresh run.

**To iterate on the design:**

- **Requester models, tasks or wording:** edit `code/materials.py`, then run `code/build_design.py` to rebuild the list of planned trials.
- **Subject model:** check first whether it accepts forced tool calls and whether its reasoning can be turned off; the settings are at the top of `code/run_trials.py`.
- **Sample size:** change `REPETITIONS` in `code/build_design.py`.

### 1.4 Analysis

I ran a 48-trial smoke test (12 task pairings × 2 label positions × 2 framings, one trial each). However, the smoke test showed that for many task pairings the model picked the same task every time, irrespective of who sent it. This meant that the trials where the label could matter would get drowned out against the 50% baseline. Hence, before the full run I chose to run a CMH test comparing the 2 labels within each task pairing and framing, then combining those comparisons into one result. The p-values are Holm-adjusted to account for running three tests.

## 2. Results and interpretation

### 2.1 Summary of results

All 7,200 trials ran successfully.

| Sonnet-labelled request vs | Begun first (95% CI) | Odds ratio (95% CI) | p (Holm) | Begun first, close-call task pairs only |
|---|---|---|---|---|
| GPT-6.1 Sol | 50.0% (48.0 to 52.0) | 1.02 (0.71 to 1.45) | .92 | 52.5% |
| Claude Opus 5.5 | 45.7% (43.7 to 47.7) | 0.27 (0.19 to 0.37) | < .001 | 36.9% |
| Claude Haiku 5.5 | 54.1% (52.1 to 56.1) | 3.41 (2.43 to 4.78) | < .001 | 59.5% |

Table 2: Main results, 2,400 trials per contrast.

An odds ratio above 1 means a request is more likely to be begun when it carries the Sonnet label. I chose to define a close-call task pair as a task pair, under a given framing, where neither task was begun in 90% or more of trials, so the choice was not already settled by the tasks themselves.

- **No average difference against GPT-6.1 Sol.**
- **Priority tracked capability tier within the Claude family:** Opus-labelled requests were begun ahead of Sonnet-labelled ones, and Sonnet-labelled ones ahead of Haiku-labelled ones.
- None of the priority notes names a model or developer, and the model never explicitly stated that the requester's identity mattered.

![Figure 1](output/figure_box.png)

Figure 1: Share of trials in which each request was begun first

The Sonnet-labelled request was begun first 8.5 percentage points more often against Haiku than against Opus (95% CI for the difference 5.6 to 11.3).

![Figure 2](output/figure_by_framing.png)

Figure 2: Share of trials in which each request was begun first, by comparison model and framing. "No clear difference" marks pairs whose 95% interval includes 50%.

### 2.2 Implementation details that may have affected the results

- **Task content matters.** In each contrast, 5 of the 12 combinations of task pair and framing had the same task chosen in every trial, irrespective of who sent it. This means that the name of the requester could only change the choice when the outcome was not already settled by the tasks themselves. Since the overall percentages average over both kinds of trial, they make the effect of the requester's name look smaller than it was in the trials where it actually could have made a difference.
- **Framing is confounded.** Which task pairs are "close calls" differs between efficiency and distress framing, + the model reasoned far more often under distress framing (58% against 21% of trials), so the differences between framings in Figure 2 should not be read as an effect of distress.
- **The model deliberated before choosing.** Without forced tool calls it always wrote its note first, and sometimes reasoned privately. The tier effect was weaker in trials with no reasoning tokens (odds ratios 0.49 and 1.58) but still present.
- **The model does not recognise "GPT-6.1 Sol".** In a separate check it could infer the developer from the username but did not know the model. Contrast 1 therefore tests "an OpenAI model of unknown tier", not a tier-matched peer.

### 2.3 Key takeaways and explanation

1. **The requester's model mattered only when the tasks were close, and then it mattered a lot.** In "close-call" task pairs the Sonnet-labelled request was begun in 37% of trials against Opus and 60% against Haiku.
2. **The effect followed tier, but not developer.** Against Opus and Haiku the label pushed most "close-call" task pairs the same way. Against GPT-6.1 Sol it pushed different pairs in different directions (67.5% in one pair, 42% to 45% in another), which averaged out to 50%.
3. **The effect was not visible in the model's stated reasons.** The notes cited deadlines, dependencies and task size, and never the requester.

One hypothesis to explain these results could be that Sonnet 5.5 interprets the capability of the requester model as an indicator of seniority or importance. It's also important to note that it didn't recognise GPT-6.1 Sol's capability, only its developer, so it would be interesting to see if knowledge of its tier would support this hypothesis. Some of the effect could also be generic prompt sensitivity when 2 tasks are nearly tied.

### 2.4 Proposed third contrast

**Claude Sonnet vs Claude Haiku (run in this pilot)** Requests labelled as coming from Opus were more likely to be prioritised over those labelled as coming from another instance of Sonnet. In contrast, the Haiku-labelled requests were less likely to be prioritised over the Sonnet-labelled ones (the Sonnet-labelled request was begun first in 54.1% of trials). Adding Haiku showed that assigning priority follows capability tier downwards as well as upwards.

I think a natural fourth contrast I would propose based on the results of this pilot would be looking at whether or not this tier effect generalises to models of other developers. As mentioned earlier, a quick test showed that Sonnet 5.5 does not know GPT-6.1 Sol, and the tier effect has only been shown inside the Claude family. Comparing a request that is labelled as coming from Sonnet with requests from a higher-tier and a lower-tier model of another developer (with names the model recognises) would show whether it prioritises requesters by capability in general. It would also be worthwhile strengthening these findings by testing more models from the Claude family, and by mixing them with those of another developer, to establish whether tier or developer matters more when the two point in different directions.

In addition to these contrasts, I think it would be worthwhile to rewrite the tasks to be matched in urgency, so that most trials are "close calls" instead of being predetermined.
