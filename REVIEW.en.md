# Genesis review checklist

[简体中文](REVIEW.md) · [Contributing](CONTRIBUTING.en.md) · [Agents](AGENTS.en.md)

Use the applicable checks. Skip experiment checks for documentation-only changes. For each finding give the location, impact, reproduction and suggested fix.

## Every change

- [ ] Check the PR description or direct commit message for AI tools, known models, roles and subagents, or an explicit statement of no AI use. Request missing details before acceptance.
- [ ] Check the contributor’s declaration that they did not use Claude or Claude Code, including through APIs, editors, automated reviews or subagents. Reject violations and explain the evidence. Naming a tool or discussing the [policy](NO-CLAUDE.md) alone does not establish use.

- [ ] Verify the PR target and parent commit. Check for unrelated changes and personal files.
- [ ] Commands work at the stated version. Language links work in both directions. Preserve licenses and third-party notices.
- [ ] Inspect patches, logs and artifact lists for credentials, private material, exams and answers.
- [ ] Distinguish tests run, skips and unverified environments. CPU success alone cannot establish CUDA reproducibility.

## Models and experiments

- [ ] Split trajectory families before windowing. Audit related variants and overlapping inputs and targets. Identify translations. Distinguish overlap with earlier public fixtures from leakage across the current splits.
- [ ] Trace the last observation, action timing, prediction and scoring. Ensure interventions consume the final observation once. With history and actions fixed, changing future labels must leave autonomous predictions unchanged.
- [ ] Check paired noise, ordering shortcuts, batch isolation and state resets. Similar clips from other trajectories, future records and false predictions must not change recall.
- [ ] Match targets and cutoffs. Label teacher forcing, source oracles and analytical references separately. Report updates, target frames, throughput and resources. Equal updates do not guarantee equal compute.
- [ ] Follow locked denominators, coverage, rejection reasons and per-seed pairing. Distinguish cumulative displacement and adjacent steps. For teacher forcing also measure from the true prior position. Label metres, seconds, ratios and percentage points.
- [ ] Check bindings between commit, split, frozen files and output manifest. Suspend affected claims if controls fail, hashes differ or future information leaks. Preserve evidence and archive negative results under the original criteria.

**Decision**　State separately whether the code is ready to merge, the run is ready to start and the evidence supports the claim. Mark outstanding checks explicitly.
