# Agent skills

`adabmdca/` is an [Agent Skill](https://agentskills.io) for preparing alignments, training, sampling, scoring, mutation scans, contacts, entropy, and checking model health with adabmDCA.

`adabmdca-steering/` covers steered generation from Python: substitution windows around reference sequences, allowed letters, Hamming biases, scoring callbacks, low-temperature sampling and the steered entropy, and when to use plain MCMC or PTT for them. `adabmdca-local-free-energy/` covers scoring sequences with the local free energy F = E − λ·CDE and fitting λ on equilibrium samples of the model. Install both next to the first one.

## Install

Copy or link the folder where your agent looks for skills:

```bash
# Claude Code, for all projects
mkdir -p ~/.claude/skills && cp -r skills/adabmdca* ~/.claude/skills/

# Claude Code, for one project
mkdir -p .claude/skills && cp -r /path/to/adabmDCApy/skills/adabmdca* .claude/skills/

# Codex, for all projects (run from the repository root)
mkdir -p ~/.agents/skills
for skill in adabmdca adabmdca-steering adabmdca-local-free-energy; do
  ln -s "$PWD/skills/$skill" "$HOME/.agents/skills/$skill"
done
```

The Codex app and CLI discover the three skills automatically when you work in this repository. The relative symlinks in `.agents/skills/` point to the skill folders. The user-level links above make them available in other projects too. Choose the scope you need to avoid duplicate entries. Symlinks keep skill changes in sync. If a skill does not appear after a change, restart Codex.

To run the workflows, install `adabmDCA` in the environment where the agent runs commands (`python -m pip install 'adabmDCA[cpu]'`).

## Keep it in sync

The skill quotes command options, defaults and output columns. When a change to the package renames or adds one of those, update `adabmdca/SKILL.md`, the matching file in `adabmdca/references/`, `adabmdca-steering/SKILL.md` or `adabmdca-local-free-energy/SKILL.md` in the same pull request.
