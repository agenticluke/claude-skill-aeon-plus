# claude-skill-aeon-plus

![hero](assets/hero.png)

![License: MIT](https://img.shields.io/badge/license-MIT-blue) ![GitHub stars](https://img.shields.io/badge/stars-welcome-orange) ![Works with Claude Code](https://img.shields.io/badge/works%20with-Claude%20Code-blue) ![Skill version 1.0](https://img.shields.io/badge/skill-v1.0-orange)

> **Built on [K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills)** by @K-Dense-AI (31,927 stars, MIT). All credit for the original idea to them. This fork improves and repackages it; upstream license preserved in [UPSTREAM_LICENSE](UPSTREAM_LICENSE).

**A focused Claude Code skill for choosing, implementing, and evaluating Aeon time series machine learning workflows safely.**

Built for data scientists, ML engineers, researchers, and developers working with sequential data where temporal order matters.

## 🎯 Why

Time series projects invite subtle mistakes.

Random splits can leak future information. Timestamped rows can be mistaken for true sequence problems. Input shapes differ across classification, forecasting, anomaly detection, and segmentation. Older examples may also use incompatible Aeon APIs.

This skill gives Claude Code a practical workflow for selecting estimators, validating data shapes, establishing baselines, preventing leakage, and recording reproducibility details. It plugs into your existing Claude Code workflow with one Markdown file and zero runtime dependencies of its own.

## ⚡ Install

Replace `YOUR_USERNAME` with the GitHub owner, then run one command:

```bash
mkdir -p ~/.claude/skills/aeon-plus && curl -fsSL https://raw.githubusercontent.com/YOUR_USERNAME/claude-skill-aeon-plus/main/skill/SKILL.md -o ~/.claude/skills/aeon-plus/SKILL.md
```

Aeon itself requires Python 3.10 or newer. Install the package or estimator-specific extras in the project where you will run the generated code.

## 🧪 Usage

Ask Claude Code for a concrete time series workflow:

```text
Use the aeon skill to design a classifier for multivariate sensor sequences.
Check the input shape, prevent leakage between windows from the same source,
start with a baseline, and report suitable metrics for imbalanced labels.
```

Expected output:

```text
Task: time series classification
Input: (n_cases, n_channels, n_timepoints)
Split: group by source series before creating train and test sets
Baseline: a simple Aeon classifier
Evaluation: balanced accuracy and macro F1
Reproducibility: fixed random_state plus recorded Aeon and scikit-learn versions
```

Claude should also flag missing values, unequal lengths, irregular timestamps, short series, incompatible estimators, or unsafe splitting assumptions when they apply.

## 🔧 What we changed vs upstream

- The description now clarifies that temporal order must matter and explicitly includes motif/discord discovery.
- The overview removes the dated Aeon 1.4 documentation claim, adds community attribution, and strengthens warnings about pre-1.x examples.
- Usage guidance is more precise and adds a guardrail against using sequence models merely because data has timestamps.
- Installation guidance now recommends estimator-specific extras and recording installed Aeon/scikit-learn versions.
- New workflow and data-shape sections add leakage prevention, baselines, reproducibility, evaluation guidance, supported input formats, and edge-case handling.

## 📄 License

This repository is released under the [MIT License](LICENSE). The upstream license and attribution are preserved in [UPSTREAM_LICENSE](UPSTREAM_LICENSE). The packaged skill also identifies the applicable Aeon-related license metadata in its frontmatter.