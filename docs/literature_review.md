# AEGIS Systematic Literature Review

This literature review synthesizes verified peer-reviewed and preprint scholarship retrieved directly via `literature-search-arxiv` and `literature-search-openalex` on **2026-12-08**. Every citation below corresponds to an exact verified record from tool output; no citations or metrics are inferred or fabricated.

---

## 1. Taxonomy of Relevant Literature Streams

The AEGIS problem space sits at the intersection of four research streams:
1. **Science of AI Agent Reliability & Evaluation**
2. **Selective Prediction, Abstention, and Agentic Confidence Calibration**
3. **Knowledge Conflicts, Contradictions, and Temporal Evidence Evolution**
4. **Evidence Provenance, Attribution, and Runtime Governance**

---

## 2. Stream A: Science of AI Agent Reliability & Benchmarking

Recent scholarship highlights that aggregate single-turn accuracy masks fragility in multi-step autonomous agents:
- **Rabanser, Kapoor, Kirgis et al. (2026)**, *"Towards a Science of AI Agent Reliability"* (`arXiv:2602.16666v3`, OpenAlex `W7130615426`, `https://arxiv.org/pdf/2602.16666v3`, DOI `10.48550/arxiv.2602.16666`), argue for decomposing agent reliability into distinct, measurable properties (consistency, robustness, predictability, and safety) rather than relying solely on task-completion accuracy.
- **Farooq, Raza, Karim et al. (2026)**, *"Evaluating and regulating agentic AI: A study of benchmarks, metrics, and regulation"* (*Information Fusion*, DOI `10.1016/j.inffus.2026.104444`, OpenAlex `W4415716303`), survey agentic benchmarks and regulatory accountability metrics.
- **Kim, Lee, Li et al. (2026)**, *"SeekerGym: A Benchmark for Reliable Information Seeking"* (`arXiv:2604.17143v1`, `https://arxiv.org/pdf/2604.17143v1`), and **Sah, Sah, Jain et al. (2026)**, *"EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability"* (`arXiv:2612.01881`, OpenAlex `W7242274710`), evaluate multi-step reliability under tool-mediated enterprise and information-seeking tasks.
- **Dokme, Avsian, & Heck (2026)**, *"SecondChance: Benchmarking Reliable Error Recovery in AI Agents"* (`arXiv:2611.31586v1`, `https://arxiv.org/pdf/2611.31586v1`), focus on whether agents detect and recover from intermediate execution/evidence errors.
- **Chatrath, Zhu, Fan et al. (2026)**, *"READY or Not: Reliable Enterprise Agent Deployment"* (`arXiv:2609.02095v1`, `https://arxiv.org/pdf/2609.02095v1`), and **Long, Simchi-Levi, Zhu et al. (2026)**, *"Reliability and Effectiveness of Autonomous AI Agents in Supply Chain Management"* (`arXiv:2605.17036v4`, `https://arxiv.org/pdf/2605.17036v4`), study operational deployment constraints under noisy institutional environments.

---

## 3. Stream B: Selective Abstention & Confidence Calibration

Abstention and selective prediction provide principled mechanisms to avoid hallucinations when evidence is insufficient:
- **Xin, Tang, Yu et al. (2021)**, *"The Art of Abstention: Selective Prediction and Error Regularization for Natural Language Processing"* (ACL 2021, DOI `10.18653/v1/2021.acl-long.84`, OpenAlex `W3173618889`), establish selective prediction baselines and risk-coverage evaluation in NLP.
- **Wen, Yao, Feng et al. (2025)**, *"Know Your Limits: A Survey of Abstention in Large Language Models"* (TACL, DOI `10.1162/tacl_a_00754`, OpenAlex `W4411934268`), provide a comprehensive taxonomy of LLM abstention triggers, evaluation metrics, and failure modes.
- **Zhang, Xiong, & Wu (2026)**, *"Agentic Confidence Calibration"* (`arXiv:2601.15778v1`, `https://arxiv.org/pdf/2601.15778v1`), examine calibration across multi-step agent trajectories rather than static single-turn predictions.
- **Zhang, Fan, Zheng et al. (2026)**, *"To Answer or to Abstain: Mitigating Search-Agent Hallucinations via Abstention-Aware Reinforcement Learning"* (`arXiv:2607.10738v1`, `https://arxiv.org/pdf/2607.10738v1`), and **Baan, Aziz, Plank et al. (2026)**, *"Clarify, Abstain or Answer? Strategising in Conversation with Belief-Augmented Generation"* (`arXiv:2605.25831v2`, `https://arxiv.org/pdf/2605.25831v2`), model the action choice among answering, clarifying, and abstaining.
- **Tayebati, Kumar, Darabi et al. (2025)**, *"Learning Conformal Abstention Policies for Adaptive Risk Management in Large Language and Vision-Language Models"* (DOI `10.48550/arxiv.2502.06884`, OpenAlex `W4407422998`), **Xu, Chen, Xie et al. (2026)**, *"Geometry-Calibrated Conformal Abstention for Language Models"* (DOI `10.48550/arxiv.2604.27914`, OpenAlex `W7159578267`), and **Dong & Shinnou (2026)**, *"Uncertainty-Aware Abstention in Large Language Models with Provable Alignment Guarantees"* (DOI `10.48550/arxiv.2607.04430`, OpenAlex `W7167631049`), formalize risk-controlled and conformal abstention.
- **Kim, Kim, Lee et al. (2024)**, *"When to Speak, When to Abstain: Contrastive Decoding with Abstention"* (`arXiv:2412.12527v3`, `https://arxiv.org/pdf/2412.12527v3`), **Zhang, Wang, Yang et al. (2026)**, *"Strong yet Controllable LLM Abstention without Learning to Abstain"* (`arXiv:2610.16318v2`, `https://arxiv.org/pdf/2610.16318v2`), and **Wu (2026)**, *"Never the Number: Structural Abstention for AI Systems Whose Answers Are Consumed as Fact"* (`arXiv:2608.13926v1`, `https://arxiv.org/pdf/2608.13926v1`), address controllable and structural abstention in high-consequence factual settings.

---

## 4. Stream C: Contradictory, Conflicting, and Time-Varying Data

Retrieval-augmented and multi-document agents frequently fail when evidence sources disagree or evolve over time:
- **Xie, Zhang, Chen et al. (2023)**, *"Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts"* (`arXiv:2305.13300v4`, `https://arxiv.org/pdf/2305.13300v4`), and **Jin, Cao, Chen et al. (2024)**, *"Tug-of-War Between Knowledge: Exploring and Resolving Knowledge Conflicts in Retrieval-Augmented Language Models"* (`arXiv:2402.14409v1`, `https://arxiv.org/pdf/2402.14409v1`), characterize parametric-vs-contextual and inter-context conflicts.
- **Su, Zhang, Qu et al. (2024)**, *"ConflictBank: A Benchmark for Evaluating the Influence of Knowledge Conflicts in LLM"* (`arXiv:2408.12076v1`, `https://arxiv.org/pdf/2408.12076v1`), introduce controlled benchmarks across conflict types (misinformation, temporal, semantic).
- **Wang, Wan, Sun et al. (2024)**, *"Astute RAG: Overcoming Imperfect Retrieval Augmentation and Knowledge Conflicts for Large Language Models"* (`arXiv:2410.07176v2`, `https://arxiv.org/pdf/2410.07176v2`), **Cattan, Jacovi, Ram et al. (2025)**, *"DRAGged into Conflicts: Detecting and Addressing Conflicting Sources in Search-Augmented LLMs"* (`arXiv:2506.08500v2`, `https://arxiv.org/pdf/2506.08500v2`), and **Chen, Bi, Zhang et al. (2025)**, *"Rethinking All Evidence: Enhancing Trustworthy Retrieval-Augmented Generation via Conflict-Driven Summarization"* (`arXiv:2507.01281v1`, `https://arxiv.org/pdf/2507.01281v1`), propose conflict-aware retrieval and evidence synthesis.
- **Ye, Chen, Zhong et al. (2026)**, *"Seeing through the Conflict: Transparent Knowledge Conflict Handling in Retrieval-Augmented Generation"* (DOI `10.48550/arxiv.2601.06842`, OpenAlex `W7123684716`), and **Wang, Li, Liu et al. (2026)**, *"ConflictRAG: Detecting and Resolving Knowledge Conflicts in Retrieval Augmented Generation"* (DOI `10.48550/arxiv.2605.17301`, OpenAlex `W7161683657`), study explicit conflict surfacing.
- **Li, Cao, Liu et al. (2026)**, *"AionRAG: Time-Correct Retrieval-Augmented Generation under Knowledge Drift"* (DOI `10.21203/rs.3.rs-8912660/v1`, OpenAlex `W7130609696`), **Nie, Li, Wu et al. (2026)**, *"EvoTrustRAG: Evolution-Aware Conflict Attribution and Evidence Handling for Reliable Retrieval-Augmented Generation"* (`arXiv:2608.07933v1`, `https://arxiv.org/pdf/2608.07933v1`), and **Wang, Shen, & Niu (2026)**, *"Trajectory-Aware Retrieval Agents for Temporal Decision-Making"* (`arXiv:2607.21625v1`, `https://arxiv.org/pdf/2607.21625v1`), distinguish benign temporal supersession (knowledge evolution) from true contradiction.

---

## 5. Stream D: Evidence Provenance & Fail-Closed Governance

Accountability in institutional verification requires machine-verifiable provenance chains:
- **Hmimou, Tabaa, Khiat et al. (2026)**, *"A Dataset Capturing Decision Processes, Tool Interactions and Provenance Links in Autonomous AI Agents"* (*Data*, DOI `10.3390/data11040066`, OpenAlex `W7151471688`), record tool interactions alongside provenance links.
- **Mazzocchetti (2026)**, *"Runtime Governance for Agentic AI: Action-Boundary Control with Trusted Provenance and Fail-Closed Execution"* (`arXiv:2608.16891v1`, DOI `10.5281/zenodo.20262303`, `https://arxiv.org/pdf/2608.16891v1`), formalize fail-closed execution boundaries tied to trusted provenance.
- **Faizan & Alharthi (2026)**, *"ProvenAI: Provenance-Native Traces of Evidence in Generated Answers"* (`arXiv:2606.26449v1`, `https://arxiv.org/pdf/2606.26449v1`), and **Yuan, Wu, & Liu (2026)**, *"PAGORAG: Provenance-Aware Graph RAG with Test-Time Adaptation for Telecommunications"* (`arXiv:2612.08561v1`, `https://arxiv.org/pdf/2612.08561v1`), embed explicit provenance traces into RAG outputs.

---

## 6. Synthesis & Positioned Scientific Contribution (Without Unverified Novelty Claims)

Prior literature robustly studies (a) LLM abstention in single-turn QA, (b) knowledge conflicts in open-domain web/wiki RAG, (c) temporal knowledge drift in general encyclopedic benchmarks, and (d) runtime governance or agent reliability in enterprise/supply-chain settings.

**What remains insufficiently tested in a single controlled factorial benchmark**:
1. **Joint stress under orthogonal institutional degradation**: Incomplete + contradictory + time-varying supersession records within the same synthetic verification domain, where temporal supersession must *resolve* apparent contradictions while unresolved equal-authority contradictions must *trigger abstention*.
2. **Factorial separation of provenance reconciliation vs. calibrated abstention**: Disentangling how much reliability gain stems from structured temporal/authority reconciliation versus calibrated selective abstention—and whether they interact synergistically (`2 × 2` factorial design).
3. **Scenario-level statistical rigor and reproducible auditability**: Treating independent synthetic scenarios as the statistical unit of inference, evaluating risk-coverage (AURC), calibration (ECE/Brier), and provenance F1 simultaneously within a frozen preregistered Inspect AI harness.

AEGIS does **not** claim novel neural architectures or unverified theoretical breakthroughs; rather, its contribution is an **open, reproducible, preregistered factorial evaluation framework and synthetic assurance benchmark** for testing reliability, provenance, calibration, and selective abstention under degraded operational records.
