# AEGIS Literature-Gap Matrix

This matrix maps verified prior studies (retrieved from arXiv and OpenAlex on 2026-12-08) across seven core evaluation dimensions required for AEGIS:
1. **Agentic / Multi-Step Context**
2. **Incomplete Evidence Handling**
3. **Contradictory / Conflicting Evidence**
4. **Time-Varying / Supersession Resolution**
5. **Selective Abstention & Risk-Coverage**
6. **Calibration (ECE / Conformal / Confidence)**
7. **Verifiable Evidence Provenance**

Legend: `Yes` = primary focus; `Partial` = secondary or constrained treatment; `No` = not evaluated as a primary mechanism.

| Citation (First Author, Year) | Source ID / DOI | Agentic / Multi-Step | Incomplete Evidence | Contradictory Evidence | Time-Varying / Supersession | Selective Abstention | Confidence Calibration | Evidence Provenance | Primary Gap Relative to AEGIS |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Rabanser et al., 2026 | `arXiv:2602.16666v3` | Yes | Partial | No | No | Partial | Partial | No | Conceptualizes agent reliability dimensions without an institutional contradiction/temporal benchmark. |
| Zhang et al., 2026 | `arXiv:2601.15778v1` | Yes | Partial | No | No | Partial | Yes | No | Focuses on trajectory confidence calibration; does not test conflicting/superseded document records. |
| Zhang et al., 2026 | `arXiv:2607.10738v1` | Yes | Yes | No | No | Yes | No | No | Uses RL for search-agent abstention; lacks structured provenance & temporal supersession factorial control. |
| Baan et al., 2026 | `arXiv:2605.25831v2` | Yes | Yes | Partial | No | Yes | Partial | No | Conversational clarification/abstention; does not model institutional authority & supersession chains. |
| Wen et al., 2025 | `10.1162/tacl_a_00754` | No | Yes | Partial | No | Yes | Partial | No | Survey of single-turn LLM abstention; notes lack of unified multi-evidence conflict+temporal benchmarks. |
| Tayebati et al., 2025 | `10.48550/arxiv.2502.06884` | No | Partial | No | No | Yes | Yes | No | Conformal abstention in static VQA/QA without multi-document contradiction or provenance attribution. |
| Wu, 2026 | `arXiv:2608.13926v1` | Partial | Yes | Partial | No | Yes | No | Partial | Structural abstention for numeric/factual outputs; does not evaluate 2×2 provenance×abstention interaction. |
| Su et al., 2024 (ConflictBank) | `arXiv:2408.12076v1` | No | No | Yes | Yes | No | No | No | Measures LLM conflict susceptibility in static QA; does not evaluate selective abstention or agent provenance. |
| Cattan et al., 2025 (DRAG) | `arXiv:2506.08500v2` | Partial | No | Yes | No | Partial | No | Partial | Search-augmented conflict detection; lacks formal calibration metrics (ECE/AURC) and temporal supersession. |
| Wang et al., 2024 (Astute RAG) | `arXiv:2410.07176v2` | No | Partial | Yes | No | No | No | No | Consolidates internal/external knowledge; does not abstain with calibrated risk-coverage guarantees. |
| Nie et al., 2026 (EvoTrustRAG) | `arXiv:2608.07933v1` | No | No | Yes | Yes | No | No | Partial | Handles temporal evolution vs. conflict in RAG; lacks agentic selective abstention & statistical factorial test. |
| Li et al., 2026 (AionRAG) | `10.21203/rs.3.rs-8912660/v1` | No | No | Partial | Yes | No | No | Partial | Addresses temporal drift in RAG; does not test irreconcilable conflicts requiring fail-closed abstention. |
| Wang et al., 2026 | `arXiv:2607.21625v1` | Yes | No | No | Yes | No | No | Partial | Temporal decision-making retrieval agent; omits contradictory/missing-evidence abstention evaluation. |
| Mazzocchetti, 2026 | `arXiv:2608.16891v1` | Yes | No | No | No | Partial | No | Yes | Runtime action-boundary governance & fail-closed execution; lacks empirical benchmark under degraded records. |
| Faizan & Alharthi, 2026 | `arXiv:2606.26449v1` | No | No | No | No | No | No | Yes | Provenance-native traces in generated answers; does not isolate abstention or temporal contradiction effects. |
| Hmimou et al., 2026 | `10.3390/data11040066` | Yes | No | No | No | No | No | Yes | Dataset of tool interactions and provenance links; not a controlled degraded-evidence assurance benchmark. |
| **AEGIS (Proposed Study)** | `qevora.defense` (This work) | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Controlled 2×2 factorial evaluation on synthetic institutional records with oracle-verifiable ground truth, scenario-level inference, and preregistered freeze.** |
