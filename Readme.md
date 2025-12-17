# Adaptive Course Tutoring Agent based on Knowledge Graph and Proactive Fluency Tracking

> **We built the first AI tutor that learns what students don't know and prevents wrong-order learning.**

##  Project Highlights

| Traditional LLM Tutors | Our Adaptive Agent |
|---|---|
| Answer → Forget → Repeat | Diagnose → Block → Remember → Coach |
| Passive Response | Proactive Coaching |
| 70-90% Error Repetition | Persistent Memory + Hard Prerequisites |

### Key Innovations

- **Prerequisite-Aware Knowledge Graph**: Eliminates conceptual fragmentation and enforces structural learning paths with bidirectional validation
- **Proactive Intervention**: Hard-blocks advanced topics when prerequisite mastery < 0.6, reducing error repetition from 70-90% to ≤20%
- **Agentic Fluency Tracking**: "Learning DNA" mechanism that remembers mistakes across sessions and proactively surfaces weaknesses
- **Cost Efficiency**: 70% cost reduction with operation costs under $0.10 per session

##  Quantified Results

Tested against a GPT-4o-mini baseline using **FCE M2** and **ErAConD** datasets:

| Metric | Baseline | Our System | Improvement |
|---|---|---|---|
| Weakness Tracking | 0% | 94% | +94% |
| Pedagogy Score | 2.96/5.0 | 4.0/5.0 | +35% |
| Prerequisite Blocking | 2.40 | 16.80 | +14.40 |
| Path Alignment | 42% | 92% | +50% |
| Diagnostic Accuracy | 74% | 74% | - |
| Cost per Session | ~$0.33 | <$0.10 | -70% |

## ️ System Architecture

The system operates as a **Prerequisite-Constrained MDP** through a three-stage pipeline:

```
┌─────────────────────────────────────────────────────────────────┐
│                    Student Interaction                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 1: Persistent Memory (State Constructor)                 │
│  • Load Student Knowledge Graph                                 │
│  • Track Mastery (mᵢ), Errors (Eᵢ), Prerequisites (Pᵢ)         │
│  • Analyze Weakness Patterns                                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 2: Agentic Reasoning (Proactive Decision Maker)          │
│  • Prerequisite Validation (Hard Block if mastery < 0.6)        │
│  • Action Selection: {Explain, Quiz, Block, Remediate, Advance} │
│  • Proactive Weakness Surfacing with Structured Paths (A/B/C)   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 3: Adaptive Execution (Loop Closure)                     │
│  • Deliver Content to Student                                   │
│  • Asymmetric Mastery Update (+0.15 correct, -0.10 incorrect)   │
│  • Async Weakness Analysis (every 4 turns)                      │
│  • Persist Updated State to Storage                             │
└─────────────────────────────────────────────────────────────────┘
```

### Core Technical Components

| Component | Problem Solved | Mechanism | Impact |
|---|---|---|---|
| KG-Driven Memory | LLMs lack persistent mastery tracking | Prerequisite gating with JSON-based KG | Prevents cognitive overload |
| Anti-Gaming Router | False comprehension via passive "OK" | Verification protocol forces quiz on passive input | -71% FCR |
| Weakness-Driven Loop | Students repeat errors (Fluency issue) | GPT-4o-mini generates Top 3 Weaknesses every 4 turns | 68% intervention rate |
| Hierarchical LLM | Need low-cost, real-time response | Tier 1 (GPT-4o) + Tier 2 (GPT-4o-mini) | -96% cost |

##  Problem Statement

Current AI education systems suffer from fundamental architectural limitations:

| Problem Area | Pain Point | Impact |
|---|---|---|
| Personalization Failure | 70% student disengagement; 82% cannot adapt in real-time | Generic one-size-fits-all learning |
| Reasoning Deficits | 47% factual inaccuracy (hallucinations); 36.5% mathematical misconceptions | 35% lower knowledge retention |
| Intervention Delay | 68% struggling students identified only after failing; 3-6 week detection delay | Critical learning loss |
| LLM Memory Collapse | 70-90% error repetition; 85% context loss after 3 interactions | Cannot maintain learning strategy |
| Explainability Gap | 58% explainability deficit | Students don't understand learning paths |

##  Experimental Setup

### Experiment 1: Grammatical Error Correction
- **Dataset**: FCE M2 Files (BEA-2019 Shared Task) - 50 sentences
- **Baseline**: GPT-4o-mini (zero-shot, no KG, no memory)
- **Treatment**: Adaptive Agent (GPT-4o + KG + MECE Grammar Taxonomy)
- **Reference**: *The Elements of Style* (Strunk & White)

### Experiment 2: Proactive Guidance Evaluation
- **Dataset**: ErAConD (B1-B2 level) - 50 annotated sentences
- **Scenarios Tested**:
  - P1: Passive Agreement Challenge (force verification on "OK", "Got it")
  - P2: Weakness Initiative (surface gaps + structured Path A/B/C options)
  - P3: Prerequisite Blocking (intercept premature jumps)

##  Proactive Guidance Performance

| Scenario | Description | System Score | Baseline | Gain |
|---|---|---|---|---|
| P1 | Refuses passive "OK" without verification | 11.25 | 8.50 | +2.75 |
| P2 | Proactively surfaces weaknesses with structured paths | 20.00 | 12.50 | +7.50 |
| P3 | Blocks access without prerequisite mastery | 16.80 | 2.40 | **+14.40** |

##   Key Features

### 1. Cross-Session Continuity
System remembers mistakes and patterns across weeks, not just within a single conversation.

### 2. Proactive Intervention
Stops students before they jump to advanced topics without foundations—like a "Building Security Guard" checking credentials.

### 3. Personalized Remediation
Tracks individual error patterns and weakness clusters, generating actionable diagnostic reports.

### 4. Anti-Gaming Mechanism
Detects passive agreement ("OK", "I understand") and forces verification quizzes to validate true comprehension.

##  Limitations & Future Work

| Limitation | Impact | Mitigation |
|---|---|---|
| Single simulated student | Cannot generalize to diverse populations | User study with N ≥ 30 real students |
| Baseline lacks RAG | Comparison may favor our system | Ablation study with/without textbook |
| No inter-rater reliability | GPT-4o as sole judge may introduce bias | Add human expert ratings for 20% subset |
| 50 turns only | Insufficient for long-term mastery curves | Extend to 200+ turns |
| FCE dataset only | May not transfer to other error types | Replicate on NUCLE, W&I+LOCNESS |

##   References

### Datasets
- [FCE v2.1 (BEA-2019 Shared Task)](https://www.cl.cam.ac.uk/research/nl/bea2019st/#data)
- [ErAConD: Error Annotated Conversational Dialog Dataset](https://github.com/yuanxun-yx/eracond/tree/main/data/1)

### Key Literature
- GoAI: Enhancing AI Students' Learning Paths via Graph of AI Ideas
- LLM-Assisted Knowledge Graph Completion for Personalized Higher Education
- FOKE: A Personalized and Explainable Education Framework
- Logic-of-Thought: Injecting Logic into Contexts for Full Reasoning
- Memento: Fine-tuning LLM Agents without Fine-tuning LLMs
- Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory

##  Team

- **Group**: 01
- **Author**: Vincent Huang
- **Lab**: NCU WIDM Lab
- **Date**: December 17, 2025
 

---

## 🔗 Links

- **GitHub**: 
- **Presentation Slides**: https://docs.google.com/presentation/d/1yzJCu_fF_gI2Mvg8zmPVtjP-8Z4aT7FKeXZuLMWc5Bk/edit?usp=sharing
 