# ReasonHop

## Explicit Reasoning for Multi-Hop Question Answering

ReasonHop is a collaborative research project investigating how retrieval quality, explicit reasoning, parameter-efficient fine-tuning, and graph-based evidence selection influence multi-hop question answering (MHQA).

Rather than proposing a new large language model, the study systematically compares retrieval and reasoning pipelines under controlled experimental conditions using the MuSiQue and HotpotQA benchmarks. The goal is to understand where multi-hop QA systems fail, which interventions improve performance, and how retrieval bottlenecks interact with reasoning complexity.

**Research report:** [ReasonHop_Report_Paper.pdf](./ReasonHop_Report_Paper.pdf)

### Research highlights

| Experiment | Result |
| --- | --- |
| MuSiQue: LoRA fine-tuning with gold evidence | Exact Match improved from 35.2% to 43.1% (+7.9 percentage points) |
| HotpotQA: LoRA fine-tuning with gold evidence | Exact Match improved from 45.3% to 49.2% (+3.9 percentage points) |
| HotpotQA: LoRA with BM25-retrieved evidence | Exact Match improved from 28.2% to 36.4% (+8.2 percentage points) |
| Few-shot CoT with gold evidence, Flan-T5-XXL | 53.1% EM on MuSiQue and 60.1% EM on HotpotQA |
| HotpotQA: Hybrid graph retrieval | Full Recall@2 improved from 52.1% to 64.6% on a 500-example sample |

The report provides the full experimental methodology, consolidated results, error analysis, and comparison conditions.

## Research questions

Multi-hop QA requires connecting evidence across multiple passages rather than retrieving a single passage containing the answer. A system can fail because it never retrieved the required evidence, because it could not reason over correct evidence, or because its answer did not match the evaluation protocol.

ReasonHop investigates four questions:

1. How much performance is lost when the model receives noisy or incomplete retrieved context?
2. Under what evidence conditions does chain-of-thought prompting improve answer accuracy?
3. Can parameter-efficient fine-tuning with supporting-fact supervision improve multi-hop reading comprehension?
4. Can entity-aware graph retrieval or iterative query expansion recover supporting passages missed by lexical retrieval?

## Technology stack

| Area | Technologies and methods |
| --- | --- |
| Experimentation | Python, Google Colab, GPU-based notebook workflows |
| Model framework | PyTorch, Hugging Face Transformers |
| Language models | Flan-T5-Large (780M parameters), Flan-T5-XXL (approximately 11B parameters) |
| Fine-tuning | LoRA, parameter-efficient fine-tuning (PEFT), AdamW, gradient checkpointing |
| Retrieval | BM25, retrieval-augmented generation, iterative query expansion |
| Explicit reasoning | Chain-of-thought prompting, few-shot demonstrations, knowledge-graph-based evidence retrieval |
| Entity processing | spaCy named entities and noun chunks |
| Evaluation | Exact Match, token-level F1, full and partial supporting-evidence Recall@K |

## Dataset selection

The two datasets allow us to study different forms of multi-hop reasoning under comparable evaluation protocols.

| Characteristic | MuSiQue (answerable subset) | HotpotQA (distractor setting) |
| --- | --- | --- |
| Development examples | 2,417 | 7,405 |
| Reasoning depth | 2, 3, or 4 hops | 2 hops |
| Candidate paragraphs per example | 20 | 10 |
| Supporting paragraphs | 2–4 | 2 |
| Distractor structure | Remaining paragraphs | 8 distractors |
| Additional annotations | Gold decompositions and answer aliases | Sentence-level supporting facts |
| Experimental purpose | Study compositional reasoning depth and evidence coverage | Study bridge and comparison questions |

MuSiQue contains more varied reasoning chains and a larger candidate context, making it particularly useful for studying the effect of missing bridge evidence and increasing reasoning depth. HotpotQA provides a complementary setting for evaluating two-hop reasoning and comparison questions.

The experiments use closed per-question candidate sets supplied by the benchmarks, rather than open-web retrieval.

## Experimental framework

The study compares six core pipeline configurations (B1–B6), with additional evaluation variants including iterative retrieval, different context conditions, model scales, and zero-shot versus few-shot prompting.

```mermaid
flowchart TD
    Q["Question and candidate paragraphs"] --> B1["B1: All paragraphs"]
    Q --> B2["B2: BM25 retrieval"]
    Q --> B3["B3: Oracle supporting facts"]
    Q --> B6["B6: BM25 and entity graph retrieval"]
    Q --> IT["Iterative retrieval and bridge expansion"]
    B1 --> M["Zero-shot Flan-T5 reader"]
    B2 --> M
    B3 --> M
    B1 --> C["B4: Chain-of-thought reader"]
    B3 --> C
    B3 --> L["B5: LoRA-adapted Flan-T5-Large"]
    B2 --> L
    B6 --> M
    IT --> C
    M --> E["Answer and evidence evaluation"]
    C --> E
    L --> E
```

| Pipeline | Approach |
| --- | --- |
| B1: All paragraphs | Concatenate all candidate paragraphs and generate a direct answer |
| B2: BM25 + reader | Select top-ranked paragraphs using lexical retrieval before answer generation |
| B3: Oracle evidence | Supply only annotated supporting paragraphs to isolate reader and reasoning performance |
| B4: Chain-of-thought | Prompt the model to produce intermediate reasoning before its final answer |
| B5: LoRA fine-tuning | Adapt Flan-T5-Large using answer and supporting-fact supervision |
| B6: Hybrid graph retrieval | Combine lexical relevance with entity connections between paragraphs |

Oracle context is a diagnostic experimental condition using benchmark-provided supporting passages, not a capability available to a production retriever.

## GPU experimentation and training environment

Individual experiments were conducted within a three-person research team using Google Colab and GPU-backed experimentation. The study used two model scales to balance the cost of running large-model experiments against the feasibility of controlled fine-tuning.

| Model | Role | Compute setup |
| --- | --- | --- |
| Flan-T5-XXL (approximately 11B) | Large-model zero-shot and prompting baselines | NVIDIA A100, as documented in the report |
| Flan-T5-Large (780M) | Controlled zero-shot comparisons and LoRA fine-tuning | Single NVIDIA L4 for the LoRA experimentation setup |

The L4 and Colab details reflect the project experimentation environment. The paper documents A100 usage for the XXL experiments and the fine-tuning configuration below.

## Parameter-efficient fine-tuning

### Why LoRA?

Updating every parameter of a large transformer is computationally expensive. The study instead uses low-rank adaptation (LoRA) to fine-tune a small set of adapter parameters while retaining the pretrained model as the foundation.

Using the 780M-parameter Flan-T5-Large model also allows a controlled comparison against the same model's zero-shot behavior, avoiding the confounding effect of model scale.

### Training configuration

| Parameter | Value |
| --- | --- |
| Base model | Flan-T5-Large |
| Model size | 780M parameters |
| Adaptation | LoRA |
| Rank | 16 |
| Alpha | 32 |
| Target projections | Query and value (q, v) |
| Trainable parameters | Approximately 0.17% |
| Optimizer | AdamW |
| Learning rate | 5 × 10⁻⁵ |
| Optimizer epsilon | 10⁻⁴ |
| Per-device batch size | 1 |
| Gradient accumulation steps | 16 |
| Effective batch size | 16 |
| Epochs | 3 |
| Memory optimization | Gradient checkpointing |

The model receives the question and supporting context, with a supervised target that includes both the answer and supporting paragraph titles. This encourages evidence-grounded answer generation rather than training solely on the answer string.

### Dataset-specific training strategy

**MuSiQue:** 5,000 training examples with oracle supporting paragraphs as input context.

**HotpotQA:** 5,000 original examples, each represented once with gold supporting paragraphs and once with BM25 top-5 retrieved paragraphs, producing 10,000 effective training instances. Mixed-context training exposes the model to imperfect retrieval conditions as well as clean evidence.

### Fine-tuning results

| Dataset and evidence condition | Zero-shot EM | LoRA EM | EM gain | Zero-shot F1 | LoRA F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MuSiQue, oracle | 35.2% | 43.1% | +7.9 pp | 49.1% | 53.6% |
| MuSiQue, BM25 top-5 | 4.8% | 13.3% | +8.5 pp | 9.6% | 19.4% |
| HotpotQA, oracle | 45.3% | 49.2% | +3.9 pp | 64.4% | 65.7% |
| HotpotQA, BM25 top-5 | 28.2% | 36.4% | +8.2 pp | 40.6% | 50.8% |

All comparisons in this table use Flan-T5-Large and the equivalent evidence condition within each dataset. MuSiQue scores are alias-aware. The results show that supporting-fact supervision improved answer accuracy both under oracle evidence and under imperfect retrieved evidence, including the mixed-context HotpotQA setting.

## Retrieval quality and iterative reasoning

### BM25 baseline

BM25 ranks candidate paragraphs using lexical relevance. It is an interpretable baseline that exposes how much missing evidence limits the reader.

| Dataset | Full Recall@5 | Partial Recall@5 |
| --- | ---: | ---: |
| MuSiQue | 18.2% | 53.1% |
| HotpotQA | 74.0% | 87.2% |

Full Recall@K is the fraction of questions for which all supporting paragraphs are retrieved. Partial Recall@K describes the partial evidence coverage metric reported in the study; it must not be treated as equivalent to full recall.

On MuSiQue, BM25 top-5 fails to retrieve every supporting paragraph for more than 80% of development questions. Even a strong reader cannot reliably complete a multi-hop reasoning chain if critical evidence is missing.

### Iterative retrieval with bridge-entity expansion

A multi-hop retrieval variant starts with BM25 top-3, generates an intermediate answer and bridge entity, expands the search query, and retrieves again for up to three iterations. The final answer is generated from accumulated context.

The paper reports 69.2% full recall for the iterative method on MuSiQue, but answer accuracy remains limited at 27.3% EM. Adding more context can recover missing evidence while also introducing distractors that make reasoning more difficult.

This illustrates an important retrieval design trade-off: maximizing evidence coverage is not the same as maximizing end-to-end answer accuracy.

## Chain-of-thought prompting

The CoT experiments compare zero-shot and two-demonstration few-shot prompting under oracle evidence. The demonstrations are selected from the training set.

| Dataset | Direct answer EM | Zero-shot CoT EM | Few-shot CoT EM | Few-shot CoT F1 |
| --- | ---: | ---: | ---: | ---: |
| MuSiQue | 49.1% | 51.5% | 53.1% | 66.6% |
| HotpotQA | 54.8% | 58.6% | 60.1% | 76.8% |

These results use Flan-T5-XXL and gold supporting context. They show improvements from structured reasoning when evidence quality is controlled.

The effect is not universally positive. On MuSiQue, CoT with all candidate paragraphs achieved 28.4% EM compared with 32.7% for direct answering on the same noisy context. Repeated reasoning steps can amplify irrelevant evidence rather than eliminate it.

## Hybrid entity-graph retrieval

The graph-based experiments model connections between candidate paragraphs rather than ranking each passage solely by its relevance to the original question.

The method begins by finding a lexical shortlist of likely first-hop paragraphs. Candidate evidence pairs are then scored using signals such as paragraph-title references, shared named entities and noun chunks, and question-entity overlap. Connected evidence paths help recover bridge paragraphs whose entities do not appear in the question itself.

```mermaid
flowchart LR
    Q["Question"] --> BM["BM25 first-hop shortlist"]
    BM --> PAIRS["Candidate evidence pairs"]
    ENT["Title references and shared entities"] --> PAIRS
    PAIRS --> SC["Combined relevance and connection score"]
    SC --> E["Selected supporting context"]
    E --> R["Flan-T5-XXL reader"]
```

### HotpotQA retrieval results

| Retrieval method | Full Recall@2 | Partial Recall@2 |
| --- | ---: | ---: |
| BM25 top-2 | 52.1% | 73.4% |
| Hybrid BM25 + entity graph | 64.6% | 80.1% |
| Absolute improvement | +12.5 pp | +6.7 pp |

These recall results are from the reported 500-example HotpotQA evaluation sample, not the entire development split.

The graph-based reader results also show higher answer accuracy than BM25 top-2 with the same XXL reader (46.0% EM versus 41.3% EM in the reported graph comparison). Entity connections are particularly useful on bridge-style questions, where a second-hop entity may not be directly mentioned in the original query.

## Evaluation methodology

ReasonHop evaluates retrieval and answer generation separately to help identify the origin of failures.

- **Exact Match (EM):** whether the normalized predicted answer matches an accepted reference answer.
- **Token-level F1:** token overlap between the prediction and the reference answer.
- **Full Recall@K:** whether every annotated supporting paragraph is among the retrieved passages.
- **Partial evidence recall:** the reported degree of partial supporting-evidence coverage.
- **Hop-count stratification:** performance grouped by 2-, 3-, and 4-hop MuSiQue questions.
- **Question-type stratification:** bridge versus comparison questions in HotpotQA.

MuSiQue evaluation considers the gold answer and available aliases rather than relying on a single reference string.

### Failure-mode analysis

The team examined incorrect predictions to distinguish retrieval omissions from reasoning and evaluation artifacts. Error categories included complete misses, partial answer overlap, granularity mismatches, verbosity or answer-extraction errors, and alias gaps.

For example, an answer can contain the correct concept but omit the required level of specificity. Such an answer may receive zero Exact Match despite partial semantic correctness. The team also corrected the chain-of-thought answer-extraction protocol to align the expected output format with the parser.

## Key research findings

1. **Retrieval quality is a major bottleneck.** Missing one supporting passage can prevent an entire multi-hop reasoning chain from succeeding.
2. **Explicit reasoning depends on context quality.** Chain-of-thought improves performance with clean evidence but can amplify distractor interference under noisy context.
3. **Supporting-fact supervision improves smaller-model performance.** LoRA improves Flan-T5-Large results under comparable evidence conditions without full-model fine-tuning.
4. **Connected evidence paths can recover missed bridge information.** Graph-based retrieval improves supporting-evidence coverage compared with independent lexical ranking.
5. **Evaluation design matters.** Answer formatting, aliases, and granularity influence measured Exact Match and must be separated from genuine reasoning failures.

## Team and individual contribution

ReasonHop was developed by a three-person coursework and research team at the University of Illinois Chicago.

- **Dhru Prajapati:** BM25 retrieval baselines and hybrid knowledge-graph retrieval for MuSiQue.
- **Bhavani Shankar:** LoRA fine-tuning with supporting-fact supervision across MuSiQue and HotpotQA, hop-count stratification, and iterative retrieval analysis.
- **Siddhi Dabholkar:** chain-of-thought baselines, corrected answer extraction and few-shot demonstration design, hybrid graph retrieval for HotpotQA, and error categorization.

The team jointly contributed to experimental design, interpretation of results, and the final research report.

## Scope and limitations

This project is a comparative research study, not a production-deployed QA platform. Experiments use benchmark-defined candidate sets, and oracle-evidence results are diagnostic rather than representative of unrestricted retrieval in real-world deployments.

Graph retrieval recall is reported on a 500-example sample. Model-scale, evidence-condition, and evaluation-protocol differences must be considered when interpreting the results. The study does not claim state-of-the-art benchmark performance.

## Research report and repository access

The full co-authored research report is available in this repository:

**[ReasonHop: Explicit Reasoning for Multi-Hop Question Answering (PDF)](./ReasonHop_Report_Paper.pdf)**

The experimental notebooks and source implementation are maintained in a private organizational repository. This public repository provides a research case study and the accompanying report rather than distributing the private source code.
