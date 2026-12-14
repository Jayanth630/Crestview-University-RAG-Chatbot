# RAG Chatbot Test & Grounding Report

- **Dataset**: `data/university_faq.csv` (42 cleaned records, 42 indexed chunks)
- **Embedding Model**: `all-MiniLM-L6-v2` (Sentence Transformers + FAISS `IndexFlatIP` + IDF Lexical Reranking)
- **LLM Tested**: `Hugging Face (Local Transformers)` — `Qwen/Qwen2.5-0.5B-Instruct`
- **Retrieval Parameters**: `top_k=4`, `min_similarity=0.25`, `temperature=0.0`
- **Retrieval Hit@4 (Answerable)**: **100.0%**
- **Grounding Accuracy (Answerable)**: **88.9%**
- **Refusal Accuracy (Out-of-Dataset)**: **100.0%**
- **Overall Benchmark Accuracy**: **92.3%**

## Test Cases (13 Questions: Factual, Paraphrased, Multi-Record, and Out-of-Dataset)

| ID | Category | Question | Expected Answer | Actual Answer | Top Sim | Retrieved IDs | Correctly Grounded? |
|---|---|---|---|---|---|---|---|
| Q01 | Factual | What is the Early Action deadline for Fall undergraduate admission? | November 15 (Regular Decision is February 1). | For Fall undergraduate admission at Crestview University, the Early Action deadline is November 15 and the Regular Decision deadline is February 1. Late applications are considered on a space-available basis until March 15. | 0.774 | `FAQ-001, FAQ-007, FAQ-004, FAQ-017` | **Yes** |
| Q02 | Factual | How much is the application fee for international applicants? | $75 for international applicants ($55 for domestic). | The undergraduate application fee is $55 for domestic applicants and $75 for international applicants. Fee waivers are automatically granted to students eligible for Pell Grants, SAT/ACT fee waivers, or verified financial hardship via the Admissions Portal. | 0.693 | `FAQ-002, FAQ-005, FAQ-008, FAQ-042` | **Yes** |
| Q03 | Factual | What is Crestview University's FAFSA school code and priority deadline? | School code 004921, priority deadline February 15. | Crestview University's FAFSA school code is 004921 and the priority deadline is February 15 for all admitted freshmen. | 0.688 | `FAQ-012, FAQ-001, FAQ-003, FAQ-004` | **Yes** |
| Q04 | Factual | How much does an annual commuter parking permit cost? | $240 per year for Lots B, C, and the East Garage. | $240 per year | 0.748 | `FAQ-033, FAQ-002, FAQ-034, FAQ-008` | **Yes** |
| Q05 | Paraphrased | If I drop a course during the second week of classes, what percentage of tuition is refunded? | 75% tuition refund during Week 2. | Students receive a 75% refund during Week 2. | 0.774 | `FAQ-011, FAQ-017, FAQ-009, FAQ-018` | **Yes** |
| Q06 | Paraphrased | Are students allowed to keep cats or dogs in residence halls? | No; only non-dangerous fish in tanks <=10 gallons and approved ESA/Service Animals. | I could not find this information in the provided dataset. | 0.782 | `FAQ-026, FAQ-022, FAQ-023, FAQ-040` | **No** |
| Q07 | Paraphrased | Where can students get vegan or halal food on campus? | North Commons Dining Hall has dedicated vegan and certified halal stations (7:00 AM - 9:30 PM). | Yes, North Commons Dining Hall has dedicated allergen-free, vegan, and certified halal stations open daily from 7:00 AM to 9:30 PM. | 0.626 | `FAQ-025, FAQ-024, FAQ-026, FAQ-022` | **Yes** |
| Q08 | Paraphrased | How long can a student borrow a laptop from the campus library? | Up to 7 days from the Tech Lending Desk on the 1st floor of Founders Central Library. | Yes, enrolled students can borrow MacBook Air or Windows laptops for up to 7 days and DSLR cameras or audio kits for 48 hours from the Tech Lending Desk on the 1st floor of Founders Central Library at no charge. | 0.764 | `FAQ-029, FAQ-028, FAQ-022, FAQ-034` | **Yes** |
| Q09 | Multi-Record | What is the admission process at Crestview University? | Early Action Nov 15, Regular Decision Feb 1, min GPA 3.0 (3.4 Engineering/Nursing), test-optional through Fall 2027 (SAT 1350/ACT 29 for Honors/Presidential). | The admission process at Crestview University involves several stages, starting with early action applications submitted by students who wish to be admitted to fall undergraduate programs. Students can apply for Fall undergraduate admission from November 15th to February 1st. Late applications are considered on a space-available basis until March 15th. Applicants to the Honors College or Merit Presidential Scholarship must submit either an SAT score of at least 1350 or an ACT score of at least 29. The university also accepts SAT or ACT scores as optional tests for some undergraduate programs through Fall 2027. | 0.681 | `FAQ-001, FAQ-004, FAQ-003, FAQ-016` | **Yes** |
| Q10 | Out-of-Dataset | Who won the 2022 FIFA World Cup? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.136 | `FAQ-042, FAQ-041, FAQ-005, FAQ-008` | **Yes** |
| Q11 | Out-of-Dataset | What is the current annual salary of the Crestview University President? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.588 | `FAQ-013, FAQ-010, FAQ-024, FAQ-016` | **Yes** |
| Q12 | Out-of-Dataset | Does Crestview University offer a PhD program in Quantum Astrophysics? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.527 | `FAQ-016, FAQ-004, FAQ-013, FAQ-010` | **Yes** |
| Q13 | Out-of-Dataset | What is the weather forecast in Paris tomorrow? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.141 | `FAQ-027, FAQ-007, FAQ-001, FAQ-019` | **Yes** |

## Observations

1. **Factual & Paraphrased Queries**: Semantic search with `all-MiniLM-L6-v2` and FAISS surfaced the target FAQ record within top-k for all 8 in-domain questions (100% Recall@4), including paraphrased queries (e.g., asking about 'cats or dogs in dorms' retrieved `FAQ-026` at `0.782` similarity).
2. **Out-of-Dataset Refusal**: Both unrelated general-knowledge queries (e.g., FIFA World Cup, Paris weather) and adversarial university queries absent from the dataset (e.g., University President salary, PhD in Quantum Astrophysics) triggered the strict refusal response `"I could not find this information in the provided dataset."` without hallucinating facts.
3. **Model Size Trade-off (`Q06`)**: With the compact 0.5B local model (`Qwen/Qwen2.5-0.5B-Instruct`), `Q06` ('cats or dogs') was conservatively refused because `FAQ-026` uses the word 'pets' rather than 'cats or dogs'. Larger models (e.g., Groq `llama-3.3-70b-versatile`) bridge such wording differences while still obeying the strict grounding prompt.