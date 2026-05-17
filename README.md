# 🤖 Fact-Check & Q&A Social Media Bot

A modular, local-first AI agent designed to detect factual claims in social media posts, retrieve evidence from the web, and use RAG (Retrieval-Augmented Generation) with NLI logic models to verify the truthfulness of the claim.

## 🚀 Features
- **Claim Detection:** Distinguishes between objective factual claims and subjective personal opinions using `facebook/bart-large-mnli` and keyword heuristics.
- **Evidence Retrieval:** Automatically queries the entire internet using DuckDuckGo Web Search (`ddgs`) to fetch the top 3 relevant text snippets.
- **RAG Generation:** Uses Natural Language Inference (`cross-encoder/nli-deberta-v3-small`) to strictly compare the claim against the evidence, preventing hallucinations.
- **Explainability:** Displays confidence scores, reasoning, and source citations.
- **High Performance:** Designed to run entirely locally in under 3 seconds.

## 📁 Project Structure
- `app/main.py`: The Streamlit User Interface.
- `app/detector.py`: AI Module for classifying text as facts or opinions.
- `app/retriever.py`: Module for searching the web and extracting evidence snippets.
- `app/generator.py`: NLI Logic module for producing the final True/False/Unverifiable assessment.
- `data/sample_claims.json`: Test data for evaluation.
- `notebooks/colab_fact_check_bot.ipynb`: Standalone Colab notebook of the full pipeline.

## 🛠️ Setup Instructions
1. Clone this repository.
2. Create a virtual environment (optional but recommended).
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the application:
   ```bash
   streamlit run app/main.py
   ```

---

## 📊 Evaluation Metrics Guide (For Developers)

To evaluate this system scientifically, we track several key AI/ML metrics.

### 1. Claim Detection Metrics
When running our `app/detector.py` on a dataset of 100 social media posts:
- **Precision:** Out of all the posts our bot flagged as "Claims", how many were *actually* claims? (High precision means we don't accidentally fact-check someone's opinion).
- **Recall:** Out of all the actual claims in the dataset, how many did our bot successfully find?
- **F1-Score:** The harmonic mean of Precision and Recall. It gives us a single number to grade the overall accuracy of our detector.

### 2. Evidence Retrieval Metrics
When our `app/retriever.py` searches the web:
- **Mean Reciprocal Rank (MRR):** If DuckDuckGo returns 5 search results, is the correct website the 1st one, or the 4th one? MRR scores the retriever based on how high up the correct page ranks.
- **Recall@K:** Did the correct evidence appear in the top *K* (e.g., top 3) search snippets we fetched? 

### 3. Response Generation Metrics
How do we know our `app/generator.py` is telling the truth?
- **ROUGE/BLEU Scores:** These measure text similarity. However, they are mostly used for *summarization*, not fact-checking.
- **NLI (Natural Language Inference) Score:** This is what we used! We evaluate if the model correctly identified Entailment (True), Contradiction (False), or Neutral (Unverifiable) compared to human labels.

### 4. System Performance
- **Latency:** The time elapsed from pressing "Fact-Check This!" to the final output appearing. We optimized our pipeline to skip Vector Search, bringing our latency down to under 2.5 seconds on average.
