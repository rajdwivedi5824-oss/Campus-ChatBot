# 🎓 Campus Service Chatbot

An AI-powered, retrieval-based chatbot designed to help university students find answers to common campus-related questions quickly and easily.

The chatbot uses **Semantic Matching, TF-IDF, and Keyword Matching** to understand student queries and retrieve the most relevant answers from a predefined FAQ database.

## 🚀 Features

- **Smart Chat Interface:** Ask campus-related questions in everyday language.
- **Semantic Search:** Understands the meaning behind questions, even when different words are used.
- **Multiple Retrieval Algorithms:** Choose between Keyword Matching, TF-IDF, Semantic Matching, or Auto mode.
- **FAQ Database:** 100 predefined FAQs organized into 10 campus categories.
- **Auto Mode:** Automatically selects the best matching algorithm using a confidence-based cascade.
- **Confidence Scoring:** Prevents unreliable answers by checking similarity thresholds.
- **Conversation History:** View previous questions and responses during a session.
- **Algorithm Comparison:** Compare the performance of different retrieval methods.
- **Analytics Dashboard:** Track answered questions, unanswered queries, response times, and algorithm usage.
- **FAQ Management:** Add, edit, delete, import, and export FAQs.
- **Fallback Responses:** Avoids guessing when no sufficiently reliable match is found.

## 🧠 How It Works

1. A student enters a question.
2. The chatbot processes the text.
3. The retrieval algorithms compare the query against stored FAQ questions and paraphrases.
4. The system ranks the most relevant matches.
5. A confidence threshold determines whether the answer is reliable.
6. The matching FAQ answer is displayed, or a fallback response is returned.
7. The interaction is recorded for future analysis.

## ⚙️ Algorithms Used

The project implements three retrieval algorithms:

| Algorithm | Description |
|---|---|
| Weighted Keyword Overlap | Matches important keywords shared between the query and FAQs. |
| TF-IDF Cosine Similarity | Converts text into weighted vectors and compares their similarity. |
| Semantic Similarity | Uses sentence embeddings to understand the meaning of questions rather than relying only on exact words. |

### Auto Mode

Auto mode follows a confidence-based retrieval sequence:

`Semantic → TF-IDF → Keyword`

The first algorithm that meets its confidence threshold provides the answer.

Default thresholds:

- Semantic: 0.45
- TF-IDF: 0.25
- Keyword: 0.35

These scores represent similarity, not probabilities.

## 📊 Algorithm Performance

Evaluated using 60 paraphrased test questions against 100 FAQs with Top-k = 3.

| Algorithm | Top-1 Accuracy | Top-3 Accuracy | Mean Response Time |
|---|---:|---:|---:|
| Semantic | 96.67% | 100% | 11.129 ms |
| TF-IDF | 85% | 95% | 0.316 ms |
| Keyword | 81.67% | 91.67% | 0.088 ms |
| Auto | 96.67% | 98.33% | — |

Semantic matching achieved the highest ranking accuracy, while keyword matching provided the fastest retrieval.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11+ | Core programming language |
| Streamlit | Web interface and dashboard |
| Sentence Transformers | Semantic embedding generation |
| all-MiniLM-L6-v2 | Pre-trained sentence embedding model |
| Scikit-learn | TF-IDF and similarity calculations |
| PyTorch | Running the embedding model |
| NumPy | Vector calculations |
| Pandas | Data handling and analytics |
| Plotly | Interactive charts |
| JSON / CSV / NumPy | Data storage and logging |
| Pytest | Automated testing |

## 💻 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rajdwivedi5824-oss/Campus-ChatBot.git
```

### 2. Navigate to the Project Folder

```bash
cd Campus-ChatBot/campus-chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install streamlit scikit-learn sentence-transformers torch numpy pandas plotly pytest
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application entry point is `campus-chatbot/app.py`.

### 6. Run Tests

```bash
pytest
```

The project includes 158 automated tests.

## 📂 Campus Categories

The chatbot covers common university-related topics, including:

- Hostel and Mess
- Library
- Fee Payments
- ID Cards
- Transportation
- Examinations
- Attendance
- Scholarships
- Academic Procedures
- Administrative Procedures

## ⚠️ Limitations

- Uses predefined FAQ answers rather than generating new responses.
- Does not use a Large Language Model (LLM).
- Each question is processed independently.
- Conversation history is not used to interpret follow-up questions.
- Does not connect directly to university systems.
- Requires the semantic embedding model to be available.
- Does not use a database server or login system.

## 🎯 Project Objective

The objective of this project is to explore how Natural Language Processing, semantic similarity, and information retrieval techniques can make campus information more accessible to students.

It also provides a practical comparison of different retrieval algorithms based on accuracy, speed, and matching quality.

---

**Developed as an academic project to explore AI, NLP, and semantic search.**

GitHub Repository: https://github.com/rajdwivedi5824-oss/Campus-ChatBot


## Deployment

This project is a Streamlit application and cannot be deployed as a Vercel Python Function. Deploy it with [Streamlit Community Cloud](https://share.streamlit.io/) using `campus-chatbot/app.py` as the main file. See [DEPLOYMENT.md](DEPLOYMENT.md) for the exact steps and hosting limitations.
