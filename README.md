# HBSU BSc Data Science Competitive & Interactive Interview App

A high-difficulty, interactive, offline-first technical interview application tailored to the exact Bachelor of Science in Data Science syllabus of **Dr. Homi Bhabha State University (HBSU), Mumbai**. 

The application features advanced local NLP-based evaluation, browser-integrated speech-to-text, competitive MCQ assessments, and data-driven career projections.

---

## 🚀 Key Features

### 1. Unified Syllabus Coverage (Semesters 1-8)
The question bank covers 10 primary modules mapped directly to HBSU subjects:
*   **Module 1: Programming Foundations (C, R & Python Basics)** (Sem 1, 3, 4)
*   **Module 2: Data Structures & OOPs (Java)** (Sem 1, 2)
*   **Module 3: Database Management Systems (SQL, NoSQL, & Data Warehousing)** (Sem 2, 6)
*   **Module 4: Mathematics for Scientists (Linear Algebra, Calculus, Graph Theory)** (Sem 3)
*   **Module 5: Probability, Sampling & Statistical Computing** (Sem 2, 4, 5)
*   **Module 6: Big Data Systems & Hadoop Ecosystem (HDFS, Pig, Hive, Spark)** (Sem 3, 4)
*   **Module 7: Machine Learning & Regression Analysis** (Sem 5, 6)
*   **Module 8: Deep Learning, Neural Networks & Reinforcement Learning** (Sem 6)
*   **Module 9: Cyber Security, Networks, IoT & SCADA Security** (Sem 4, 6, 7, 8)
*   **Module 10: Image/Video Analytics, Cloud Computing & Real-Time Systems** (Sem 7, 8)

### 2. High-Tech Interviewing Modes
*   **Subjective Mode (Typing & Voice):** Answer medium-to-elite level open-ended technical questions. An embedded HTML5 Speech-to-Text widget utilizes your browser's native dictation API.
*   **Local NLP Grading Engine:** Evaluates text answers using TF-IDF N-Gram Vectorization, Cosine Similarity, Key Technical Concept checklists, and grammatical/articulation complexity checks—running 100% locally on your machine with no API keys required.
*   **MCQ Rapid Fire:** Compete in random high-difficulty sets generated from a bank of **500 industry-standard MCQs**.

### 3. Deep Analytical Dashboards
*   **Selection Probability Calculator:** Renders a skill radar chart (Plotly) detailing performance in Coding, Math, Databases, ML/DL Theory, Security, and Analytics.
*   **Industry Salary Comparison:** An interactive visualization comparing expected salary options against real-world entry-level graduate averages in India, the US, and Europe for three performance tiers (Entry-Level, Competitive, and Elite).
*   **Gap Analysis:** Pinpoints exactly what subjects/topics from the syllabus need revision if your selection probability is low.
*   **5-Year Career Growth Projection:** A Plotly 3D/2D projection comparing steady growth (staying with the hiring company) versus aggressive sector job-hopping (higher raises but higher volatility).

---

## 🛠️ Installation & Setup

1.  **Clone / Copy the directory** containing the files.
2.  **Install dependencies** using `requirements.txt`:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the Streamlit app**:
    ```bash
    streamlit run App.py
    ```
4.  **Important Note for Voice Input:** Open the app in a browser that supports the Web Speech API (Google Chrome, Microsoft Edge, or Apple Safari) and allow microphone permissions.

---

## 🧠 Grading Architecture (No API)

The evaluation of subjective answers runs entirely offline via `scikit-learn`:
*   **TF-IDF Cosine Similarity:** Computes structural mapping against reference answers using character and word N-Grams (range 1-2).
*   **Keyword Extraction Overlap:** Checks for presence of core mathematical and programming terminologies.
*   **Articulation Density:** Measures unique vocabulary density and word count to ensure answers are deep and comprehensive.
*   **Weighted Score:** Formula combines Similarity ($60\%$), Concept Checklist ($30\%$), and Articulation ($10\%$).
