# Lab 3: Hybrid Search with Metadata Filtering

An advanced **Hybrid Search Engine** combining **Dense Vector Search (ChromaDB)** and **Sparse Keyword Search (BM25)** with **Metadata Filtering** using **LangChain** and **ChromaDB**.

---

## 🌟 Key Features

1. **Hybrid Retrieval Architecture**:
   - **Dense Vector Search**: Converts product queries into dense embeddings for semantic search.
   - **Sparse BM25 Keyword Search**: Performs exact keyword and term-frequency matching for model names, brands, and product codes.
   - **Reciprocal Rank Fusion (RRF)**: Fuses vector rank and keyword rank using a weighted alpha parameter ($\alpha \in [0.0, 1.0]$):
     $$RRF(d) = \frac{\alpha}{\text{rank}_{\text{vector}}(d) + 60} + \frac{1 - \alpha}{\text{rank}_{\text{keyword}}(d) + 60}$$

2. **ChromaDB Metadata Filtering**:
   - **Categorical Filter**: Filter by exact product categories (e.g. `Audio & Headphones`, `Laptops & Computers`).
   - **Brand Filter**: Filter by product brands (e.g. `Apple`, `Sony`, `Samsung`).
   - **Numeric Range Filter**: Filter by max/min price (e.g. `price <= 400`).
   - **Boolean Filter**: Filter by stock availability (`in_stock: true`).

3. **Dual Interactive Interfaces**:
   - **Web UI Dashboard (`server.py`)**: Interactive filters, alpha weight slider, category dropdowns, and hybrid rank indicators.
   - **Terminal CLI (`cli_search.py`)**: Command line search interface with metadata filter prompts.

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Automated Test Suite
```bash
python test_hybrid.py
```

### 3. Run Interactive CLI Search
```bash
python cli_search.py
```

### 4. Launch Web UI Dashboard
```bash
python server.py
```
Open **http://127.0.0.1:8001** in your browser.

---

## 📁 Project Structure

```
lab3_hybrid_search/
├── data/
│   └── products.json          # Product catalog dataset
├── static/
│   ├── index.html            # Web Dashboard
│   ├── styles.css            # Dark Theme CSS
│   └── app.js                # Frontend Search Logic
├── hybrid_engine.py          # Core BM25 + Vector + Metadata engine
├── server.py                 # FastAPI REST API server
├── cli_search.py             # Terminal CLI tool
├── test_hybrid.py            # Automated test suite
├── requirements.txt          # Dependencies
└── README.md                 # Lab 3 Documentation
```
