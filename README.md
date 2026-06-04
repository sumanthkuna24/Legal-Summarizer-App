# Legal Document Summarizer & Risk Clause Detector

An AI-powered application that helps users quickly understand lengthy legal documents by generating concise summaries and highlighting potential risk-related clauses.

## Overview

Legal documents are often lengthy and difficult to review. This project uses Natural Language Processing (NLP) and Transformer-based models to simplify document analysis by:

- Generating concise summaries of legal documents
- Identifying clauses that may indicate legal or contractual risks
- Reducing the time required for manual document review

## Features

- Upload and analyze legal documents
- Automatic document summarization
- Risk clause detection
- Simple and interactive web interface
- Fast processing using Transformer models

## Tech Stack

### Backend
- Python

### AI / NLP
- T5 Base Transformer
- Hugging Face Transformers
- PyTorch

### Frontend
- Streamlit

### Data Processing
- Pandas
- NumPy

## How It Works

1. User uploads a legal document.
2. The document text is preprocessed.
3. The T5 Transformer model generates a concise summary.
4. The system analyzes the content for potential risk-related clauses.
5. Results are displayed through a Streamlit interface.

## Project Structure

```
Legal-Summarizer-App/
│
├── app.py
├── requirements.txt
├── model/
├── data/
├── utils/
├── outputs/
└── README.md
```

## Learning Outcomes

Through this project, I explored:

- Natural Language Processing fundamentals
- Transformer-based architectures
- Text preprocessing techniques
- Model integration in real-world applications
- Building AI-powered web applications using Streamlit

## Future Improvements

- Support for PDF and DOCX uploads
- Clause categorization by risk level
- Multi-document comparison
- Legal chatbot for document queries
- API integration for enterprise workflows

## Screenshots

Add screenshots of:
- Home page
- Document upload screen
- Generated summary
- Risk clause detection output

## Author

Sumanth Kuna

GitHub: https://github.com/sumanthkuna24

LinkedIn: https://www.linkedin.com/in/sumanthkuna/
