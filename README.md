# Multimodal RAG AI Portfolio Assistant

## Live Demo

https://multi-modal-rag-based-ai-portfolio-chatbot-gjny348dukraazuftzt.streamlit.app/

---

## Project Overview

This project is a Multimodal Retrieval-Augmented Generation (RAG) AI Portfolio Assistant built using Python, Streamlit, and the OpenAI API.

The chatbot acts as an interactive portfolio assistant that answers recruiter questions about my projects using a structured local knowledge base instead of relying on general model knowledge.

The system retrieves the most relevant information from the knowledge base and uses that information to generate responses, helping ensure answers remain grounded in project-specific content.

---

## Project Owner

**Kshetrajna Siri Alluri**

---

## Problem Statement

Recruiters often need to understand project details quickly, but traditional resumes and GitHub repositories require manually reading documentation.

This project was developed to create an AI-powered portfolio assistant capable of answering questions about my projects, technical skills, business findings, machine learning models, and project outcomes through a conversational interface.

---

## Features

### Portfolio Question Answering

The chatbot can answer questions about projects stored in the knowledge base, including:

* Project objectives
* Business problems
* Datasets used
* Data analysis performed
* Machine learning models
* Results and findings
* Business recommendations
* Tools and technologies

### Retrieval-Augmented Generation (RAG)

The application uses a local knowledge base containing detailed project information.

The knowledge base is:

* Split into chunks
* Converted into embeddings
* Compared using vector similarity search
* Retrieved dynamically based on user questions

Only the most relevant chunks are provided to the model before generating a response.

### Image Upload Support

Users can upload PNG, JPG, and JPEG images.

The uploaded image can be sent together with text prompts to the OpenAI model for analysis.

If only an image is uploaded, the application requests a description of the image from the model.

### Quick Action Buttons

The interface includes quick-access buttons for common recruiter topics:

* Project Overview
* SQL Skills
* Business Insights
* Dashboard
* Test Questions

### Chat History

Conversation history is stored during the session, allowing users to continue asking follow-up questions.

---

## Knowledge Base Projects

The chatbot currently contains information about:

### 1. E-Commerce Sales Analytics Dashboard

* SQL-based business analysis
* KPI analysis
* Customer analysis
* Regional analysis
* Product profitability analysis
* Monthly trend analysis
* Power BI dashboard development
* Business recommendations

### 2. Multimodal RAG AI Portfolio Assistant

* Python
* Streamlit
* OpenAI API
* Vector search
* Embeddings
* Image upload support
* Local knowledge base retrieval

### 3. Supply Chain Demand Forecasting and Late Delivery Risk Prediction

* DataCo Supply Chain Dataset
* Demand forecasting
* Late delivery risk prediction
* Feature engineering
* Random Forest Regressor
* Random Forest Classifier
* Daily demand forecasting
* Business recommendations

---

## Technical Workflow

### Step 1: Knowledge Base Loading

The application loads project information from a local knowledge base file.

### Step 2: Chunking

The knowledge base is divided into smaller chunks.

### Step 3: Embedding Generation

Embeddings are generated for each chunk using OpenAI embedding models.

### Step 4: Similarity Search

User questions are converted into embeddings and compared against stored chunk embeddings using cosine similarity.

### Step 5: Context Retrieval

The most relevant chunks are retrieved and supplied as context.

### Step 6: Response Generation

The OpenAI model generates answers using the retrieved project information.

---

## Technologies Used

* Python
* Streamlit
* OpenAI API
* NumPy
* Scikit-Learn
* Python Dotenv

---

## Key Files

### app.py

Main Streamlit application.

### knowledge.txt

Contains project information used by the RAG system.

### requirements.txt

Project dependencies.

### .env

Stores the OpenAI API key locally.

---

## Challenges Encountered

During development, several issues were identified and resolved:

* Knowledge base retrieval returning incomplete project information
* Chunk retrieval tuning
* GitHub deployment setup
* Streamlit Cloud deployment configuration
* Environment variable management
* Missing dependency issues during deployment
* Knowledge base restructuring for improved retrieval quality

---

## Future Improvements

* Additional portfolio projects
* Improved retrieval ranking
* Expanded recruiter-focused questions
* Enhanced project navigation
* Improved knowledge base organization

---

## Author

**Kshetrajna Siri Alluri**

MS Computer Science

Western New England University

