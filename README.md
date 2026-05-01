# RAG for Data Engineers

A comprehensive Retrieval-Augmented Generation (RAG) implementation using LangChain and OpenAI, designed for data engineers to integrate AI-powered search and Q&A capabilities into their applications.

## 📋 Overview

This project demonstrates various RAG implementations with different data sources:

- **Text-based RAG**: Working with custom text data
- **PDF-based RAG**: Extracting and processing PDF documents
- **Persistent Vector Storage**: Storing embeddings locally for reuse
- **Document Addition**: Adding new documents to existing vector stores
- **Local Model Support**: Running with locally deployed models via Docker

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API Key (for cloud-based implementation)
- Docker (optional, for local model runner)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/zaime-zaman/rag-for-data-engineers.git
cd rag-for-data-engineers
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## 📁 Project Structure

```
rag-for-data-engineers/
├── 1.0_RAG_With_Own_Text.ipynb       # Basic RAG with custom text
├── 2.0_RAG_PDF.ipynb                 # RAG implementation with PDF documents
├── 3.0_RAG_Local_Persist.ipynb       # Vector store persistence locally
├── 4.0_RAG_Add_Doc.ipynb             # Adding new documents to vector store
├── 5_Docker_Model_Runner.ipynb       # Using local models with Docker
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
├── .env.example                      # Environment variables template
└── Docs/                             # Sample documents (PDFs)
    ├── fabric-onelake.pdf
    └── fabric-admin.pdf
```

## 📚 Notebooks Guide

### 1.0_RAG_With_Own_Text.ipynb
Basic RAG implementation with custom text data. Learn the fundamentals:
- Document creation and preparation
- Text chunking with overlap
- Embedding generation
- Vector store creation
- Semantic search
- LLM integration

### 2.0_RAG_PDF.ipynb
Working with PDF documents:
- PDF loading and text extraction
- Custom metadata assignment
- Chunking strategy for larger documents
- Vector store creation from PDFs
- Similarity search on PDF content

### 3.0_RAG_Local_Persist.ipynb
Persistent vector storage:
- Creating persistent vector databases
- Reloading stored embeddings
- Efficient data reuse
- No re-processing required

### 4.0_RAG_Add_Doc.ipynb
Dynamic document addition:
- Loading existing vector stores
- Adding new documents incrementally
- Maintaining vector database consistency
- Building growing knowledge bases

### 5_Docker_Model_Runner.ipynb
Local model deployment:
- Using locally hosted LLMs
- Docker-based model serving
- Alternative to cloud-based APIs
- Cost-effective inference

## 🔧 Configuration

### Environment Variables

Create a `.env` file:
```
OPENAI_API_KEY=your_openai_api_key_here
```

### Vector Store Configuration

- **Default**: In-memory Chroma store
- **Persistent**: Local directory (`./Vector/`)
- **Production**: Configure for MongoDB, Postgres, or Pinecone

## 💡 Usage Examples

### Basic Text RAG
```python
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Initialize LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# Create embeddings and vector store
# ... (see 1.0_RAG_With_Own_Text.ipynb)

# Perform semantic search
results = vectorstore.similarity_search("Your query", k=3)

# Get response from LLM
response = llm.invoke(f"Query: Your query\nContext: {results}")
```

## 🎯 Key Concepts

### Embeddings
Convert text into numerical vectors for semantic similarity matching.

### Vector Store
Database storing embeddings for fast retrieval of similar documents.

### Chunking
Breaking large documents into manageable pieces while maintaining context.

### Semantic Search
Find relevant documents based on meaning, not keyword matching.

## 📊 Performance Tips

1. **Chunk Size**: Experiment with 500-2000 character chunks depending on content
2. **Overlap**: Use 50-100 character overlap to maintain context
3. **Batch Processing**: Process documents in batches for large datasets
4. **Caching**: Reuse embeddings with persistent storage
5. **Model Selection**: Use `text-embedding-3-small` for cost efficiency

## 🔐 Security Notes

- Never commit `.env` file with API keys
- Use environment variables for sensitive information
- Rotate API keys regularly
- Use minimal permission tokens in production

## 🐛 Troubleshooting

### API Key Issues
```python
import os
from dotenv import load_dotenv
load_dotenv()
print(os.environ.get('OPENAI_API_KEY') is not None)  # Should print True
```

### Vector Store Persistence
Ensure the `./Vector/` directory is writable and has sufficient disk space.

### PDF Loading Errors
Check PDF compatibility. Some encrypted PDFs may require special handling.

## 🚀 Production Deployment

1. Use managed vector databases (Pinecone, Weaviate)
2. Implement caching for frequently accessed queries
3. Add rate limiting and authentication
4. Monitor API usage and costs
5. Implement proper error handling and logging
6. Use async processing for large batches

## 📖 Resources

- [LangChain Documentation](https://python.langchain.com/)
- [OpenAI API Reference](https://platform.openai.com/docs/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [RAG Best Practices](https://python.langchain.com/docs/use_cases/question_answering/)

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📝 License

MIT License - see LICENSE file for details

## 👤 About

This project is designed for data engineers implementing RAG systems with LangChain and OpenAI.

---

**Note**: Ensure you have proper API quotas and billing set up with OpenAI before running these notebooks.
