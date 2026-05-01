# 🤖 IA Document Assistant - RAG System v3.0.0 GPT4All

Sistema avançado de **Retrieval Augmented Generation (RAG)** com processamento de documentos PDF/OCR, embeddings semânticos e geração de respostas usando **GPT4All** rodando localmente em CPU **SEM necessidade de chave OpenAI**.

## ✨ Características Principais

- ✅ **GPT4All Local**: Roda modelo Falcon em CPU (sem necessidade de API key)
- ✅ **RAG Avançado**: Busca semântica com embeddings
- ✅ **OCR Multi-idioma**: Português, Inglês, Espanhol
- ✅ **PDF + Imagens**: Suporte completo para múltiplos formatos
- ✅ **Firestore**: Persistência de documentos e embeddings (opcional)
- ✅ **APIs Externas**: Wikipedia e integrações customizáveis
- ✅ **Chat Simples**: Endpoint direto para GPT4All
- ✅ **Chat com RAG**: Endpoint completo com busca de documentos
- ✅ **Métricas em Tempo Real**: Dashboard de performance
- ✅ **Hospedagem Gratuita**: Pronto para Hugging Face Spaces

## 🚀 Início Rápido

### 1. Clone e Configure

```bash
git clone seu-repo
cd seu-repo
pip install -r requirements.txt
```

### 2. Configure Variáveis de Ambiente (Opcional)

```bash
# .env (opcional - Firebase é opcional)
FIREBASE_CREDS=firebase.json
GPT4ALL_MODEL=gpt4all-falcon-new.bin
USE_GPU=false
```

### 3. Execute

```bash
python main.py
```

A API estará disponível em: **http://localhost:8000**

### 4. Acesse a Documentação

- 📚 Swagger: http://localhost:8000/docs
- 📖 ReDoc: http://localhost:8000/redoc

## 📡 Endpoints da API

### 🏥 Health Check
```bash
GET /health
```

### 💬 Chat Simples (SEM Documentos)
```bash
POST /chat-simples
Content-Type: application/json

{
  "prompt": "O que é machine learning?"
}
```

### 💬 Chat com RAG (COM Documentos)
```bash
POST /chat
Content-Type: application/json

{
  "texto": "O que é machine learning?",
  "perfil": "estudante",
  "top_k": 5,
  "usar_gpt4all": true,
  "usar_fallback_externo": true
}
```

### 📥 Upload de Documento
```bash
POST /upload
Content-Type: multipart/form-data
File: documento.pdf
```

### 📋 Listar Documentos
```bash
GET /documentos
```

### 🗑️ Deletar Documento
```bash
DELETE /documentos/{doc_id}
```

### 📊 Estatísticas
```bash
GET /stats
```

## 🎯 Casos de Uso

- **Educação**: Assistente de estudo com documentos pessoais
- **Profissional**: Busca em base de conhecimento da empresa
- **Pesquisa**: Análise de múltiplos documentos
- **Suporte**: FAQ automatizado com context local
- **Chatbot**: Bot inteligente sem dependência de APIs externas

## 🌐 Deploy no Hugging Face Spaces

### 1. Crie um novo Space
- Vá para [huggingface.co/spaces](https://huggingface.co/spaces)
- Clique em "Create new Space"
- Selecione "Docker" como runtime

### 2. Crie `Dockerfile`

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 3. Configure `.dockerignore`

```
__pycache__
*.pyc
.env
.git
.gitignore
app.log
uploads/
temp/
```

### 4. Faça Upload

- Push seu código para o Space
- A compilação pode levar alguns minutos (primeira vez carrega modelo)
- A API estará live em: `https://seu-username-seu-space.hf.space`

## 💻 Integração com Aplicações

### Python
```python
import requests

response = requests.post(
    "http://localhost:8000/chat-simples",
    json={"prompt": "O que é IA?"}
)
print(response.json()["resposta"])
```

### JavaScript/Node.js
```javascript
const response = await fetch('http://localhost:8000/chat-simples', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    prompt: 'O que é IA?'
  })
});
const data = await response.json();
console.log(data.resposta);
```

### cURL
```bash
curl -X POST http://localhost:8000/chat-simples \
  -H "Content-Type: application/json" \
  -d '{"prompt": "O que é IA?"}'
```

## 📊 Monitoramento

### Logs em Tempo Real

```bash
tail -f app.log
```

### Métricas

```bash
curl http://localhost:8000/stats
```

## 🔧 Stack Tecnológico

- **Backend**: FastAPI + Uvicorn
- **IA Local**: GPT4All (Falcon)
- **Embeddings**: Sentence Transformers
- **OCR**: EasyOCR + Tesseract
- **PDF**: PyPDF2 + pdf2image
- **Banco**: Firebase Firestore (opcional)
- **Async**: AsyncIO + aiohttp

## 📝 Licença

MIT

## 🤝 Contribuições

Contribuições são bem-vindas! Abra uma issue ou PR.

## 📞 Suporte

- 📧 Documentação Interativa: `/docs`
- 🔗 OpenAPI: `/openapi.json`
- 💬 Issues: GitHub Issues

---

**Desenvolvido com ❤️ | v3.0.0 | GPT4All em CPU | Sem dependência de APIs externas para IA**