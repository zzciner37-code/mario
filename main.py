# ═══════════════════════════════════════════════════════════════════════════
# 🚀 FastAPI Backend - Cloud & Local Environment Support
# ═══════════════════════════════════════════════════════════════════════════

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import numpy as np
import logging
import os
import asyncio
from typing import List, Optional, Dict
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager
import time
import shutil
from logging.handlers import RotatingFileHandler
from dotenv import load_dotenv
from huggingface_hub import snapshot_download, hf_hub_download
from gpt4all import GPT4All
import uuid

# ═══════════════════════════════════════════════════════════════════════════
# 📋 CONFIGURAÇÃO DE LOGGING
# ═══════════════════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

file_handler = RotatingFileHandler('app.log', maxBytes=10*1024*1024, backupCount=5)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

logger = logging.getLogger(__name__)
logger.addHandler(file_handler)
logger.addHandler(logging.StreamHandler())

# ═══════════════════════════════════════════════════════════════════════════
# ⚙️ CARREGAMENTO DE VARIÁVEIS DE AMBIENTE
# ═══════════════════════════════════════════════════════════════════════════

load_dotenv()

# Configurações principais
ENVIRONMENT = os.getenv("ENVIRONMENT", "local").lower()
GPT4ALL_MODEL = os.getenv("GPT4ALL_MODEL", "gpt4all-falcon-new.bin")
MODEL_PATH = os.getenv("MODEL_PATH", "./models")
HUGGINGFACE_MODEL_ID = "munish0838/Mistral-7B-OpenOrca-Q4_K_M-GGUF"
HUGGINGFACE_MODEL_FILE = "Mistral-7B-OpenOrca-Q4_K_M.gguf"

MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 50 * 1024 * 1024))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", 5))

# ═══════════════════════════════════════════════════════════════════════════
# 🤖 VARIÁVEIS GLOBAIS PARA MODELOS
# ═══════════════════════════════════════════════════════════════════════════

gpt4all_model = None
model = None

# ═══════════════════════════════════════════════════════════════════════════
# 🔧 FUNÇÕES DE GERENCIAMENTO DE MODELO
# ═══════════════════════════════════════════════════════════════════════════

def baixar_modelo_huggingface():
    """
    Baixa o modelo Mistral da Hugging Face Hub
    Salva em ./models e retorna o caminho do arquivo
    """
    try:
        logger.info(f"🌐 Iniciando download do modelo: {HUGGINGFACE_MODEL_ID}")
        logger.info(f"📁 Destino: {MODEL_PATH}")
        
        # Cria diretório se não existir
        Path(MODEL_PATH).mkdir(parents=True, exist_ok=True)
        
        # Verifica se o arquivo já existe
        model_file_path = Path(MODEL_PATH) / HUGGINGFACE_MODEL_FILE
        if model_file_path.exists():
            logger.info(f"✅ Modelo já existe em: {model_file_path}")
            return str(model_file_path)
        
        # Faz o download
        logger.info("📥 Fazendo download do arquivo (isso pode levar alguns minutos)...")
        local_dir = snapshot_download(
            repo_id=HUGGINGFACE_MODEL_ID,
            local_dir=MODEL_PATH,
            repo_type="model",
            allow_patterns=["*.gguf"],
            ignore_patterns=["*.md", "*.txt"],
            cache_dir=MODEL_PATH
        )
        
        logger.info(f"✅ Download concluído em: {local_dir}")
        
        # Encontra o arquivo .gguf
        model_files = list(Path(local_dir).glob("*.gguf"))
        if model_files:
            model_path = str(model_files[0])
            logger.info(f"✅ Arquivo do modelo encontrado: {model_path}")
            return model_path
        else:
            raise FileNotFoundError("Nenhum arquivo .gguf encontrado no download")
    
    except Exception as e:
        logger.error(f"❌ Erro ao baixar modelo: {e}")
        raise

def carregar_modelo_local():
    """
    Carrega o modelo de um caminho local definido em .env
    """
    try:
        if not os.path.exists(GPT4ALL_MODEL):
            raise FileNotFoundError(f"Modelo não encontrado em: {GPT4ALL_MODEL}")
        
        logger.info(f"📂 Carregando modelo local: {GPT4ALL_MODEL}")
        return GPT4ALL_MODEL
    
    except Exception as e:
        logger.error(f"❌ Erro ao carregar modelo local: {e}")
        raise

def obter_caminho_modelo():
    """
    Determina qual modelo usar e retorna seu caminho
    Lógica:
    - Se ENVIRONMENT == "cloud": baixa do Hugging Face
    - Se ENVIRONMENT == "local": carrega do caminho configurado
    """
    logger.info(f"🌍 Ambiente detectado: {ENVIRONMENT}")
    
    if ENVIRONMENT == "cloud":
        logger.info("☁️ Modo CLOUD - Baixando modelo do Hugging Face...")
        return baixar_modelo_huggingface()
    else:
        logger.info("🖥️ Modo LOCAL - Carregando modelo local...")
        return carregar_modelo_local()

def inicializar_gpt4all(model_path: str):
    """
    Inicializa o GPT4All com o modelo especificado
    """
    global gpt4all_model
    try:
        logger.info(f"🤖 Inicializando GPT4All com: {model_path}")
        gpt4all_model = GPT4All(model_path)
        logger.info("✅ GPT4All inicializado com sucesso")
        return True
    except Exception as e:
        logger.error(f"❌ Erro ao inicializar GPT4All: {e}")
        gpt4all_model = None
        return False

def inicializar_embeddings():
    """
    Inicializa o modelo de embeddings
    """
    global model
    try:
        logger.info("📦 Carregando modelo Sentence Transformer...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("✅ Modelo de embeddings carregado com sucesso")
        return True
    except Exception as e:
        logger.error(f"❌ Erro ao carregar modelo de embeddings: {e}")
        model = None
        return False

# ═══════════════════════════════════════════════════════════════════════════
# 📊 MÉTRICAS E MONITORAMENTO
# ═══════════════════════════════════════════════════════════════════════════

class Metrics:
    """Sistema de métricas para monitoramento em tempo real"""
    def __init__(self):
        self.uploads = 0
        self.chats = 0
        self.errors = 0
        self.total_chars_processed = 0
        self.avg_processing_time = 0
        self.processing_times = []
        self.start_time = datetime.now()
        self.gpt4all_calls = 0
        self.gpt4all_errors = 0
    
    def record_upload(self, chars: int, time_taken: float):
        self.uploads += 1
        self.total_chars_processed += chars
        self.processing_times.append(time_taken)
        self.avg_processing_time = sum(self.processing_times) / len(self.processing_times)
    
    def record_chat(self):
        self.chats += 1
    
    def record_gpt4all_call(self):
        self.gpt4all_calls += 1
    
    def record_gpt4all_error(self):
        self.gpt4all_errors += 1
    
    def record_error(self):
        self.errors += 1
    
    def get_stats(self) -> dict:
        """Retorna estatísticas atualizadas"""
        uptime = (datetime.now() - self.start_time).total_seconds()
        
        return {
            "total_uploads": self.uploads,
            "total_chats": self.chats,
            "total_errors": self.errors,
            "total_characters": self.total_chars_processed,
            "avg_processing_time": f"{self.avg_processing_time:.2f}s",
            "uptime_seconds": round(uptime, 2),
            "requests_per_minute": round((self.uploads + self.chats) / (uptime / 60) if uptime > 0 else 0, 2),
            "gpt4all_calls": self.gpt4all_calls,
            "gpt4all_errors": self.gpt4all_errors,
            "environment": ENVIRONMENT,
            "model_loaded": gpt4all_model is not None
        }

metrics = Metrics()

# ═══════════════════════════════════════════════════════════════════════════
# 🚀 INICIALIZAÇÃO COM STARTUP/SHUTDOWN EVENTS
# ═══════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia ciclo de vida da aplicação"""
    # ===== STARTUP =====
    logger.info("🚀 Iniciando aplicação - IA Document Assistant v4.0.0")
    logger.info(f"🌍 Ambiente: {ENVIRONMENT}")
    
    try:
        # Obter caminho do modelo baseado no ambiente
        model_path = obter_caminho_modelo()
        
        # Inicializar GPT4All
        if inicializar_gpt4all(model_path):
            logger.info("✅ GPT4All pronto para uso")
        else:
            logger.warning("⚠️ GPT4All não disponível")
        
        # Inicializar embeddings
        if inicializar_embeddings():
            logger.info("✅ Embeddings prontos para uso")
        else:
            logger.warning("⚠️ Embeddings não disponíveis")
        
        # Criar diretórios
        try:
            Path("./uploads").mkdir(exist_ok=True)
            Path("./temp").mkdir(exist_ok=True)
            logger.info("✅ Diretórios criados/verificados")
        except Exception as e:
            logger.error(f"❌ Erro ao criar diretórios: {e}")
            raise
        
        logger.info("✅ Aplicação iniciada com sucesso!")
    
    except Exception as e:
        logger.error(f"❌ Erro crítico durante startup: {e}")
        raise
    
    yield
    
    # ===== SHUTDOWN =====
    logger.info("🛑 Encerrando aplicação...")
    try:
        if Path("./temp").exists():
            shutil.rmtree("./temp")
            logger.info("✅ Arquivos temporários deletados")
    except Exception as e:
        logger.warning(f"⚠️ Erro ao limpar temporários: {e}")
    
    logger.info("✅ Aplicação encerrada com sucesso")

# ═══════════════════════════════════════════════════════════════════════════
# 🔧 INICIALIZAÇÃO DO FASTAPI
# ═══════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="IA Document Assistant - RAG System v4.0.0",
    description="Sistema avançado com Mistral 7B, embeddings e suporte cloud/local",
    version="4.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════
# 📁 CONFIGURAÇÃO DE DIRETÓRIOS
# ═══════════════════════════════════════════════════════════════════════════

UPLOAD_DIR = Path("./uploads")
TEMP_DIR = Path("./temp")
ALLOWED_EXTENSIONS = {'.pdf', '.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif', '.txt'}

# ═══════════════════════════════════════════════════════════════════════════
# 📋 MODELOS PYDANTIC COM VALIDAÇÃO
# ═══════════════════════════════════════════════════════════════════════════

class ChatRequest(BaseModel):
    """Modelo de requisição para o endpoint /chat"""
    texto: str = Field(..., min_length=1, max_length=2000, description="Pergunta do usuário")
    max_tokens: int = Field(512, ge=50, le=2048, description="Máximo de tokens na resposta")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Criatividade da resposta (0-2)")
    top_p: float = Field(0.9, ge=0.0, le=1.0, description="Nucleus sampling")
    
    class Config:
        json_schema_extra = {
            "example": {
                "texto": "O que é machine learning?",
                "max_tokens": 512,
                "temperature": 0.7,
                "top_p": 0.9
            }
        }

class ChatResponse(BaseModel):
    """Modelo de resposta para o endpoint /chat"""
    resposta: str
    status: str
    tempo_processamento: float
    modelo_usado: str
    tokens_usados: Optional[int] = None

class UploadResponse(BaseModel):
    """Resposta do upload de documento"""
    status: str
    filename: str
    tamanho_bytes: int
    timestamp: str

class HealthResponse(BaseModel):
    """Resposta de health check"""
    status: str
    ambiente: str
    modelo_disponivel: bool
    embeddings_disponivel: bool
    timestamp: str
    versao: str

# ═══════════════════════════════════════════════════════════════════════════
# 🛠️ FUNÇÕES UTILITÁRIAS
# ═══════════════════════════════════════════════════════════════════════════

def limpar_texto(text: str) -> str:
    """Limpa e normaliza texto"""
    text = text.strip()
    text = ' '.join(text.split())
    text = text.replace('\x00', '').replace('\ufffd', '')
    return text

def validar_arquivo(filename: str, file_size: int) -> bool:
    """Valida arquivo antes do upload"""
    if not filename:
        raise ValueError("❌ Nome do arquivo vazio")
    
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"❌ Extensão não suportada: {ext}")
    
    if file_size > MAX_FILE_SIZE:
        raise ValueError(f"❌ Arquivo muito grande (máximo: {MAX_FILE_SIZE / 1024 / 1024:.0f}MB)")
    
    return True

def gerar_embeddings(text: str) -> List[float]:
    """Gera embeddings para um texto"""
    try:
        if model is None:
            logger.warning("⚠️ Modelo de embeddings não disponível")
            return []
        
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    except Exception as e:
        logger.error(f"❌ Erro ao gerar embedding: {e}")
        return []

# ═══════════════════════════════════════════════════════════════════════════
# 🤖 FUNÇÕES DE GERAÇÃO COM GPT4ALL / MISTRAL
# ═══════════════════════════════════════════════════════════════════════════

def gerar_resposta(
    pergunta: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9
) -> tuple:
    """
    Gera resposta usando GPT4All (Mistral)
    Retorna: (resposta, sucesso)
    """
    if gpt4all_model is None:
        logger.warning("⚠️ GPT4All não disponível")
        return None, False
    
    try:
        logger.info(f"🤖 Gerando resposta para: {pergunta[:50]}...")
        
        # Montar prompt formatado
        prompt = f"""[INST] Você é um assistente de IA útil e informativo.

Pergunta do usuário: {pergunta}

Por favor, forneça uma resposta clara, concisa e útil. [/INST]"""
        
        # Gerar resposta
        resposta = gpt4all_model.generate(
            prompt,
            max_tokens=max_tokens,
            temp=temperature,
            top_p=top_p
        )
        
        metrics.record_gpt4all_call()
        logger.info("✅ Resposta gerada com sucesso")
        
        return resposta.strip(), True
    
    except Exception as e:
        metrics.record_gpt4all_error()
        logger.error(f"❌ Erro ao gerar resposta: {e}")
        return None, False

# ═══════════════════════════════════════════════════════════════════════════
# 📡 ENDPOINTS DA API - ROOT E HEALTH
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    """Root endpoint - Status da API"""
    return {
        "status": "✅ API rodando com sucesso!",
        "versao": "4.0.0",
        "ambiente": ENVIRONMENT,
        "modelo": "Mistral 7B (via Hugging Face Hub)",
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "chat": "/chat (POST)",
            "upload": "/upload (POST)",
            "health": "/health (GET)",
            "stats": "/stats (GET)",
            "docs": "/docs (GET)"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check - Verifica o status da aplicação"""
    return HealthResponse(
        status="online",
        ambiente=ENVIRONMENT,
        modelo_disponivel=gpt4all_model is not None,
        embeddings_disponivel=model is not None,
        timestamp=datetime.now().isoformat(),
        versao="4.0.0"
    )

# ═══════════════════════════════════════════════════════════════════════════
# 📡 ENDPOINTS DE UPLOAD
# ═══════════════════════════════════════════════════════════════════════════

@app.post("/upload", response_model=UploadResponse)
async def upload_documento(file: UploadFile = File(...)):
    """
    Upload de documento com validação
    
    Formatos suportados: PDF, imagens (PNG, JPG, etc), TXT
    """
    try:
        contents = await file.read()
        validar_arquivo(file.filename, len(contents))
        
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            f.write(contents)
        
        logger.info(f"📥 Arquivo salvo: {file.filename} ({len(contents) / 1024 / 1024:.2f}MB)")
        metrics.record_upload(len(contents), 0)
        
        return UploadResponse(
            status="sucesso",
            filename=file.filename,
            tamanho_bytes=len(contents),
            timestamp=datetime.now().isoformat()
        )
    
    except ValueError as e:
        metrics.record_error()
        logger.error(f"❌ Erro validação: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        metrics.record_error()
        logger.error(f"❌ Erro upload: {e}")
        raise HTTPException(status_code=500, detail=f"Erro ao processar: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════
# 📡 ENDPOINTS DE CHAT
# ═══════════════════════════════════════════════════════════════════════════

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Endpoint de chat com Mistral 7B
    
    Recebe uma pergunta e retorna resposta gerada pelo modelo
    
    Parâmetros:
    - texto: Pergunta do usuário
    - max_tokens: Máximo de tokens na resposta
    - temperature: Criatividade (0=deterministico, 2=criativo)
    - top_p: Nucleus sampling (0-1)
    """
    inicio = time.time()
    try:
        logger.info(f"💬 Chat: {req.texto[:50]}...")
        
        if gpt4all_model is None:
            raise HTTPException(
                status_code=503,
                detail="Modelo não disponível. Verifique os logs de inicialização."
            )
        
        resposta, sucesso = gerar_resposta(
            req.texto,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p
        )
        
        if not sucesso or resposta is None:
            raise HTTPException(
                status_code=500,
                detail="Erro ao gerar resposta do modelo"
            )
        
        tempo_total = time.time() - inicio
        metrics.record_chat()
        logger.info(f"✅ Resposta gerada em {tempo_total:.2f}s")
        
        return ChatResponse(
            resposta=resposta,
            status="sucesso",
            tempo_processamento=round(tempo_total, 2),
            modelo_usado="Mistral 7B (via Hugging Face Hub)",
            tokens_usados=None
        )
    
    except HTTPException:
        metrics.record_error()
        raise
    
    except Exception as e:
        metrics.record_error()
        logger.error(f"❌ Erro chat: {e}")
        raise HTTPException(status_code=500, detail=f"Erro: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════
# 📡 ENDPOINTS DE ESTATÍSTICAS
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/stats")
async def get_stats():
    """Retorna estatísticas em tempo real da aplicação"""
    return metrics.get_stats()

# ═══════════════════════════════════════════════════════════════════════════
# 🚀 EXECUÇÃO
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 Iniciando servidor Uvicorn...")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )