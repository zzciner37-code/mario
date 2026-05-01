import requests

BASE_URL = "http://127.0.0.1:8080"

def upload_pdf(file_path):
    """Faz upload de um PDF para o backend"""
    with open(file_path, "rb") as f:
        files = {"file": (file_path, f, "application/pdf")}
        response = requests.post(f"{BASE_URL}/upload", files=files)
    return response.json()

def chat_query(texto, perfil="Estudante"):
    """Envia uma pergunta para o backend"""
    payload = {"texto": texto, "perfil": perfil}
    response = requests.post(f"{BASE_URL}/chat", json=payload)
    return response.json()

if __name__ == "__main__":
    print("=== Cliente Interativo IA ===")
    print("1) Upload de PDF")
    print("2) Entrar em modo chat")
    print("Digite 'sair' para encerrar.\n")

    while True:
        escolha = input("Escolha (1=upload, 2=chat, sair=encerrar): ").strip().lower()

        if escolha == "sair":
            print("Encerrando cliente...")
            break

        elif escolha == "1":
            pdf_file = input("Digite o nome do PDF (ex: apostila_css.pdf): ").strip()
            try:
                resultado = upload_pdf(pdf_file)
                print("📂 Upload concluído:", resultado)
            except Exception as e:
                print("❌ Erro no upload:", e)

        elif escolha == "2":
            print("\n💬 Modo chat iniciado. Digite 'voltar' para sair.\n")
            while True:
                pergunta = input("Você: ").strip()
                if pergunta.lower() == "voltar":
                    print("Saindo do modo chat...\n")
                    break
                try:
                    resposta = chat_query(pergunta)
                    print("IA:", resposta["resposta"], "\n")
                except Exception as e:
                    print("❌ Erro na consulta:", e)

        else:
            print("Opção inválida. Escolha 1, 2 ou 'sair'.")
