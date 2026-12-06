from search import search_prompt

EXIT_WORDS = {"sair", "exit", "quit"}


def main():
    ask = search_prompt()

    if not ask:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    print("Faça sua pergunta (digite 'sair' para encerrar):\n")
    while True:
        try:
            question = input("PERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in EXIT_WORDS:
            break
        try:
            print(f"RESPOSTA: {ask(question)}\n")
        except Exception as exc:
            print(f"Erro ao responder: {exc}\n")


if __name__ == "__main__":
    main()
