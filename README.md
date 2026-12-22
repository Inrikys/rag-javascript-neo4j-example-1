# rag-javascript-neo4j-example-1
Construindo o primeiro RAG

### Objetivos
- Ler um conteúdo
- Quebrar em chunks e gerar embeddings
- Salvar no Neo4J (Vector Store)

A partir disso:
- Quando chegar uma pergunta
    - Buscar os TOP-K trechos mais relevantes
    - Montar um prompt com esse contexto
    - Chamar uma LLM para responder baseado no que foi recuperado


### Tecnologias usadas:
- OpenRouter
- Neo4J
- LangChain