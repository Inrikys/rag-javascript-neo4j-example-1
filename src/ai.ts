import { type Neo4jVectorStore } from "@langchain/community/vectorstores/neo4j_vector";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { RunnableSequence } from "@langchain/core/runnables";
import { ChatOpenAI } from "@langchain/openai";

type DebugLog = (...args: unknown[]) => void;
type PromptConfig = {
    role: string,
    task: string,
    instructions: string[],
    constraints: {
        format: string,
        language: string,
        tone: string,
    },
}

type params = {
    debugLog: DebugLog,
    vectorStore: Neo4jVectorStore,
    nlpModel: ChatOpenAI,
    promptConfig: PromptConfig,
    templateText: string,
    topK: number,
}

interface ChainState {
    question?: string,
    context?: string,
    topScore?: number,
    error?: string,
    answer?: string,
}


export class AI {

    private params: params;

    constructor(params: params) {
        this.params = params;
    }

    async retrieveVectorSearchResults(input: ChainState): Promise<ChainState> {

        this.params.debugLog("🔍 Searching for relevant documents in Neo4j...");
        const vectorResults = await this.params.vectorStore.similaritySearchWithScore(
            input.question!,
            this.params.topK,
        );

        if (!vectorResults || vectorResults.length === 0) {
            this.params.debugLog("❌ No relevant documents found in Neo4j.");
            return {
                ...input,
                error: "No relevant documents found in Neo4j."
            }
        }

        this.params.debugLog("🔍 Vector Search Results:", vectorResults);

        const topScore = vectorResults[0]![1];
        this.params.debugLog(`✅ Found ${vectorResults.length} relevant documents in Neo4j. Top score: ${topScore}`);

        const contexts = vectorResults
            .filter(([, score]: [{ pageContent: string }, number]) => score > 0.5)
            .map(([doc]) => doc.pageContent)
            .join("\n===\n");


        return {
            ...input,
            context: contexts,
            topScore,
        }
    }

    async generateNLPResponse(input: ChainState): Promise<ChainState> {

        if (input.error) return input
        this.params.debugLog("🤖 Generating response using NLP model...");

        const responsePrompt = ChatPromptTemplate.fromTemplate(this.params.templateText);

        const responseChain = responsePrompt
            .pipe(this.params.nlpModel)
            .pipe(new StringOutputParser());

        const rawResponse = await responseChain.invoke({
            role: this.params.promptConfig.role,
            task: this.params.promptConfig.task,
            tone: this.params.promptConfig.constraints.tone,
            language: this.params.promptConfig.constraints.language,
            format: this.params.promptConfig.constraints.format,
            question: input.question,
            context: input.context,
            instructions: this.params.promptConfig.instructions.map((instruction, index) =>
                    `Instruction ${index + 1}: ${instruction}`).join("\n"),
        });

        this.params.debugLog("🤖 Raw NLP Response:", rawResponse);

        return {
            ...input,
            answer: rawResponse,
        }
    }

    async answerQuestion(question: string){

        const chain = RunnableSequence.from([
            this.retrieveVectorSearchResults.bind(this),
            this.generateNLPResponse.bind(this),
        ]);

        const result = await chain.invoke({ question });
        this.params.debugLog("Perguntas: ");
        this.params.debugLog("❓ Question:", question);
        this.params.debugLog("✅ Answer:", result.answer);
        this.params.debugLog("🔍 Context:", result.context);
        this.params.debugLog("🏆 Top Score:", result.topScore);
        this.params.debugLog("❌ Error:", result.error);

        return result;
    }
}