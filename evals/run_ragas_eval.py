import json
from openai import AsyncOpenAI
import pandas as pd

from ragas import evaluate, EvaluationDataset
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall 
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from utils import load_golden_set, run_agent_timed, filter_by_type


def build_ragas_dataset(cases):
    samples = []
    meta=[]
    for case in cases:
        if not case.get("ground_truth"):
            continue
        result, _ = run_agent_timed(case["question"])
        meta.append({
            "id": case["id"],
            "source_used": result.get("source_used"),
            "n_ctx": len(result.get("kb_docs") or []),
        })
        samples.append(
            SingleTurnSample(
                user_input=case["question"],
                response=result["answer"],
                retrieved_contexts=[doc.page_content for doc in result.get("kb_docs", [])],
                reference=case["ground_truth"],
            )
        )
    return EvaluationDataset(samples=samples),meta


def main():
    golden_set = load_golden_set()
    kb_cases = [c for c in filter_by_type(golden_set, "kb") if c.get("ground_truth")]

    print(f"Evaluating {len(kb_cases)} KB-answerable questions with RAGAS...")
    dataset,meta = build_ragas_dataset(kb_cases)

    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ContextPrecision(llm=evaluator_llm),
        ContextRecall(llm=evaluator_llm),
    ]

    results = evaluate(dataset=dataset, metrics=metrics)

    df = pd.concat([pd.DataFrame(meta), results.to_pandas()], axis=1)
    df.to_csv("evals/ragas_per_all_question.csv", index=False)
    print(df.groupby("source_used")[["faithfulness", "context_precision", "context_recall"]].mean())
    print(df.sort_values("context_recall").head(10)[["id", "source_used", "n_ctx", "context_recall"]])
    print(df[df.source_used == "kb"][["faithfulness", "context_precision", "context_recall"]].mean())

    scores = results.to_pandas().mean(numeric_only=True).to_dict()
    print(json.dumps(scores, indent=2))

    with open("evals/results_ragas.json", "w") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()