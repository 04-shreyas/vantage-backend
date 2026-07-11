from embedding_agent import embed_query
from rag_client import search_report_chunks
from eval_set import EVAL_QUESTIONS


def run_eval(report_id: str, match_count: int = 5):
    total = len(EVAL_QUESTIONS)
    top1_correct = 0
    precision_scores = []

    print(f"Running retrieval evaluation against report {report_id}\n")

    for case in EVAL_QUESTIONS:
        question = case["question"]
        expected_category = case["expected_category"]

        query_embedding = embed_query(question)
        chunks = search_report_chunks(report_id, query_embedding, question, match_count=match_count)

        if not chunks:
            print(f"[NO RESULTS] {question}")
            precision_scores.append(0)
            continue

        categories = [c.get("category") for c in chunks]
        top1_match = categories[0] == expected_category
        precision_at_k = sum(1 for cat in categories if cat == expected_category) / len(categories)

        precision_scores.append(precision_at_k)
        if top1_match:
            top1_correct += 1

        status = "PASS" if top1_match else "MISS"
        print(f"[{status}] {question}")
        print(f"    expected: {expected_category} | top result: {categories[0]} | precision@{match_count}: {precision_at_k:.2f}")

    avg_precision = sum(precision_scores) / total
    top1_accuracy = top1_correct / total

    print("\n=== SUMMARY ===")
    print(f"Top-1 category accuracy: {top1_correct}/{total} ({top1_accuracy:.0%})")
    print(f"Average precision@{match_count}: {avg_precision:.2f}")


if __name__ == "__main__":
    report_id = input("Enter the report_id to evaluate: ").strip()
    run_eval(report_id)