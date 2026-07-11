from full_pipeline import app
from save_to_supabase import save_report_results
from source_counter import compute_source_counts


def run_and_save(report_id: str, subject_name: str, lens: str):
    result = app.invoke({
        "report_id": report_id,
        "subject_name": subject_name,
        "lens": lens,
        "research_plan": [],
        "raw_research": [],
        "chunks": [],
        "insights": [],
        "bull_argument": "",
        "bear_argument": "",
        "verdict": {},
        "critique": {},
        "category_analysis": {},
        "revision_count": 0
    })
    result = compute_source_counts(result)
    save_report_results(report_id, result)


if __name__ == "__main__":
    report_id = input("Enter the report_id (from Supabase reports table): ").strip()
    subject_name = input("Enter subject name (e.g. Anthropic): ").strip()
    lens = input("Enter lens (job_seeker/general/investor): ").strip()

    run_and_save(report_id, subject_name, lens)