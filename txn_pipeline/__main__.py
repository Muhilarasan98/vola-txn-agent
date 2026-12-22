"""python -m txn_pipeline --user usr_a1b2c3d4 "Am I saving money?" """
import argparse
import json

from . import TransactionRAGPipeline, load_transactions


def main() -> None:
    ap = argparse.ArgumentParser(description="Vola Finance transaction agent")
    ap.add_argument("prompt")
    ap.add_argument("--user", required=True)
    ap.add_argument("--data", default="data/assessment_transaction_data.xlsx")
    a = ap.parse_args()
    pipeline = TransactionRAGPipeline(df=load_transactions(a.data))
    print(json.dumps(pipeline.run(user_id=a.user, prompt=a.prompt), indent=2, default=str))


if __name__ == "__main__":
    main()
