"""Read-only human-review split check; no model imports or split reassignment."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from revision.audit_b2 import read_csv,isolation_proof

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--membership',required=True)
    p.add_argument('--reviews',required=True)
    args=p.parse_args()
    try:
        result=isolation_proof(read_csv(args.membership),read_csv(args.reviews))
    except ValueError as e:
        print(json.dumps({'status':'BLOCKED','reason':str(e)}));return 2
    print(json.dumps(result,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
