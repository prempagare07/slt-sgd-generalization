#!/bin/bash
# Run on the Sol LOGIN node from the repo root:  bash slurm/submit_cert.sh
# Submits only the certificate run (the environment and data already exist from the first run).
set -e
cd "$(dirname "$0")/.."
mkdir -p logs results/raw_v2
ASSOC=$(sacctmgr -n -P show assoc user="$USER" format=account,qos 2>/dev/null || true)
pick_account() {
  echo "$ASSOC" | while IFS='|' read -r acct qos; do
    case ",$qos," in *",$1,"*) echo "$acct"; break ;; esac
  done
}
if [ -z "$QOS" ]; then
  for q in public class; do
    acct=$(pick_account "$q")
    if [ -n "$acct" ]; then QOS=$q; ACCOUNT=${ACCOUNT:-$acct}; break; fi
  done
fi
[ -z "$QOS" ] && { echo "No usable QoS found; rerun as QOS=<qos> ACCOUNT=<account> bash slurm/submit_cert.sh"; exit 1; }
ACCT_OPT=${ACCOUNT:+-A $ACCOUNT}
JOB=$(sbatch --parsable -q "$QOS" -p htc $ACCT_OPT slurm/run_cert.sbatch)
echo "using QoS=$QOS account=${ACCOUNT:-default}; submitted job $JOB"
echo "check progress:  squeue -u \$USER     log:  logs/slt-cert_$JOB.out"
