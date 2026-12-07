#!/bin/bash
# Run this on the Sol LOGIN node from the repo root:  bash slurm/submit.sh
# It only submits jobs; all computation happens on compute nodes:
#   1. slt-setup : Python environment + dataset download
#   2. slt-run   : all 224 configurations on 16 cores, aggregation, figures
# Job 2 starts automatically only if job 1 finishes successfully.
#
# The QoS and account are read from your Slurm associations (sacctmgr), so this works
# with a research account (public QoS) or a class account (class QoS).
# Override if needed:  QOS=class ACCOUNT=class_xxx bash slurm/submit.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p logs results/raw figures

ASSOC=$(sacctmgr -n -P show assoc user="$USER" format=account,qos 2>/dev/null || true)

pick_account() {  # first account whose QoS list contains $1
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
if [ -z "$QOS" ]; then
  echo "Could not find a usable QoS. Your Slurm associations (account|qos):"
  echo "${ASSOC:-<none returned by sacctmgr>}"
  echo "Send this output to fix the submission, or rerun as: QOS=<qos> ACCOUNT=<account> bash slurm/submit.sh"
  exit 1
fi

# lightwork is the partition RC asks us to use for building environments, but it only
# accepts the public/debug QoS; with a class QoS the setup job goes to htc instead.
if [ "$QOS" = "public" ]; then SETUP_PART=lightwork; else SETUP_PART=htc; fi
ACCT_OPT=${ACCOUNT:+-A $ACCOUNT}

echo "using QoS=$QOS account=${ACCOUNT:-default} setup-partition=$SETUP_PART run-partition=htc"
SETUP=$(sbatch --parsable -q "$QOS" -p "$SETUP_PART" $ACCT_OPT slurm/setup_env.sbatch)
RUN=$(sbatch --parsable -q "$QOS" -p htc $ACCT_OPT --dependency=afterok:"$SETUP" slurm/run_all.sbatch)
echo "submitted setup job $SETUP and run job $RUN (starts after $SETUP succeeds)"
echo "check progress:  squeue -u \$USER     logs:  ls logs/"
