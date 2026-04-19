#!/usr/bin/env bash
cat <<'EOF'
# Suggested crontab — runs at 17:05 ET on weekdays
5 17 * * 1-5 cd "/Volumes/Crucial X9/projects/p3_vol_surface" && MPLBACKEND=Agg /Volumes/Crucial X9/alpha_engine/.venv/bin/python scripts/daily_spy_snapshot.py >> data/spy_snapshots/.cron.log 2>&1
# One-time setup for the repo-local cron log directory:
mkdir -p data/spy_snapshots
# To inspect logs:
tail -n 50 data/spy_snapshots/.cron.log
tail -n 50 /Volumes/Crucial\ X9/data/market_data/p3/spy/.accrual.jsonl
# To install: printf '%s\n' '5 17 * * 1-5 cd "/Volumes/Crucial X9/projects/p3_vol_surface" && MPLBACKEND=Agg /Volumes/Crucial X9/alpha_engine/.venv/bin/python scripts/daily_spy_snapshot.py >> data/spy_snapshots/.cron.log 2>&1' > /tmp/p3_daily_snapshot.cron; crontab -l > /tmp/current; cat /tmp/p3_daily_snapshot.cron >> /tmp/current; crontab /tmp/current
EOF
