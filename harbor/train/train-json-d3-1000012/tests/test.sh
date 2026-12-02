#!/bin/bash
# Harbor verifier: writes the reward (0..1) to /logs/verifier/reward.txt
mkdir -p /logs/verifier
cd /root 2>/dev/null || cd /
python3 /tests/grade.py /app /logs/verifier/reward.txt
