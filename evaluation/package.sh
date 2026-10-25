#!/bin/bash
# Bundle the code for Hazel: hazel/upload/{psi_code.zip, job1-3.sbatch, job5-9 sbatch, job4_*.sbatch}
# Upload the whole hazel/upload folder's files to psi_hackathon/code/psi_samarth/ via OnDemand Files → Upload.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p hazel/upload
rm -f hazel/upload/psi_code.zip
zip -qr hazel/upload/psi_code.zip psi/*.py hazel/job1.py hazel/job2.py hazel/job3.py hazel/job4.py hazel/job5.py hazel/job6.py hazel/job7.py hazel/job8.py hazel/job9.py hazel/job10.py hazel/job11.py hazel/job12.py segment.py final_candidates/README.md -x '*/__pycache__/*'
cp hazel/job1.sbatch hazel/job2.sbatch hazel/job3.sbatch hazel/job5.sbatch hazel/job6.sbatch hazel/job7_*.sbatch hazel/job8_*.sbatch hazel/job9_*.sbatch hazel/job10_*.sbatch hazel/job11_*.sbatch hazel/job12.sbatch hazel/info.sbatch hazel/storage.sbatch hazel/job4_*.sbatch hazel/upload/
ls -la hazel/upload
