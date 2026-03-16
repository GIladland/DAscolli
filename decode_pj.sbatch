#! /bin/bash
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --qos=priority
#SBATCH --clusters=htc
#SBATCH --job-name=brainai-pj
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=short
#SBATCH --output=/data/engs-pnpl/glandau/MEG2SEM/DAscolli/decode_log_%j.out
#SBATCH --error=/data/engs-pnpl/glandau/MEG2SEM/DAscolli/decode_log_%j.err

module load Anaconda3
source /apps/system/easybuild/software/Anaconda3/2025.06-1/etc/profile.d/conda.sh
conda activate /data/engs-pnpl/glandau/conda/envs/dascolli

export PYTHONPATH=/data/engs-pnpl/glandau/MEG2SEM/DAscolli:$PYTHONPATH
export DATAPATH=/data/engs-pnpl/glandau/MEG2SEM/LibriBrain/Sherlock1/derivatives/serialised
export SAVEPATH=/data/engs-pnpl/glandau/MEG2SEM/DAscolli/save

cd /data/engs-pnpl/glandau/MEG2SEM/DAscolli
SEEDS=${SEEDS:-"0 1 2 3 4"}

for SEED in $SEEDS; do
  /data/engs-pnpl/glandau/conda/envs/dascolli/bin/python -m sentence_decoding.grids.test_pj --seed "$SEED" "$@"
done
