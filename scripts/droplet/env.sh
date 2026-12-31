# Source on the droplet before running experiments. DIR is the repository.
export DIR=${DIR:-/root/kvwitness}; cd $DIR
export PATH=/root/venv/bin:$PATH OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export USE_HUB_KERNELS=0   # otherwise Transformers tries to download optional AMD kernels at run time
