# Optional CUDA runtime environment helper.
# Note: `spark-engine` v0.4.0+ has zero PyTorch / LibTorch / exllamav3 dependencies and embeds
# the CUDA 13.5 RUNPATH directly; sourcing this script is only needed if CUDA lives in a custom path.
if [[ -z ${CUDA_HOME:-} ]]; then
  if [[ -d /usr/local/cuda-13.5/lib64 ]]; then
    export CUDA_HOME=/usr/local/cuda-13.5
  elif [[ -d /usr/local/cuda-13.0/lib64 ]]; then
    export CUDA_HOME=/usr/local/cuda-13.0
  else
    export CUDA_HOME=/usr/local/cuda
  fi
fi
if [[ -d "$CUDA_HOME/lib64" ]]; then
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
