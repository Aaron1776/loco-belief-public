# Project image for loco-belief on the DGX Spark (aarch64, GB10, CUDA 13).
#
# Build (from the repo root):
#   docker build -t loco-belief:dev -f env/Dockerfile env
#
# The base is pinned by digest, not only by tag: a tag can be re-pointed to a different
# image later, a digest cannot. The digest pins NVIDIA's torch build, which pip cannot
# reinstall from the lock file (verification 0.6).
FROM nvcr.io/nvidia/pytorch:25.11-py3@sha256:417cbf33f87b5378849df37983552cd1f8bc8b62fe1ceabe004de816a55dff21

COPY constraints-spark.txt requirements-spark.txt /opt/loco/

# -c keeps torch and NVIDIA's pins fixed; -r installs our exact versions; --no-cache-dir
# keeps pip's download cache out of the image.
RUN pip install --no-cache-dir -c /opt/loco/constraints-spark.txt -r /opt/loco/requirements-spark.txt

# Hugging Face cache location inside containers; mount the host cache here (D6).
ENV HF_HOME=/hf_cache
