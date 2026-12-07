FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MUJOCO_GL=egl \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git libegl1 libgl1 libglfw3 libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-gpu.txt .
RUN python -m pip install --no-cache-dir -r requirements-gpu.txt && python -m pip check

RUN git init --quiet .course \
    && GIT_TERMINAL_PROMPT=0 git -C .course -c credential.helper= fetch --depth=1 \
        https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git 70ea0fe0e039846126bd0f87f38738b710a0d515 \
    && git -C .course checkout --detach FETCH_HEAD \
    && test "$(git -C .course rev-parse HEAD)" = "70ea0fe0e039846126bd0f87f38738b710a0d515"

# PandaPickCube reads meshes from this directory inside the playground package.
RUN assets="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/mujoco_playground/external_deps/mujoco_menagerie" \
    && mkdir -p "$(dirname "$assets")" \
    && git clone --quiet --filter=blob:none --depth=1 --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git "$assets" \
    && git -C "$assets" sparse-checkout set franka_emika_panda \
    && git -C "$assets" fetch --filter=blob:none --depth=1 origin 1b86ece576591213e2b666ebf59508454200ca97 \
    && git -C "$assets" checkout --detach FETCH_HEAD \
    && test -d "$assets/franka_emika_panda/assets" \
    && rm -rf "$assets/.git"

COPY *.py ./
RUN python -c "from pathlib import Path; from practice import verify_source; verify_source(Path('.course'))" \
    && python -m unittest discover
ENTRYPOINT ["python", "practice.py"]
CMD ["plan"]
