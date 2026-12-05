# MinecraftRL on Windows

Use Windows 11 x86-64 with WSL 2 and Ubuntu 22.04 LTS for the Minecraft Java 1.21 encounter, PPO, and video evaluation. The game profile uses Python 3.11, OpenJDK 21, CraftGround 2.7.4, and the mc121 0.1.0 runtime. It builds the Linux JNI/OpenGL library and uses the repository's POSIX process and file-locking implementation. CraftGround itself publishes a Windows wheel, but this repository's real-game launcher, staging, and checkpoint code require the Linux environment in this profile. [CraftGround release files](https://pypi.org/project/craftground/2.7.4/#files)

## Native Windows reward replay

With native CPython 3.11 installed and the Windows Python launcher available, open PowerShell in a Windows checkout. Use the virtual environment's interpreter directly so activation and execution policy changes are unnecessary. This runs the reward and metric tests without installing Minecraft, Java, or PyTorch.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e '.[test]'
& .\.venv\Scripts\python.exe -m pytest -q tests/test_reward_traces.py tests/test_analysis.py tests/test_bed_study.py
& .\.venv\Scripts\python.exe -m endfight.bed_study check tests/fixtures/real_inventory_bed.jsonl
```

The [Windows replay workflow](../.github/workflows/windows.yml) runs these portable tests and checks both recorded bed fixtures through the CLI on hosted Windows. Run the live encounter smoke on a WSL 2 machine.

## Install WSL 2 and stage the encounter

In administrator PowerShell, install the distribution and restart Windows if prompted. Create a Linux user on first launch. Check that Ubuntu is listed with version `2`. For an existing WSL 1 installation, use `wsl --set-version Ubuntu-22.04 2` before opening Ubuntu. [Microsoft WSL installation](https://learn.microsoft.com/en-us/windows/wsl/install)

```powershell
wsl --install -d Ubuntu-22.04
wsl --update
wsl --list --verbose
wsl --distribution Ubuntu-22.04
```

In the Ubuntu shell, install the build and display dependencies. If APT cannot find `openjdk-21-jdk`, enable Ubuntu's `universe` repository and refresh APT. Ubuntu 22.04 packages a Python 3.11 release candidate, so the launcher uses uv to install stable CPython 3.11 inside the profile directory. [Ubuntu Python 3.11 package](https://packages.ubuntu.com/jammy-updates/amd64/python3.11-venv) · [Ubuntu OpenJDK 21](https://packages.ubuntu.com/jammy-updates/openjdk-21-jdk) · [Astral uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git build-essential \
    openjdk-21-jdk libgl1-mesa-dri libgl-dev libegl-dev libglew-dev libglu1-mesa-dev \
    libglfw3 libxi6 libxrandr2 libxtst6 libxrender1 libasound2 libflite1 \
    fonts-dejavu-core xvfb xauth mesa-utils
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Place the checkout under Linux `$HOME`. Clone it in Ubuntu or, if you already have a Windows checkout, clone that local repository into Ubuntu. Replace the example Windows path with the path to the checkout. A Git clone contains committed files.

```bash
mkdir -p "$HOME/src"
git clone -c core.autocrlf=false --no-local "/mnt/c/Users/YOUR_WINDOWS_USER/source/MinecraftRL" "$HOME/src/MinecraftRL"
cd "$HOME/src/MinecraftRL"
bash scripts/windows_wsl.sh prepare
```

Preparation requires internet access to download the Linux Python lock, Gradle and Minecraft dependencies and assets. Use an account with a valid Minecraft Java Edition license. The development client launches a local game without storing or passing Minecraft credentials. The profile keeps its Python installation and virtual environment, Gradle cache, staged bridge, native library, world templates, scratch files and runs under `$HOME/.local/share/minecraftrl/dragon-v1`, outside the checkout. Keep these on a Linux filesystem inside WSL, which supplies the permissions and filesystem behavior the runtime expects. Windows drive mounts such as `/mnt/c` should only supply source repositories or copied output files. `ENDFIGHT_DATA` selects a dedicated directory for another revision. Set it consistently for preparation and smoke. `prepare --all` prepares every manifest start for the full study. The default stages `train-00/east` for smoke. [Runtime details](runtime.md)

## Run the offline game and PPO smoke

In the same Ubuntu checkout, run the following after preparation. The launcher uses Gradle offline mode and does not install packages. Run with the host network disconnected to test the cached environment end to end.

```bash
bash scripts/windows_wsl.sh smoke
```

The default is CPU PPO and Mesa software rendering through Xvfb. The Linux lock includes the pinned CUDA-enabled PyTorch 2.5.1 wheel and its libraries even when the CPU is selected. The launcher prints a fresh artifact directory. Expect `smoke.jsonl` from real policy actions and changing pixels, `probe.jsonl` from combat instrumentation and a second cold reset, checkpoints under `ppo/` from two short R2 updates with a process restart between them, and evaluation JSONL and MP4 output under `demo/`. The demo uses the smoke training start. Held-out evaluation of a formal checkpoint requires its run metadata and a matching prepared validation or test template. See the [evaluation examples](../README.md).

For a visible Minecraft window, use the WSLg display. Verify that `glxinfo -B` works inside Ubuntu, then pass `ENDFIGHT_RENDERER=display` to the launcher. The client receives input from the project policy and scripted probe. Use `explorer.exe .` in an artifact directory to open its contents from Windows. [Microsoft WSLg setup](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gui-apps)

```bash
glxinfo -B
ENDFIGHT_RENDERER=display bash scripts/windows_wsl.sh smoke
```

For GPU PPO on a supported NVIDIA card, install a compatible NVIDIA driver on the Windows host and update WSL. The Windows driver supplies CUDA to WSL. Leave the Ubuntu kernel driver configuration alone. The launcher checks that PyTorch can allocate a CUDA tensor before it starts the encounter. Rendering still uses Xvfb by default. [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)

```bash
ENDFIGHT_DEVICE=cuda bash scripts/windows_wsl.sh smoke
```
