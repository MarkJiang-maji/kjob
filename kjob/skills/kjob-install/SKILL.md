---
name: kjob-install
description: Install, upgrade or troubleshoot the kjob CLI (ksub, ksrun, kqueue, ksinfo ...) inside a Kubeflow Notebook on a Kubernetes GPU cluster, from its Jupyter terminal or over SSH. Use when the user asks to install/set up/update kjob, when a kjob command is "not found", or before submitting GPU jobs on a notebook that does not have kjob yet.
---

# Installing kjob in a Kubeflow Notebook

kjob submits a script from a Kubeflow Notebook as a Kubernetes PyTorchJob that uses the same image, working
directory and shared volumes as the notebook. Commands are Slurm-like (ksub = sbatch, ksrun = srun, kqueue = squeue,
ksinfo = sinfo). Reply to the user in their language (most users write Traditional Chinese).

## 1. Check where you are

Run these first and report anything unexpected to the user instead of guessing:

```bash
cat /var/run/secrets/kubernetes.io/serviceaccount/namespace   # must exist: we are inside a Notebook pod
python3 --version                                            # 3.8 or newer
python3 -m pip --version
```

If the namespace file does not exist, you are not in a Kubeflow Notebook (e.g. a personal laptop or the cluster host).
kjob jobs are created *from* a Notebook; tell the user to open a terminal in their Notebook (JupyterLab ->
File -> New -> Terminal, the terminal of the remote desktop image, or an SSH login to the Notebook) and continue there.

If you were given only an SSH command for the Notebook, run everything below through it
(`ssh ... '<command>'`); each command is non-interactive and safe to repeat.

## 2. Install (one command, Jupyter terminal or SSH, also upgrades)

```bash
curl -fsSL https://raw.githubusercontent.com/MarkJiang-maji/kjob/main/install.sh | sh
. /home/jovyan/.kjob/activate          # this shell only; new logins get it by themselves
```

* No curl: `wget -qO- https://raw.githubusercontent.com/MarkJiang-maji/kjob/main/install.sh | sh`.
* It installs into `<workspace>/.kjob` (normally `/home/jovyan/.kjob`): the workspace volume, so it survives a
  Notebook restart and is the same from a Jupyter terminal and from SSH. The installer prints the exact path.
* The commands are `<workspace>/.kjob/bin/ksub` etc. They work by full path from any shell, whatever `HOME` and
  `PATH` are. **As an agent, call them by full path** (`/home/jovyan/.kjob/bin/ksub ...`) instead of relying on PATH.
* It installs only kjob (and the `kubernetes` Python client if the image lacks it). It does not touch PyTorch/CUDA.
* Plain pip still works in a Jupyter terminal:
  `python3 -m pip install --user --upgrade https://github.com/MarkJiang-maji/kjob/archive/refs/heads/main.tar.gz`.

### Working over SSH

On a current Notebook image an SSH login is the same user, group and home directory (`/home/jovyan`) as the desktop,
so after the install above nothing else is needed, also after a Notebook restart.

Always keep scripts and data under `/home/jovyan` (the workspace volume): jobs see only shared volumes, and `kinfo`
warns when the current directory is not one.

Older images log you in differently; kjob tells you which case you are in:

| You see | Cause on an older image | Do |
|---|---|---|
| `ksub: command not found` after a Notebook restart | the home directory is inside the container (`/home/rstudio`, `/root`) and was reset | `. /home/jovyan/.kjob/activate`, or use the full path; nothing needs reinstalling |
| `... is not on a shared volume` | you are working in that container home directory | `cd /home/jovyan/...` and keep files there |
| `this login (...) may not read the Notebook's service account` | the SSH user is not in the group `users` | whoever has root in the Notebook runs `usermod -aG users <login>` once, then log in again. If you cannot, report it to the user; do not try other ways around it |

## 3. Verify

```bash
ksub --help | head -5     # command exists
kinfo                     # notebook, namespace, inherited volumes, GPU quota
ksinfo                    # cluster GPU types and free GPUs (needs the administrator's status service)
```

* Your AI tool blocked or asked to approve the command (no kjob output, a "denied"/"blocked"/approval message): the
  command never ran, so this is not a kjob or cluster problem. Tell the user exactly that, and see "When a command
  fails" in the `kjob-jobs` skill for the commands to allow. Do not work around it.
* `kinfo` fails with `Kubernetes API error (403 ...)`: the Notebook's service account lacks permissions (Notebooks
  created in the Kubeflow UI use `default-editor`, which has them). Only the cluster administrator can fix this; tell
  the user and quote the message.
* `ksinfo` says "cluster-wide view is not available": the administrator has not deployed the status service.
  Job submission still works; only the cluster overview is missing.

## 4. AI skills

The installer (and, with a pip install, the first kjob command) puts the `kjob-install` and `kjob-jobs` skills into
`~/.agents/skills` (Codex, OpenCode, Gemini CLI, Cursor and other Agent Skills tools) and links each one from
`~/.claude/skills` (Claude Code reads only that), and updates them when kjob is upgraded (copies the user edited
are kept).
For any other location: `kjob install-skills --dir <its skills dir>`.
Start a new assistant session if the skills do not show up yet, then use `kjob-jobs` to submit and monitor jobs.

## Upgrade / uninstall

```bash
curl -fsSL https://raw.githubusercontent.com/MarkJiang-maji/kjob/main/install.sh | sh    # upgrade = install again
rm -rf /home/jovyan/.kjob                                                             # uninstall (also removes kacct history)
python3 -m pip uninstall kjob                                                         # if it was installed with pip
```

## Troubleshooting

| Symptom | What to do |
|---|---|
| `ksub: command not found` | `. /home/jovyan/.kjob/activate`, or use the full path `/home/jovyan/.kjob/bin/ksub` |
| `... is not on a shared volume` | the script, working directory or log directory is outside the workspace: `cd /home/jovyan/...` and keep files there |
| `no Kubernetes access` | you are not inside a Notebook, or kjob is older than 0.6.1 on an SSH login: re-run the installer |
| `Can not perform a '--user' install` | you are in a virtualenv: install without `--user` |
| pip cannot reach GitHub / PyPI | ask the administrator for the wheel file, then `python3 -m pip install --user kjob-*.whl` |
| `externally-managed-environment` | the notebook image's Python is system-managed; use a virtualenv on `/home/jovyan` |
