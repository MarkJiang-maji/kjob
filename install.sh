#!/bin/sh
# kjob installer for a Kubeflow Notebook. The same command works in a Jupyter terminal and in an SSH session,
# installs or upgrades, and puts everything on the workspace volume so it survives a Notebook restart:
#
#   curl -fsSL https://raw.githubusercontent.com/MarkJiang-maji/kjob/main/install.sh | sh
#
# Everything goes into <workspace>/.kjob (lib/ = the package, bin/ = the commands). Remove it with: rm -rf <workspace>/.kjob
# Environment: KJOB_SOURCE (pip source, default the main branch), KJOB_PYTHON (default python3), KJOB_HOME (workspace).
set -eu

SRC=${KJOB_SOURCE:-https://github.com/MarkJiang-maji/kjob/archive/refs/heads/main.tar.gz}
say() { echo "kjob install: $*"; }
fail() { echo "kjob install: $*" >&2; exit 1; }
dev() { stat -c %d "$1" 2>/dev/null || echo none; }

[ -f /var/run/secrets/kubernetes.io/serviceaccount/namespace ] ||
    fail "this is not a Kubeflow Notebook (no service account here). Log in to your Notebook and run it there."

PY=${KJOB_PYTHON:-$(command -v python3 || true)}
[ -n "$PY" ] || fail "python3 not found"
PY=$(command -v "$PY") || fail "cannot run $PY"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 8))' || fail "$PY is older than Python 3.8"
"$PY" -m pip --version >/dev/null 2>&1 ||
    fail "$PY has no pip. Activate the Python you normally use (e.g. 'conda activate base') and run this again."

# A home directory inside the container is erased by a restart and invisible to jobs; use the workspace volume then.
if [ -n "${KJOB_HOME:-}" ]; then W=$KJOB_HOME
elif [ "$(dev "$HOME")" != "$(dev /)" ]; then W=$HOME
elif [ -d /home/jovyan ] && [ -w /home/jovyan ] && [ "$(dev /home/jovyan)" != "$(dev /)" ]; then W=/home/jovyan
else W=$HOME; say "warning: no workspace volume found; $W is reset when the Notebook restarts"
fi
D=$W/.kjob
mkdir -p "$D/bin"

say "installing into $D with $PY"
rm -rf "$D/lib.new"
# The kubernetes client is thousands of small files, minutes on a network volume. Most Notebook images already have
# it; then only kjob itself (a few files) is installed and the image's copy is used.
DEPS=
if "$PY" -c 'import kubernetes, sys; sys.exit(int(kubernetes.__version__.split(".")[0]) < 28)' 2>/dev/null; then
    DEPS=--no-deps
else
    say "this Python has no kubernetes client; installing it too (a few minutes on a network volume)"
fi
# pip's output is kept in a file: with --target it also complains about unrelated packages of the image, which is noise.
"$PY" -m pip install --quiet --disable-pip-version-check --upgrade $DEPS --target "$D/lib.new" "$SRC" >"$D/install.log" 2>&1 ||
    { rm -rf "$D/lib.new"; tail -n 15 "$D/install.log" >&2; fail "pip could not install $SRC (no network to GitHub / PyPI?)"; }
[ ! -d "$D/lib" ] || mv "$D/lib" "$D/.old.$$"
mv "$D/lib.new" "$D/lib"
# Deleting thousands of small files is slow on a network volume: do it in the background, nothing waits for it.
( rm -rf "$D"/.old.* "$D/lib.old" >/dev/null 2>&1 & ) >/dev/null 2>&1

# One small launcher per command. It names the interpreter and the library itself, so it works from any shell,
# with any HOME and PATH (an SSH login does not see what a Jupyter terminal sees).
"$PY" - "$D" "$PY" <<'PYEOF'
import configparser, glob, os, sys
d, py = sys.argv[1], sys.argv[2]
cp = configparser.ConfigParser()
cp.read(glob.glob(os.path.join(d, "lib", "kjob-*.dist-info", "entry_points.txt")))
for old in glob.glob(os.path.join(d, "bin", "*")):
    os.remove(old)
for name, target in cp["console_scripts"].items():
    module, func = target.split(":")
    path = os.path.join(d, "bin", name)
    with open(path, "w") as f:
        f.write("#!/bin/sh\n"
                f"exec '{py}' -c 'import sys; sys.argv[0] = \"{name}\"; sys.path.insert(0, \"{d}/lib\"); "
                f"from {module} import {func} as run; sys.exit(run())' \"$@\"\n")
    os.chmod(path, 0o755)
PYEOF

cat > "$D/activate" <<ACT
# kjob: put the commands on PATH (sourced from the shell start-up files; safe to source again)
case ":\$PATH:" in *":$D/bin:"*) ;; *) PATH="$D/bin:\$PATH"; export PATH ;; esac
ACT

# At the top of the start-up files, so it also applies to 'ssh host command' (Ubuntu's .bashrc stops early there).
HOOK="[ -f \"$D/activate\" ] && . \"$D/activate\"   # kjob"
for home in "$HOME" "$W"; do
    for rc in .bashrc .profile; do
        f=$home/$rc
        { [ -f "$f" ] && grep -qF "$D/activate" "$f"; } && continue
        { echo "$HOOK"; [ ! -f "$f" ] || cat "$f"; } > "$f.kjob-tmp" 2>/dev/null && cat "$f.kjob-tmp" > "$f" 2>/dev/null || true
        rm -f "$f.kjob-tmp"
    done
done

# The instructions AI assistants read (Claude Code, Codex ...). kjob also refreshes them whenever a command runs;
# doing it here means an assistant started right after the install already has them.
"$D/bin/kacct" >/dev/null 2>&1 || true      # any command does it; this one needs no cluster access and keeps copies you edited
SKILLS=; [ ! -d "$HOME/.agents/skills/kjob-install" ] || SKILLS=yes

VERSION=$("$PY" -c "import sys; sys.path.insert(0, '$D/lib'); from importlib.metadata import version; print(version('kjob'))" 2>/dev/null || echo "?")
say "kjob $VERSION installed. Commands: $D/bin (ksub, ksrun, kqueue, kshow, klogs, kcancel, ksinfo, kinfo ...)"
say "this shell:   . $D/activate"
say "new logins pick it up by themselves (one line was added at the top of .bashrc and .profile in $HOME$([ "$W" = "$HOME" ] || echo " and $W"))"
[ "$W" = "$HOME" ] || say "after a Notebook restart on this image, run '. $D/activate' once again (nothing needs reinstalling)"
[ "$W" = "$HOME" ] || say "keep your scripts and data under $W: jobs cannot see $HOME"
say "check:        $D/bin/kinfo"
[ -z "$SKILLS" ] || say "AI assistants: skills kjob-install and kjob-jobs are in $HOME/.agents/skills and $HOME/.claude/skills (start a new assistant session to load them)"
[ -r /var/run/secrets/kubernetes.io/serviceaccount/token ] ||
    say "warning: $(id -un) may not read the Notebook's service account; have root run 'usermod -aG users $(id -un)' and log in again"
