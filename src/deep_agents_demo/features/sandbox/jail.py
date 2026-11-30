"""Run a shell command inside a Landlock jail limited to one chat folder.

The jail is a short Python program passed inline with ``python3 -I -c`` on every call, so no
file in the sandbox holds it and the agent cannot edit it. ``-I`` keeps the working directory
off ``sys.path`` (a planted ``ctypes.py`` can't run first). The folder and the command are
arguments, shell-quoted, so they reach it as data.
"""
import shlex

NO_LANDLOCK = ("This sandbox can't isolate chats (Landlock unavailable). "
               "Set SANDBOX_ISOLATION=none to share one folder.")
NO_CHAT = "No chat is selected for this sandbox command; it was not run."

# Prints the Landlock ABI version (0 when unavailable).
PROBE_PROGRAM = """\
import ctypes
libc = ctypes.CDLL(None, use_errno=True)
abi = libc.syscall(444, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
print(max(abi, 0))
"""

JAIL_PROGRAM = '''\
import ctypes, os, struct, sys

folder, command = sys.argv[1], sys.argv[2]
NO_LANDLOCK = %(no_landlock)r
RW = [folder, "/tmp", "/dev/shm"]
RO = ["/usr", "/lib", "/lib64", "/etc", "/bin", "/proc", "/dev", "/run/openshell-supervisor-ca"]
DEVICES = ["/dev/null", "/dev/zero", "/dev/full", "/dev/tty", "/dev/urandom", "/dev/random"]


def restrict():
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 1:
        raise OSError("no landlock")
    # Bits 0-12; ABI 2 adds REFER (13), ABI 3 TRUNCATE (14), ABI 5 IOCTL_DEV (15).
    bits = 16 if abi >= 5 else 13 + (abi >= 2) + (abi >= 3)
    everything = (1 << bits) - 1
    read = (1 << 0) | (1 << 2) | (1 << 3)  # EXECUTE, READ_FILE, READ_DIR
    # Rules on a file may only carry file rights: WRITE_FILE, READ_FILE, TRUNCATE, IOCTL_DEV.
    device = (1 << 1) | (1 << 2) | ((1 << 14) if abi >= 3 else 0) | ((1 << 15) if abi >= 5 else 0)
    if abi >= 6:  # also scope abstract unix sockets and signals to the jail
        attr = struct.pack("QQQ", everything, 0, 1 | 2)
    else:
        attr = struct.pack("Q", everything)
    fd = libc.syscall(444, ctypes.c_char_p(attr), ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
    if fd < 0:
        raise OSError(ctypes.get_errno(), "create_ruleset")
    for paths, access, kind in ((RW, everything, "dir"), (RO, read, "dir"), (DEVICES, device, "file")):
        for path in paths:
            if not (os.path.isdir(path) if kind == "dir" else os.path.exists(path)):
                continue
            pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            rule = struct.pack("=Qi", access, pfd)
            if libc.syscall(445, ctypes.c_int(fd), ctypes.c_int(1), ctypes.c_char_p(rule),
                            ctypes.c_uint32(0)) != 0:
                raise OSError(ctypes.get_errno(), "add_rule")
            os.close(pfd)
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "no_new_privs")
    if libc.syscall(446, ctypes.c_int(fd), ctypes.c_uint32(0)) != 0:
        raise OSError(ctypes.get_errno(), "restrict_self")


def check_folder():
    if os.path.realpath(folder) != folder:  # a symlink somewhere in the path
        raise OSError(folder + " is not a real folder")
    os.makedirs(folder, exist_ok=True)
    if os.path.realpath(folder) != folder:
        raise OSError(folder + " is not a real folder")


try:
    check_folder()
except Exception as error:
    print("Couldn't prepare the chat folder: " + str(error), file=sys.stderr)
    sys.exit(126)
try:
    restrict()
except Exception:
    print(NO_LANDLOCK, file=sys.stderr)
    sys.exit(126)
try:
    for path in (folder + "/.cache/uv", folder + "/.tmp"):
        os.makedirs(path, exist_ok=True)
    os.chdir(folder)
except Exception as error:
    print("Couldn't prepare the chat folder: " + str(error), file=sys.stderr)
    sys.exit(126)
env = dict(os.environ, UV_PYTHON="/usr/bin/python3", UV_NO_CONFIG="1",
           UV_CACHE_DIR=folder + "/.cache/uv", TMPDIR=folder + "/.tmp", HOME=folder)
os.execvpe("bash", ["bash", "-c", command], env)
''' % {"no_landlock": NO_LANDLOCK}


def probe_command() -> str:
    return " ".join(["python3", "-I", "-c", shlex.quote(PROBE_PROGRAM)])


def jail_command(command: str, folder: str) -> str:
    """One bash command line that runs ``command`` jailed to ``folder``."""
    return " ".join(["python3", "-I", "-c", shlex.quote(JAIL_PROGRAM), shlex.quote(folder), shlex.quote(command)])
