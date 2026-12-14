"""Run a GUI-owned background process for the lifetime of its Linux parent."""

import ctypes
import os
import signal
import sys


def main():
    parent_pid = int(sys.argv[1])
    command = sys.argv[2:]
    if os.getppid() != parent_pid:
        return 1
    pr_set_pdeathsig = 1
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(pr_set_pdeathsig, int(signal.SIGTERM), 0, 0, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    # The GUI may have exited between the first parent check and prctl.
    if os.getppid() != parent_pid:
        return 1
    os.execvp(command[0], command)


if __name__ == '__main__':
    sys.exit(main())
