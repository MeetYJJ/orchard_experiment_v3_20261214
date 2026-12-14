"""Select and verify a same-user graphical session for MuJoCo's native Viewer."""
from contextlib import contextmanager
import fcntl
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

DISPLAY_KEYS = ('DISPLAY', 'XAUTHORITY', 'WAYLAND_DISPLAY', 'XDG_SESSION_TYPE',
                'XDG_RUNTIME_DIR', 'XDG_SESSION_ID')
DESKTOP_PROCESSES = {'xorg', 'xwayland', 'weston', 'gnome-shell', 'gnome-session-b',
                     'kwin_wayland', 'kwin_x11', 'xfce4-session', 'plasmashell'}
LOCAL_X11 = re.compile(r'(?:unix/)?:(\d+)(?:\.\d+)?\Z')


class ViewerStartupError(RuntimeError):
    pass


def _query(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=2, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return '', str(exc)
    return result.stdout, '' if result.returncode == 0 else result.stderr.strip()


def _properties(text):
    return dict(line.split('=', 1) for line in text.splitlines() if '=' in line)


def _active_sessions(uid):
    listing, error = _query('loginctl', 'list-sessions', '--no-legend', '--no-pager')
    rows = {}
    if not error:
        for line in listing.splitlines():
            columns = line.split()
            if len(columns) < 2 or columns[1] != str(uid):
                continue
            session = columns[0]
            props, unavailable = _query('loginctl', 'show-session', session, '--no-pager',
                                         '-p', 'User', '-p', 'Type', '-p', 'Class', '-p', 'Remote',
                                         '-p', 'Active', '-p', 'Leader', '-p', 'Display', '-p', 'VTNr')
            if not unavailable:
                rows[session] = _properties(props)
    else:
        logging.info('[VIEWER] loginctl unavailable: %s', error)
    if not rows:
        for path in Path('/run/systemd/sessions').glob('*'):
            try:
                if not path.is_file():
                    continue
                raw = _properties(path.read_text())
            except OSError:
                continue
            rows[path.name] = {k: raw.get(v, '') for k, v in (
                ('User', 'UID'), ('Type', 'TYPE'), ('Class', 'CLASS'), ('Remote', 'REMOTE'),
                ('Active', 'ACTIVE'), ('Leader', 'LEADER'), ('Display', 'DISPLAY'), ('VTNr', 'VTNR'))}
    return {key: row for key, row in rows.items()
            if row.get('User') == str(uid) and row.get('Active') in ('yes', '1')
            and row.get('Remote') in ('no', '0') and row.get('Type') in ('x11', 'wayland')
            and row.get('Class') in ('user', 'user-early')}


def _process_environment(path, uid):
    if path.stat().st_uid != uid:
        return {}
    raw = (path/'environ').read_bytes().decode(errors='replace')
    variables = dict(part.split('=', 1) for part in raw.split('\0') if '=' in part)
    return {key: variables[key] for key in DISPLAY_KEYS if variables.get(key)}


def _desktop_environments(uid):
    sessions = _active_sessions(uid)
    for key, row in sessions.items():
        logging.info('[VIEWER] same-user active session %s type=%s display=%s',
                     key, row['Type'], row.get('Display') or '(not reported)')
        try:
            env = _process_environment(Path('/proc')/row['Leader'], uid) if row.get('Leader') else {}
        except OSError:
            env = {}
        if row.get('Display'):
            env.setdefault('DISPLAY', row['Display'])
        if env.get('DISPLAY') or env.get('WAYLAND_DISPLAY'):
            yield f'active session {key}', dict(env, XDG_SESSION_TYPE=row['Type'], XDG_SESSION_ID=key)

    for path in Path('/proc').glob('[0-9]*'):
        try:
            comm = (path/'comm').read_text().strip().lower()
            if comm not in DESKTOP_PROCESSES or path.stat().st_uid != uid:
                continue
            env = _process_environment(path, uid)
            args = ((path/'cmdline').read_bytes().decode(errors='replace').split('\0')
                    if comm in ('xorg', 'xwayland') else [])
            if args:
                display = next((part for part in args[1:] if LOCAL_X11.fullmatch(part)), None)
                if display:
                    env.setdefault('DISPLAY', display)
                if '-auth' in args and args.index('-auth') + 1 < len(args):
                    env.setdefault('XAUTHORITY', args[args.index('-auth') + 1])
            if not (env.get('DISPLAY') or env.get('WAYLAND_DISPLAY')):
                continue
            groups = (path/'cgroup').read_text()
        except OSError:
            continue
        if sessions:
            session = next((key for key, row in sessions.items()
                            if env.get('XDG_SESSION_ID') == key or f'/session-{key}.scope' in groups
                            or (row.get('Display') and row['Display'] == env.get('DISPLAY'))
                            or (row.get('VTNr') and f"vt{row['VTNr']}" in args)), None)
            if not session and len(sessions) == 1 and env.get('WAYLAND_DISPLAY'):
                key, row = next(iter(sessions.items()))
                if row['Type'] == 'wayland' and env.get('XDG_SESSION_TYPE') == 'wayland':
                    session = key
            if not session:
                continue
            env.setdefault('XDG_SESSION_TYPE', sessions[session]['Type'])
        runtime = Path('/run/user')/str(uid)
        if 'XDG_RUNTIME_DIR' not in env and runtime.is_dir() and runtime.stat().st_uid == uid:
            env['XDG_RUNTIME_DIR'] = str(runtime)
        yield f'{comm} PID {path.name}', env


def _socket_status(path, abstract=None):
    result = []
    for endpoint in (path, abstract):
        if endpoint is None:
            continue
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(.2)
                client.connect(endpoint)
            return 'reachable'
        except OSError as exc:
            result.append(f'{exc.errno}: {exc.strerror or str(exc)}')
    return '/'.join(result)


def _describe(env):
    values = ' '.join(f'{key}={env.get(key) or "(unset)"}' for key in DISPLAY_KEYS)
    auth = Path(env.get('XAUTHORITY') or Path.home()/'.Xauthority')
    authority = f'{auth} ({"readable" if os.access(auth, os.R_OK) else "unreadable or absent"})'
    display = LOCAL_X11.fullmatch(env.get('DISPLAY', ''))
    if display:
        path = f'/tmp/.X11-unix/X{display[1]}'
        values += f' X11 socket={_socket_status(path, chr(0) + path)}'
    wayland = env.get('WAYLAND_DISPLAY')
    runtime = env.get('XDG_RUNTIME_DIR')
    if wayland and (runtime or Path(wayland).is_absolute()):
        path = str(Path(runtime or '/')/wayland)
        values += f' Wayland socket={_socket_status(path)}'
    return f'{values}; authority={authority}'


def _probe(env):
    try:
        child = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--probe-glfw'],
                               env=env, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    return child.returncode == 0, '\n'.join(
        part.strip() for part in (child.stdout, child.stderr) if part.strip())


def prepare_display():
    """Use only a graphical session that can actually create an OpenGL window."""
    inherited = dict(os.environ)
    selected = {key: inherited[key] for key in DISPLAY_KEYS if inherited.get(key)}
    visited = set()

    def try_environment(source, session):
        signature = tuple(session.get(key) for key in DISPLAY_KEYS)
        if signature in visited:
            return False
        visited.add(signature)
        env = {key: value for key, value in inherited.items() if key not in DISPLAY_KEYS}
        env.update(session)
        logging.info('[VIEWER] uid=%s source=%s %s', os.geteuid(), source, _describe(env))
        ok, detail = _probe(env)
        if not ok:
            logging.warning('[VIEWER] GLFW probe failed for %s: %s', source, detail)
            return False
        for key in DISPLAY_KEYS:
            if key in session:
                os.environ[key] = session[key]
            else:
                os.environ.pop(key, None)
        logging.info('[VIEWER] GLFW probe passed for %s: %s', source, detail)
        return True

    if try_environment('inherited terminal', selected):
        return
    for source, session in _desktop_environments(os.geteuid()):
        if try_environment(source, session):
            return
    raise ViewerStartupError('No accessible graphical session. Start Viewer in your Jetson desktop terminal '
                             'or use --headless for model checks. See the GLFW and socket diagnostics above.')


@contextmanager
def viewer_lock(path):
    """Keep one native Viewer per workspace and user, releasing on exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ViewerStartupError(f'Viewer is already running for this workspace ({path.name})') from exc
        yield


@contextmanager
def launch_viewer(model, data, lock_path, key_callback=None):
    import mujoco
    import mujoco.viewer

    with viewer_lock(lock_path):
        prepare_display()
        try:
            handle = mujoco.viewer.launch_passive(model, data, key_callback=key_callback)
        except (RuntimeError, OSError, mujoco.FatalError) as exc:
            raise ViewerStartupError(f'MuJoCo native window failed after the GLFW probe passed: {exc}') from exc
        logging.info('[VIEWER] MuJoCo native window created')
        with handle:
            yield handle


def _probe_glfw():
    import glfw
    glfw.set_error_callback(
        lambda code, detail: print(f'GLFW {code}: {detail.decode(errors="replace")}', file=sys.stderr))
    version = glfw.get_version_string().decode()
    if not glfw.init():
        print(f'glfw.init failed; library={version}', file=sys.stderr)
        return 1
    window = None
    try:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(32, 32, 'MuJoCo GLFW probe', None, None)
        if not window:
            print(f'glfw.create_window failed; library={version}', file=sys.stderr)
            return 1
        glfw.make_context_current(window)
        if not glfw.get_current_context():
            print('glfw.make_context_current did not activate a context', file=sys.stderr)
            return 1
        platform = glfw.get_platform() if hasattr(glfw, 'get_platform') else None
        backend = {getattr(glfw, 'PLATFORM_X11', -1): 'X11',
                   getattr(glfw, 'PLATFORM_WAYLAND', -2): 'Wayland'}.get(platform, str(platform))
        print(f'glfw.init and OpenGL window passed; backend={backend}; library={version}')
        return 0
    finally:
        if window:
            glfw.destroy_window(window)
        glfw.terminate()


if __name__ == '__main__' and sys.argv[1:] == ['--probe-glfw']:
    raise SystemExit(_probe_glfw())
