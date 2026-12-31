#!/usr/bin/env python3
"""Starts one of the two servers with settings that were measured for MiniCPM-o 5.5 on a 24 GB Radeon (Windows, Vulkan).

    python tools/server/agent-serve.py turn --models DIR      llama-agent-server: POST /v1/chat/completions (text, pictures, tools)
    python tools/server/agent-serve.py live --models DIR      llama-omni-server:  WebSocket /backend (full duplex)

DIR holds MiniCPM-o-5_5-Q4_K_M.gguf and the folders vision, audio (live) and draft (optional, turn). Only one of the two fits on the card.
Unknown options go to the server as they are and win over the ones set here. The key is read from LLAMA_API_KEY.
Needs nothing but Python 3.9. See docs/agent-server.md."""
import argparse, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = 'MiniCPM-o-5_5-Q4_K_M'


def exe(name):
    end = '.exe' if os.name == 'nt' else ''
    found = [f for f in (ROOT / 'build/bin/Release' / (name + end), ROOT / 'build/bin' / (name + end)) if f.exists()]
    return found[0] if found else sys.exit(f'{name} is not built yet, see docs/agent-server.md')


def pick(folder, pattern):
    return next(iter(sorted(folder.glob(pattern))), None) if folder.exists() else None


def experts_in_ram(cache, base=950):
    """How many experts must stay in RAM so that everything fits beside the other programs. 600 are 1 GB. Measured on 24 GB: with 2.1 GB in
    other programs 2000 fit and 1500 did not (Windows then moved the picture encoder off the card, 4 times slower); 200 more for a browser. cache: GB that the context
    needs on top of what it needed then."""
    if os.name != 'nt':
        return 0
    q = r"((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Maximum).Maximum"
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command', q], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        used = float(r.stdout) / 2**30
    except (ValueError, OSError, subprocess.TimeoutExpired):
        used = 2.5
    return max(1000, min(7000, round(base + 600 * (used + cache))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('turn', 'live'))
    p.add_argument('--models', type=Path, default=ROOT / 'models', help='folder with the weights (default: models)')
    p.add_argument('--host', default='127.0.0.1', help='with another address than 127.0.0.1 a key is needed')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--context', type=int, default=131072, help='tokens (default: 131072; 1.3 GB of the card)')
    p.add_argument('--no-draft', action='store_true', help='turn: do not use the draft model')
    a, more = p.parse_known_args()

    if a.host != '127.0.0.1' and not (os.environ.get('LLAMA_API_KEY') or '--api-key' in more):
        sys.exit('Set LLAMA_API_KEY before you open the server to other computers.')
    models = a.models.resolve()
    model, vision = models / f'{MODEL}.gguf', pick(models / 'vision', 'MiniCPM-o-5_5-vision*.gguf')
    for f, what in ((model if model.exists() else None, str(model)), (vision, str(models / 'vision/MiniCPM-o-5_5-vision-F16.gguf'))):
        if not f:
            sys.exit(f'missing file: {what}')

    env = dict(os.environ)
    env.setdefault('GGML_VK_VISIBLE_DEVICES', '0')
    env.setdefault('LLAMA_EXPERT_USE', str(ROOT / 'tools/server/expert-use' / f'{MODEL}.txt'))
    if 'LLAMA_EXPERTS_IN_RAM' not in env:
        env['LLAMA_EXPERTS_IN_RAM'] = str(experts_in_ram((a.context * 10.6 - (65536 if a.mode == 'turn' else 32768) * 20) / 2**20))   # 10.6 KB a token with the 8-bit cache, 20 KB when the numbers above were measured
    args = ['-m', str(model), '-ngl', '99', '-ctk', 'q8_0', '-ctv', 'q8_0', '--host', a.host, '--port', str(a.port)]
    if a.mode == 'turn':
        # Checkpoints hold the whole cache of the draft model, 1.3 GB of RAM each when the context is nearly full. An agent goes back one turn at most.
        draft = None if a.no_draft else pick(models / 'draft', 'dspark-*Q4_K_M.gguf')
        args = [str(exe('llama-agent-server')), *args, '--mmproj', str(vision), '--jinja', '-c', str(a.context), '-np', '1', '--ctx-checkpoints', '4', '-t', '8', '-b', '2048', '-ub', '1024', '--no-ui', '--no-slots']
        if draft:                                                    # guesses 3 tokens, the big model checks them in one pass
            args += ['-md', str(draft), '-ngld', '99', '--spec-type', 'draft-dspark', '--spec-draft-n-max', '3']
    else:
        for k, v in (('LLAMA_MOE_KEEP_DECODE', '1'), ('OMNI_O5_WINDOW_MODE', 'capacity'), ('OMNI_O5_AUDIO_GRACE_MS', '120'),
                     ('OMNI_SLICE_CAP', '9')):                       # a client may ask for detailed frames (max_slice_nums); without that a frame is one tile as before
            env.setdefault(k, v)
        args = [str(exe('llama-omni-server')), *args, '-c', str(a.context), '-b', '2048', '-ub', '512', '-t', '4']
    print(f'{a.mode} server on {a.host}:{a.port}, {env["LLAMA_EXPERTS_IN_RAM"]} experts in RAM', flush=True)
    server = subprocess.Popen(args + more, cwd=ROOT, env=env, stdout=sys.stdout, stderr=sys.stderr)
    while True:
        try:
            return server.wait()
        except KeyboardInterrupt:                                    # the server got the same Ctrl+C and ends by itself
            pass


if __name__ == '__main__':
    sys.exit(main())
